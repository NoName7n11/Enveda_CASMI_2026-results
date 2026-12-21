"""ROADMAP C2.1: de novo generator (MSNovelist-style): predicted fingerprint + formula -> SMILES (ours, green).

Decoder-only transformer. Prefix = P tokens projected from the fingerprint probabilities (10,226 pool bits) + 1 formula
token (log1p element counts); then SMILES tokens (gen_data vocabulary), causal attention, CE on the SMILES tokens.
Training inputs are TRUE bits turned into prediction-like probabilities by a per-bit noise model fitted on fe_D's held
predictions (NoiseModel.fit): for bit b with true value t, a probability is drawn from the empirical quantiles of fe_D's
sigmoid outputs for (b, t). Without a fitted model, a flat fallback (true 1 -> U(0.5, 1), true 0 -> mostly ~0) is used.

  python -m casmi_tf.gen_model --data runs/gen/data.npz --out runs/gen/gen.pt --steps 60000 [--noise noise.npz]
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NQ = 17  # quantiles per (bit, true value)


class NoiseModel:
    def __init__(self, q=None):
        self.q = q  # float16 [nbits, 2, NQ] quantiles of predicted probability given the true bit (0 / 1)

    @staticmethod
    def fit(prob, true, nq=NQ):
        """prob, true: [n, nbits] predicted probabilities and true bits (held spectra / molecules)."""
        qs = np.linspace(0, 1, nq)
        q = np.zeros((prob.shape[1], 2, nq), np.float32)
        glob = [np.quantile(prob[true == t], qs) if (true == t).any() else qs for t in (0, 1)]
        for b in range(prob.shape[1]):
            for t in (0, 1):
                v = prob[true[:, b] == t, b]
                q[b, t] = np.quantile(v, qs) if len(v) >= 5 else glob[t]
        return NoiseModel(q.astype(np.float16))

    def sample(self, true, gen):
        """true: bool tensor [B, nbits] -> float probabilities [B, nbits] (torch, same device)."""
        B, n = true.shape
        if self.q is None:
            u = torch.rand(B, n, device=true.device, generator=gen)
            return torch.where(true, 0.5 + 0.5 * u, (u ** 8) * 0.6)
        q = self._qt if getattr(self, "_qt", None) is not None and self._qt.device == true.device else None
        if q is None:
            q = self._qt = torch.as_tensor(self.q.astype(np.float32), device=true.device)
        u = torch.rand(B, n, device=true.device, generator=gen) * (NQ - 1)
        i = u.floor().long().clamp(max=NQ - 2)
        w = u - i
        qb = q[torch.arange(n, device=true.device)[None, :], true.long()]  # [B, n, NQ]
        lo = qb.gather(2, i[..., None])[..., 0]
        hi = qb.gather(2, (i + 1)[..., None])[..., 0]
        return lo + w * (hi - lo)


class Gen(nn.Module):
    def __init__(self, nbits, nform, vocab, d=384, layers=6, heads=8, prefix=8, maxlen=104, spec_dim=0):
        super().__init__()
        self.cfg = dict(nbits=nbits, nform=nform, vocab=vocab, d=d, layers=layers, heads=heads, prefix=prefix, maxlen=maxlen)
        if spec_dim:
            self.cfg["spec_dim"] = spec_dim   # old checkpoints (no key) keep loading as before
        self.P = prefix
        self.fp = nn.Sequential(nn.Linear(nbits, 1024), nn.GELU(), nn.Linear(1024, d * prefix))
        if spec_dim:   # Track E: spectrum-embedding prefix ADDED to the fp prefix; zero-init -> step 0 = fp-only model
            self.spec = nn.Sequential(nn.Linear(spec_dim, 1024), nn.GELU(), nn.Linear(1024, d * prefix))
            nn.init.zeros_(self.spec[-1].weight); nn.init.zeros_(self.spec[-1].bias)
        self.form = nn.Sequential(nn.Linear(nform, d), nn.GELU(), nn.Linear(d, d))
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(prefix + 1 + maxlen, d)
        lay = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True, activation="gelu")
        self.tf = nn.TransformerEncoder(lay, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, prob, form, tokens, spec=None):
        """prob [B, nbits] float, form [B, nform] counts, tokens [B, T] (starting with <bos>) -> logits [B, T, vocab].
        spec [B, spec_dim] (Track E, optional): spectrum embedding added to the fp prefix."""
        B, T = tokens.shape
        fpp = self.fp(prob)
        if spec is not None:
            fpp = fpp + self.spec(spec.to(fpp.dtype))
        pre = torch.cat([fpp.view(B, self.P, -1), self.form(torch.log1p(form.float()))[:, None]], 1)
        x = torch.cat([pre, self.tok(tokens)], 1)
        L = x.shape[1]
        x = x + self.pos(torch.arange(L, device=x.device))[None]
        mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device), 1)
        mask[:, : self.P + 1] = 0  # the prefix is visible to every position
        h = self.norm(self.tf(x, mask=mask))
        return self.head(h[:, self.P + 1:])

    @torch.no_grad()
    def sample(self, prob, form, n, temp=1.0, maxlen=None, seed=0, spec=None):
        """n samples for ONE query: prob [nbits], form [nform] (spec [spec_dim]) -> list of token-id lists (no <bos>/<eos>)."""
        maxlen = maxlen or self.cfg["maxlen"] - 2
        g = torch.Generator(device=prob.device).manual_seed(seed)
        P, Fm = prob[None].expand(n, -1), form[None].expand(n, -1)
        S = spec[None].expand(n, -1) if spec is not None else None
        seq = torch.ones(n, 1, dtype=torch.long, device=prob.device)
        done = torch.zeros(n, dtype=torch.bool, device=prob.device)
        for _ in range(maxlen + 1):
            logits = self(P, Fm, seq, S)[:, -1] / temp
            nxt = torch.multinomial(F.softmax(logits.float(), -1), 1, generator=g)[:, 0]
            nxt = torch.where(done, torch.zeros_like(nxt), nxt)
            seq = torch.cat([seq, nxt[:, None]], 1)
            done |= nxt == 2
            if done.all():
                break
        out = []
        for r in seq[:, 1:].tolist():
            out.append(r[: r.index(2)] if 2 in r else None)  # unfinished -> None
        return out


def decode(ids, vocab):
    return "".join(vocab[i] for i in ids) if ids is not None else None


def batches(n, bs, rng):
    while True:
        p = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            yield np.sort(p[i:i + bs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise", default="")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--max_minutes", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--init", default="", help="continue from a gen.pt (same config)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = np.load(a.data)
    vocab, fp, T, Fm = [str(x) for x in D["vocab"]], D["fp"], D["tokens"], D["formula"]
    nbits = int(D["nbits"])
    noise = NoiseModel(np.load(a.noise)["q"]) if a.noise else NoiseModel()
    assert noise.q is None or noise.q.shape[0] == nbits, (noise.q.shape, nbits)
    model = Gen(nbits, Fm.shape[1], len(vocab), d=a.d, layers=a.layers).to(dev)
    if a.init:
        ck = torch.load(a.init, map_location=dev, weights_only=True)
        assert ck["cfg"] == model.cfg and list(ck["vocab"]) == vocab, "--init checkpoint does not match this config"
        model.load_state_dict(ck["state"]); print(f"init from {a.init} (last log {ck['log'][-1] if ck['log'] else None})", flush=True)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M, pairs {len(T)}, nbits {nbits}, dev {dev}, "
          f"noise {'fitted' if noise.q is not None else 'fallback'}", flush=True)
    rng = np.random.default_rng(a.seed)
    val = rng.choice(len(T), min(2000, len(T) // 20), replace=False)
    tr = np.setdiff1d(np.arange(len(T)), val)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / min(1000, max(1, a.steps // 10))) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    g = torch.Generator(device=dev).manual_seed(a.seed)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    def batch(ix):
        bits = torch.as_tensor(np.unpackbits(fp[ix], axis=1)[:, :nbits], device=dev).bool()
        tok = torch.as_tensor(T[ix].astype(np.int64), device=dev)
        L = int((tok != 0).sum(1).max())
        return noise.sample(bits, g), torch.as_tensor(Fm[ix], device=dev), tok[:, :L]

    def loss_of(prob, form, tok):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            lg = model(prob, form, tok[:, :-1])
        return F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tok[:, 1:].reshape(-1), ignore_index=0)

    t0, it = time.time(), batches(len(tr), a.bs, rng)
    log = []
    for step in range(1, a.steps + 1):
        model.train()
        loss = loss_of(*batch(tr[next(it)]))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                vl = float(np.mean([loss_of(*batch(np.sort(val[i:i + a.bs]))).item() for i in range(0, len(val), a.bs)]))
            log.append(dict(step=step, train=float(loss), val=vl, min=(time.time() - t0) / 60))
            print(json.dumps(log[-1]), flush=True)
            torch.save(dict(cfg=model.cfg, state=model.state_dict(), vocab=vocab, log=log), a.out)
            if vl <= min(r["val"] for r in log):   # C7.11: big models overfit; keep the best-val weights too
                torch.save(dict(cfg=model.cfg, state=model.state_dict(), vocab=vocab, log=log), a.out[:-3] + "_best.pt")
        if (time.time() - t0) / 60 > a.max_minutes:
            print("time cap", flush=True)
            torch.save(dict(cfg=model.cfg, state=model.state_dict(), vocab=vocab, log=log), a.out)
            break


def load(path, dev="cpu"):
    ck = torch.load(path, map_location=dev, weights_only=True)
    m = Gen(**{k: v for k, v in ck["cfg"].items()}).to(dev)
    m.load_state_dict(ck["state"]); m.eval()
    return m, ck["vocab"]


if __name__ == "__main__":
    main()
