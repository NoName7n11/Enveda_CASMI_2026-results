"""Lever 3: congener-seeded generation for Engine 1 (casmi26-v4b-models, MIT; this wrapper ours).

install(E) wraps E.generate (already the V1FE recording hook). After the library-analog parents, it derives from
E.extra_parents = [(smiles, sim), ...] (top candidates of spectrally similar molecules in the same test batch), with
the engine's own derive() / mass tolerance / filters. Products carry parent = -1 (no library structure; the
derivation family skips them as it skips unsupported products), sim = spectral cosine to that neighbour,
tan = Tanimoto to the parent. Capped separately (max_extra) so the shipped generation budget is untouched.
"""
import numpy as np

MAX_EXTRA = 100


def neighbour_parents(i, M, lists, modes, keys_of=None, t=0.5, k=3, skip=frozenset()):
    """(smiles, cos) parents for molecule i: top-k of every other same-polarity molecule j with M[i, j] >= t."""
    out, seen = [], set()
    for j in np.argsort(-M[i]):
        if M[i, j] < t:
            break
        if j == i or modes[j] != modes[i]:
            continue
        for r, s in enumerate(lists[j][:k]):
            if s in seen or (keys_of is not None and keys_of[j][r] in skip):
                continue
            seen.add(s); out.append((s, float(M[i, j])))
    return out


def install(E, max_extra=MAX_EXTRA):
    from casmi import chem, derive
    from casmi import frag as fragmod
    base = E.generate
    E.extra_parents = []

    def generate_cong(analogs, target, exclude_keys):
        out = base(analogs, target, exclude_keys)
        if not E.extra_parents:
            return out
        n_base = len(out)
        try:
            return extra(out, target, exclude_keys)
        except Exception as e:  # noqa: BLE001 - never lose the shipped products over the congener extra
            print('[G23] congener generation failed, shipped products kept:', repr(e), flush=True)
            del out[n_base:]
            E._last_gen = out
            return out

    def extra(out, target, exclude_keys):
        tol = max(E.cfg.gen_tol_da, target * E.cfg.ppm_win * 1e-6)
        seen = set(exclude_keys) | {x["key"] for x in out}
        n0 = len(out)
        for psmi, sim in E.extra_parents:
            pp = chem.mol_props(psmi)
            pfp = chem.raw_fingerprint(psmi)
            if pp is None or pfp is None:
                continue
            pfp = pfp[E.pool.bits].astype(np.float32)
            try:
                prods = derive.derive(psmi, target - pp[1], tol=tol, max_steps=2, max_per_analog=E.cfg.gen_max_per_parent)
            except Exception:  # noqa: BLE001 - as Engine.generate
                prods = []
            for s in prods:
                std = chem.standardize_smiles(s)
                k = chem.score_key(std) if std else None
                if k is None or k in seen:
                    continue
                p = chem.mol_props(std)
                fp = chem.raw_fingerprint(std) if p is not None and abs(p[1] - target) <= tol else None
                if fp is None:
                    continue
                fp = fp[E.pool.bits].astype(np.float32)
                inter = float((fp * pfp).sum()); tan = inter / (fp.sum() + pfp.sum() - inter + 1e-9)
                seen.add(k)
                out.append(dict(smiles=std, key=k, formula=p[0], mass=p[1], n_heavy=p[2], fp=fp,
                                frags=fragmod.fragments_for_smiles(std), sim=sim, steps=1, tan=tan, parent=-1,
                                raw=s, combo=None))
                if len(out) - n0 >= max_extra:
                    E._last_gen = out
                    return out
        E._last_gen = out
        return out

    E.generate = generate_cong
    return E
