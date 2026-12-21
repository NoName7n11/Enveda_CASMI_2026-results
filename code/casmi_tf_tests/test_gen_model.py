import numpy as np
import torch

from casmi_tf import gen_data, gen_model


def test_tokens_and_formula():
    assert gen_data.tokens("C[C@H](N)C(=O)O") == ["C", "[C@H]", "(", "N", ")", "C", "(", "=", "O", ")", "O"]
    assert gen_data.tokens("Clc1ccc(Br)cc1") [0] == "Cl"
    v = gen_data.formula_vec("C9H8ClNO4Se")
    assert v[gen_data.ELEMENTS.index("C")] == 9 and v[gen_data.ELEMENTS.index("Cl")] == 1 and v[-1] == 1
    assert gen_data.formula_vec("C2H6N+") is None


def test_noise_model_quantiles():
    rng = np.random.default_rng(0)
    true = rng.random((400, 3)) < 0.3
    prob = np.where(true, 0.7 + 0.3 * rng.random(true.shape), 0.2 * rng.random(true.shape))
    nm = gen_model.NoiseModel.fit(prob, true)
    s = nm.sample(torch.as_tensor(true), torch.Generator().manual_seed(0)).numpy()
    assert (s[true] >= 0.69).all() and (s[~true] <= 0.21).all()      # draws stay inside each conditional range
    assert gen_model.NoiseModel().sample(torch.as_tensor(true), torch.Generator().manual_seed(0)).shape == true.shape


def test_causal_mask_and_overfit_sample():
    torch.manual_seed(0)
    vocab = list(gen_data.SPECIAL) + ["C", "O", "N", "(", ")", "="]
    m = gen_model.Gen(nbits=16, nform=13, vocab=len(vocab), d=64, layers=2, heads=4, prefix=2, maxlen=12)
    prob, form = torch.rand(2, 16), torch.zeros(2, 13)
    t = torch.tensor([[1, 4, 5, 4, 2], [1, 4, 6, 4, 2]])
    a = m.eval()(prob, form, t)
    b = m(prob, form, torch.cat([t[:, :3], torch.tensor([[7, 7], [7, 7]])], 1))
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-5)               # position i never sees tokens after i
    # overfit two (fingerprint -> SMILES) pairs, then sampling from each fingerprint returns its own SMILES
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    prob = torch.tensor([[1.0] * 8 + [0.0] * 8, [0.0] * 8 + [1.0] * 8])
    for _ in range(300):
        m.train()
        lg = m(prob, form, t[:, :-1])
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, len(vocab)), t[:, 1:].reshape(-1), ignore_index=0)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    for i, want in enumerate(("COC", "CNC")):
        got = {gen_model.decode(s, vocab) for s in m.sample(prob[i], form[i], 8, temp=0.5, seed=1)}
        assert got == {want}, (i, got)
