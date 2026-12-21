import numpy as np
import pandas as pd

from casmi_tf import gen_pc


def test_select_rows_by_popularity_within_mass():
    mass = np.array([50., 200., 300., 700., 400., 150.])
    ls = np.array([9., 1., 5., 9., 0., 2.]); lp = np.zeros(6); npf = np.array([0, 0, 0, 0, 1, 0])
    assert list(gen_pc.select_rows(mass, ls, lp, npf, 2)) == [2, 4]        # 0 / 3 out of mass range; np flag = +3


def test_encode_pairs_skips_known_unknown_tokens_and_duplicates():
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>", "C", "O", "(", ")", "=", "c", "1"]
    df = pd.DataFrame(dict(key=["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"],
                           smiles=["CCO", "CCO", "CC(=O)O", "CC(=O)O", "CCN"], formula=["C2H6O"] * 2 + ["C2H4O2"] * 2 + ["C2H7N"],
                           mass=[46., 46., 60., 60., 45.]))
    fp = np.arange(5, dtype=np.uint8)[:, None].repeat(3, 1)
    p = gen_pc.encode_pairs(df, fp, vocab, {"AAAAAAAAAAAAAA"})
    assert list(p["key"]) == ["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]          # A skipped, C once, D has N (not in vocab)
    assert p["fp"][:, 0].tolist() == [1, 2] and p["formula"].shape == (2, 13)
    assert p["tokens"][1, :8].tolist() == [1, 4, 4, 6, 8, 5, 7, 5] and p["tokens"][1, 8] == 2
