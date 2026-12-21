import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from casmi_tf import pc_decoys

CODE = Path(__file__).parents[1] / "runs/c4d_upload/casmi26-v4b-models/code"


@pytest.mark.skipif(not CODE.exists(), reason="engine code bundle not local")
def test_build_encodes_like_channel_and_drops_truth(tmp_path):
    sys.path.insert(0, str(CODE))
    from casmi import chem
    smis = ["CCO", "COC", "OCC", "CCCO", "CC(C)O", "COCC"]   # ethanol / dimethyl ether isomers, propanol isomers
    mass = np.array([chem.mol_props(s)[1] for s in smis])
    o = np.argsort(mass, kind="stable"); smis = [smis[i] for i in o]; mass = mass[o]
    enc = [s.encode() for s in smis]
    off = np.cumsum([0] + [len(e) for e in enc]).astype(np.int64)
    pc = tmp_path / "pc"; pc.mkdir()
    np.save(pc / "pc_mass.npy", mass); np.save(pc / "pc_off.npy", off)
    np.save(pc / "pc_smiles.npy", np.frombuffer(b"".join(enc), np.uint8))
    pool = tmp_path / "pool"; pool.mkdir()
    bits = np.arange(len(chem.raw_fingerprint("CCO")))[::3]
    np.save(pool / "fp_bits.npy", bits)
    psmi = ["CCO", "CCCO"]   # the two training structures
    pd.DataFrame({"key": ["k_eth", "k_prop"], "mass": [chem.mol_props(s)[1] for s in psmi]}).to_parquet(pool / "pool_meta.parquet")
    pd.DataFrame({"key": ["k_eth", "k_prop"]}).to_parquet(pool / "train_structs.parquet")
    np.save(pool / "pool_fp.npy", np.stack([np.packbits(chem.raw_fingerprint(s)[bits]) for s in psmi]))
    out = tmp_path / "d.npz"
    pc_decoys.build(str(CODE), str(pool), str(pc), str(out), per=6, n_proc=1)
    z = np.load(out)
    got = {smis[i] for i in z["pc_index"]}
    assert got == {"COC", "CC(C)O", "COCC"}   # truths CCO / CCCO and CCO's fp twin OCC dropped; windows by mass
    for i, f in zip(z["pc_index"], z["fp"]):
        assert (f == np.packbits(chem.raw_fingerprint(smis[i])[bits])).all()   # channel encoding, no standardisation
    assert (np.diff(z["mass"]) >= 0).all()


def test_install_negatives_in_window_and_never_truth(tmp_path):
    nb = 4
    pfp = np.array([[1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0]], np.uint8)
    dfp = np.array([[9, 0, 0, 0], [1, 0, 0, 0], [8, 0, 0, 0], [7, 0, 0, 0]], np.uint8)   # decoy 1 equals pool row 0
    np.savez(tmp_path / "d.npz", fp=dfp, mass=np.array([100.0, 100.0005, 100.0008, 300.0]), pc_index=np.arange(4))
    D = SimpleNamespace(pmass=np.array([100.0, 200.0, 300.0]), PFP=torch.from_numpy(pfp), K=8, ppm=10.0,
                        rng=np.random.default_rng(0), nbits=nb * 8)
    D.negatives = lambda pos: np.zeros((len(pos), D.K), np.int64) + 2
    pc_decoys.install(D, tmp_path / "d.npz", 0.5)
    assert D.PFP.shape == (7, nb) and D.doff == 3
    for _ in range(50):
        out = D.negatives(np.array([0, 1, 2]))
        assert set(out[0, :4]) <= {3, 5, 2} and 4 not in out[0]   # window of 100 Da, decoy equal to truth skipped
        assert (out[1] == 2).all()                                 # no decoy within 10 ppm of 200
        assert set(out[2, :4]) == {6} and (out[2, 4:] == 2).all()  # only decoy 3 is near 300; rest untouched
