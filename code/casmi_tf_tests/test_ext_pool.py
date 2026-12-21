"""ext_pool.augment: append external structures to the training pool with the shipped fingerprint encoding."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
CODE = ROOT / "runs/c4_v4b_ours/code"
POOL = ROOT / "runs/v2pool"
pytestmark = pytest.mark.skipif(not (CODE / "casmi/chem.py").exists(), reason="v4b code not downloaded")
sys.path.insert(0, str(CODE))
Chem = pytest.importorskip("rdkit.Chem")
k14 = lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]


@pytest.mark.skipif(not (POOL / "pool_fp.npy").exists(), reason="v2 pool not downloaded")
def test_fp_matches_shipped_pool():
    from casmi_tf.ext_pool import fp_rows
    pm = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key", "smiles", "pid"]).sample(300, random_state=0)
    fp, keys, failed = fp_rows(pm.smiles.tolist(), np.load(POOL / "fp_bits.npy"), 2)
    assert not failed
    assert (fp == np.load(POOL / "pool_fp.npy", mmap_mode="r")[pm.pid.values]).all()
    assert keys == pm.key.tolist()


@pytest.fixture
def toy(tmp_path):
    from casmi import structs
    smi = ["CCO", "c1ccccc1O", "CC(=O)O"]
    df, raw = structs.process_smiles(smi, workers=1, standardize=True)
    bits = np.arange(0, 400, 3)
    sel = np.packbits(np.unpackbits(raw, axis=1)[:, bits], axis=1)
    d = tmp_path / "pool"; d.mkdir()
    np.save(d / "fp_bits.npy", bits); np.save(d / "pool_fp.npy", sel); np.save(d / "train_fp_sel.npy", sel[:2])
    pd.DataFrame(dict(key=df.key, smiles=df.smiles, formula=df.formula, mass=df.mass, n_heavy=df.n_heavy.astype("int16"),
                      src=np.int8(1), train_sid=[0, 1, -1], np_likeness=np.nan, pid=np.arange(3))).to_parquet(d / "pool_meta.parquet")
    pd.DataFrame(dict(inchikey14=[k14(s) for s in smi[:2]], smiles=df.smiles[:2], formula_given=df.formula[:2], n_spec=1, n_tims=0,
                      libmask=0, formula=df.formula[:2], mass=df.mass[:2], n_heavy=df.n_heavy[:2], key=df.key[:2],
                      rawkey=df.rawkey[:2], sid=np.arange(2))).to_parquet(d / "train_structs.parquet")
    return d, bits


def ext_df(smiles):
    return pd.DataFrame(dict(inchikey14=[k14(s) if Chem.MolFromSmiles(s) else "BADBADBADBADBA" for s in smiles],
                             normalized_smiles=smiles, ingest_lib="gnps"))


def test_ids_contiguous(toy, tmp_path):
    from casmi_tf.ext_pool import augment
    d, bits = toy
    out = tmp_path / "out"
    augment(str(d), ext_df(["CCN", "CCCl", "CC(=O)O"]), str(out), 1)   # acetic acid: in pool (candidate), not in train
    pm, ts = pd.read_parquet(out / "pool_meta.parquet"), pd.read_parquet(out / "train_structs.parquet")
    assert ts.sid.tolist() == [0, 1, 2, 3, 4] and pm.pid.tolist() == [0, 1, 2, 3, 4]   # acetic acid reuses pid 2
    assert pd.read_parquet(d / "pool_meta.parquet").equals(pm.iloc[:3].reset_index(drop=True).astype(pm.dtypes))
    assert np.load(out / "pool_fp.npy").shape[0] == 5 and np.load(out / "train_fp_sel.npy").shape[0] == 5
    assert dict(zip(pm.key, pm.train_sid))[ts.key[2]] == 2
    assert set(ts.key[2:]) <= set(pm.key)                                    # every train struct resolves to a pool row
    assert (np.load(out / "train_fp_sel.npy")[4] == np.load(out / "pool_fp.npy")[2]).all()
    assert set(pd.read_parquet(out / "ext_train.parquet").inchikey14) == set(ts.inchikey14[2:])


def test_unparsable_smiles_dropped(toy, tmp_path):
    from casmi_tf.ext_pool import augment
    d, _ = toy
    out = tmp_path / "out"
    augment(str(d), ext_df(["CCN", "C1CC(("]), str(out), 1)
    assert len(pd.read_parquet(out / "train_structs.parquet")) == 3
    assert json.load(open(out / "EXT.json"))["failed"] == ["C1CC(("]


def test_tautomer_of_train_skipped(toy, tmp_path):
    from casmi import chem
    from casmi_tf.ext_pool import augment
    d, _ = toy
    taut = "O=C1C=CC=CC1"                                           # keto tautomer of phenol (a train structure)
    assert k14(taut) != k14("c1ccccc1O") and chem.score_key(taut) == chem.score_key("c1ccccc1O")
    out = tmp_path / "out"
    augment(str(d), ext_df([taut, "CCN"]), str(out), 1)
    ts = pd.read_parquet(out / "train_structs.parquet")
    assert len(ts) == 3 and ts.inchikey14[2] == k14("CCN")
