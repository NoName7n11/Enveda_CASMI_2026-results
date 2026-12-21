"""ext_train.build_ext: open-library spectra -> competition train.parquet schema, only new structures, no replica / NIST."""
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).parents[1] / "runs/c4_v4b_ours/code"
pytestmark = pytest.mark.skipif(not (CODE / "casmi/chem.py").exists(), reason="v4b code not downloaded")
sys.path.insert(0, str(CODE))
Chem = pytest.importorskip("rdkit.Chem")

CAFF, ASP, ETOH, PHEN = "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Oc1ccccc1C(=O)O", "CCO", "c1ccccc1O"
k14 = lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]


def mgf_rec(smi, adduct="[M+H]+", lib="", ce="[20.0, 40.0]", prec=195.0877, peaks=((50.0, 10.0), (138.06, 100.0), (110.07, 40.0))):
    pk = "\n".join(f"{a} {b}" for a, b in peaks)
    return (f"BEGIN IONS\nNAME=x\nLIBRARYNAME={lib}\nSMILES={smi}\nMSLEVEL=2\nADDUCT={adduct}\nPEPMASS={prec}\n"
            f"IONMODE=Positive\nCOLLISION_ENERGY={ce}\n{pk}\nEND IONS\n")


@pytest.fixture
def files(tmp_path):
    d = tmp_path / "msnlib"; d.mkdir()
    (d / "a.mgf").write_text(mgf_rec(CAFF) + mgf_rec(ASP) + mgf_rec(ETOH, lib="NIST20") + mgf_rec(PHEN, adduct="[M+Xx]+")
                             + mgf_rec(CAFF, peaks=((50.0, 1.0),)))
    msp = tmp_path / "mb.msp"
    msp.write_text("Name: q\nSMILES: CCN\nPrecursor_type: [M+H]+\nPrecursorMZ: 46.065\nIon_mode: P\n"
                   "Instrument_type: LC-ESI-QTOF\nCollision_energy: 30 eV\nNum Peaks: 3\n30.0 100\n28.0 20\n44.0 5\n\n")
    return [str(d / "a.mgf")], str(msp)


def run(files, train=(), replica=()):
    from casmi_tf.ext_train import build_ext
    return build_ext(files[0], files[1], set(train), set(replica))


def test_no_replica_keys(files):
    assert k14(ASP) not in set(run(files, replica={k14(ASP)}).inchikey14)


def test_train_keys_skipped(files):
    assert k14(CAFF) not in set(run(files, train={k14(CAFF)}).inchikey14)


def test_nist_dropped(files):
    assert k14(ETOH) not in set(run(files).inchikey14)


def test_unknown_adduct_dropped(files):
    assert k14(PHEN) not in set(run(files).inchikey14)


def test_concat_train(files, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from casmi_tf.ext_train import SPEC_COLS, concat_train
    tr = pa.table({c: pa.array([v, v], type=t) for c, t, v in [
        ("inchikey14", pa.string(), "AAAAAAAAAAAAAA"), ("ingest_lib", pa.string(), "gnps"), ("instrument_type", pa.string(), "qTof"),
        ("adduct", pa.string(), "[M+H]+"), ("ionization_mode", pa.string(), "positive"), ("precursor_mz", pa.float64(), 100.0),
        ("precursor_error_ppm", pa.float64(), 1.0), ("collision_energy_ev", pa.list_(pa.float64()), [10.0]),
        ("collision_energy_orig_units", pa.string(), "eV"), ("base_peak_intensity", pa.float64(), 5.0), ("num_peaks", pa.int64(), 1),
        ("ms2_mzs", pa.list_(pa.float64()), [50.0]), ("ms2_normalized_intensities", pa.list_(pa.float64()), [1.0]),
        ("extra", pa.string(), "x")]})
    pq.write_table(tr, tmp_path / "train.parquet", row_group_size=1)
    ext = run(files)
    ext.to_parquet(tmp_path / "ext.parquet")
    out = tmp_path / "all.parquet"
    concat_train(str(tmp_path / "train.parquet"), str(tmp_path / "ext.parquet"), str(out))
    t = pq.read_table(out)
    assert t.column_names == SPEC_COLS and t.num_rows == 2 + len(ext)
    assert t.column("inchikey14").to_pylist()[2:] == ext.inchikey14.tolist()
    assert t.schema.field("collision_energy_ev").type == pa.list_(pa.float64())


@pytest.mark.parametrize("name,mode,want", [("Enterocin M+Na", "Positive", "[M+Na]+"), ("X [M+H]", "Positive", "[M+H]+"),
                                            ("X M-H", "Negative", "[M-H]-"), ("X M+FA", "Negative", "[M+CH2O2-H]-"),
                                            ("X M-H2O+H", "Positive", "[M-H2O+H]+"), ("X [M+H]+", "Positive", "[M+H]+"),
                                            ("X 2M+Na", "Positive", "[2M+Na]+"), ("X Unknown", "Positive", "")])
def test_gnps_adduct_from_name(name, mode, want):
    from casmi_tf.ext_train import gnps_adduct
    assert gnps_adduct({"NAME": name, "IONMODE": mode}) == want


def test_gnps_record_kept(tmp_path):
    d = tmp_path / "gnps"; d.mkdir()
    rec = mgf_rec(CAFF).replace("ADDUCT=[M+H]+\n", "").replace("NAME=x", "NAME=Caffeine M+H")
    (d / "g.mgf").write_text(rec)
    from casmi_tf.ext_train import build_ext
    r = build_ext([str(d / "g.mgf")], None, set(), set()).iloc[0]
    assert r.adduct == "[M+H]+" and r.ingest_lib == "gnps" and r.collision_energy_ev is None


def test_schema(files):
    d = run(files)
    assert sorted(d.inchikey14) == sorted([k14(CAFF), k14(ASP), k14("CCN")])   # few-peak caffeine copy dropped
    r = d[d.inchikey14 == k14(CAFF)].iloc[0]
    assert r.ingest_lib == "pluskal_ms2" and r.ionization_mode == "positive" and r.adduct == "[M+H]+"
    assert max(r.ms2_normalized_intensities) == 1.0 and list(r.ms2_mzs) == sorted(r.ms2_mzs) and r.num_peaks == len(r.ms2_mzs) == 3
    assert list(r.collision_energy_ev) == [round(20 * 195.0877 / 500, 1), round(40 * 195.0877 / 500, 1)]  # NCE -> eV as train
    m = d[d.inchikey14 == k14("CCN")].iloc[0]
    assert m.ingest_lib == "massbank" and list(m.collision_energy_ev) == [30.0] and m.instrument_type == "LC-ESI-QTOF"
    assert np.isnan(r.precursor_error_ppm) and set(d.columns) >= {"normalized_smiles", "molecular_formula", "base_peak_intensity",
                                                                   "collision_energy_orig_units", "precursor_mz"}
