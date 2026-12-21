import pandas as pd

from casmi_tf import queries


def test_class_rules(tmp_path):
    # NP structure A: timsTOF spectra + a public Orbitrap spectrum -> class 1 and class 2 queries.
    # NP structure B: timsTOF only -> class 2 only.
    rows = [
        ("AAAA", "CCO", "C2H6O", "enveda-np-examples", "timsTOF"),
        ("AAAA", "CCO", "C2H6O", "enveda-np-examples", "timsTOF"),
        ("AAAA", "CCO", "C2H6O", "gnps", "Orbitrap"),
        ("BBBB", "CCN", "C2H7N", "enveda-np-examples", "timsTOF"),
        ("CCCC", "CCC", "C3H8", "gnps", "Orbitrap"),
    ]
    df = pd.DataFrame(rows, columns=["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib",
                                     "instrument_type"])
    df["adduct"] = "[M+H]+"
    p = tmp_path / "train.parquet"
    df.to_parquet(p)
    q = queries.build(str(p), n_holdout=0).set_index("qid")
    assert set(q.index) == {"AAAA_c1", "AAAA_c2", "BBBB_c2"}
    assert q.loc["AAAA_c1", "lib_drop_rows"] == [0, 1]  # only its timsTOF rows leave the library
    assert q.loc["AAAA_c2", "lib_drop_rows"] == [0, 1, 2]  # every spectrum leaves
    assert bool(q.loc["AAAA_c2", "pool_drop"]) and not bool(q.loc["AAAA_c1", "pool_drop"])
