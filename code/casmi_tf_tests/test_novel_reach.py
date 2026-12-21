from pathlib import Path

import pandas as pd
import pytest

from casmi_tf import novel_reach

CODE = Path(__file__).parents[1] / "runs/c4_upload/casmi26-v4b-models/code"


@pytest.mark.skipif(not CODE.exists(), reason="engine code bundle not local")
def test_reach_oracle_parents_and_self_excluded():
    pool = pd.DataFrame({"key": ["NGSWKAQJJWESNS", "XX_truth_self", "BSYNRYMUTXBXSQ"],   # p-coumaric acid, (truth), aspirin
                         "smiles": ["Oc1ccc(cc1)C=CC(=O)O", "COc1ccc(cc1)C=CC(=O)O", "CC(=O)Oc1ccccc1C(=O)O"]})
    q = pd.DataFrame({"inchikey14": ["XX_truth_self"], "smiles": ["COc1ccc(cc1)C=CC(=O)O"]})   # p-methoxycinnamic acid
    out = novel_reach.reach(str(CODE), pool, q, ks=(1, 2))
    r = out.iloc[0]
    assert r.top1_key != "XX_truth_self"                 # the truth's own pool row is never a parent
    assert r.hit_k1 and r.hit_k2 and 0.3 < r.max_tanimoto < 1.0   # coumaric acid + CH2 = the truth
    assert r.n_prod_k1 >= 1
