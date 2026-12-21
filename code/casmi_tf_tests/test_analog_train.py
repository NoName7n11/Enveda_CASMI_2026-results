import base64
import hashlib
import lzma

import pandas as pd

from casmi_tf.analog_train import extract, mrr_by


def test_mrr_by_ranks_truth_within_query():
    df = pd.DataFrame({"qid": ["a", "a", "a", "b", "b"], "s": [3, 2, 1, 1, 5], "label": [0, 1, 0, 1, 0]})
    assert mrr_by(df, "s") == (1 / 2 + 1 / 2) / 2


def test_extract_checks_sha(tmp_path):
    files = {n: b"x = 1\n" for n in ("analog_core.py", "analog_gen.py", "frag_rescore.py", "analog_fpnet.py",
                                      "analog_ranker3.txt")}
    ent = {n: (hashlib.sha256(d).hexdigest(), base64.b85encode(lzma.compress(d)).decode()) for n, d in files.items()}
    raw = tmp_path / "cell.py"
    raw.write_text(f"for _n, (_s, _p) in {ent!r}.items():\n    pass\n", encoding="utf-8")
    assert "analog_core.py" in extract(raw, tmp_path / "out")
    bad = dict(ent, **{"analog_core.py": ("0" * 64, ent["analog_core.py"][1])})
    raw.write_text(f"d = {bad!r}\n", encoding="utf-8")
    try:
        extract(raw, tmp_path / "out2")
    except AssertionError:
        return
    raise AssertionError("bad sha accepted")
