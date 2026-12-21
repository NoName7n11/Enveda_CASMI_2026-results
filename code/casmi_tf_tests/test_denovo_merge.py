import numpy as np

from casmi_tf.denovo_merge import patched_bundle


class FakeChem:
    @staticmethod
    def score_key(s):
        return s.upper()


def test_patched_bundle_drops_truth_and_appends_generated():
    def orig(target):
        return ["a", "b", "c"], {"ls": np.array([1.0, 2.0, 3.0], np.float32), "sm": np.array([1, 0, 1], np.uint8)}
    smis, pri = patched_bundle(orig, {}, ["x", "y"], 5.0, "B", FakeChem)(100.0)
    assert smis == ["a", "c", "x", "y"]
    assert pri["ls"].tolist() == [1.0, 3.0, 5.0, 5.0] and pri["sm"].tolist() == [1, 1, 0, 0] and pri["sm"].dtype == np.uint8
    smis, pri = patched_bundle(orig, {}, [], 5.0, None, FakeChem)(100.0)
    assert smis == ["a", "b", "c"] and pri["ls"].tolist() == [1.0, 2.0, 3.0]
