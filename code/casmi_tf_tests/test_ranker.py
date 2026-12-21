from casmi_tf.ranker import mrr_at


def test_mrr_at():
    # q1: truth ranked 2nd; q2: truth absent -> 0
    rr = mrr_at([0.9, 0.5, 0.1, 0.3], [0, 1, 0, 0], ["q1", "q1", "q1", "q2"])
    assert rr["q1"] == 0.5 and rr["q2"] == 0.0
