from casmi_tf.fuse import group_rerank


def test_group_rerank_only_swaps_within_formula():
    base = [4, 3, 2, 1]
    ours = [0, 0, 0, 10]  # last candidate is strongly preferred by our models
    forms = ["A", "B", "A", "A"]
    order = group_rerank(base, ours, forms, gamma=5.0)
    assert order[1] == 1  # the B slot never moves
    assert order[0] == 3  # best A by ours takes the first A slot
    assert sorted(order) == [0, 1, 2, 3]


def test_gamma_zero_keeps_base_order():
    assert group_rerank([3, 2, 1], [0, 5, 9], ["A", "A", "A"], gamma=0.0) == [0, 1, 2]


def test_freeze_protects_top():
    order = group_rerank([3, 2, 1], [0, 0, 9], ["A", "A", "A"], gamma=5.0, freeze=1)
    assert order[0] == 0 and order[1] == 2
