import re

from casmi_tf.build_green_nb import denovo_cell_src


def test_subprocess_timeout_exceeds_max_s():
    # G30 v2: max_s 6000 with a fixed timeout=5400 killed denovo_infer before it wrote gen_cands.json
    for n, max_s in [(128, 3600.0), (256, 3000.0), (512, 6000.0), (512, 9000.0)]:
        t = int(re.findall(r"timeout=(\d+)\)", denovo_cell_src(0.0, n, max_s))[-1])   # last = the denovo_infer run
        assert t >= max_s + 600, (n, max_s, t)
