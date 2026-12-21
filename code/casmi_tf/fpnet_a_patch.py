"""Resume fix for the author's scripts/06_train_fpnet.py (casmi26-training-code): keep `best` across --resume.

Unpatched, `best` restarts at -1 on resume, so the first validation after a resume overwrites the best-EMA output
(--out) even when it scores worse than the earlier best. Training itself (model, EMA, AdamW, step -> LR) is unchanged.

  python -m casmi_tf.fpnet_a_patch scripts/06_train_fpnet.py
"""
import sys

EDITS = [
    ("    best = -1.0\n",
     "    best = ck.get('best', -1.0) if start else -1.0  # patch: keep best across --resume\n"),
    ("extra=dict(ema=ema.state_dict(), opt=opt.state_dict()))",
     "extra=dict(ema=ema.state_dict(), opt=opt.state_dict(), best=best))"),
]


def patch(src):
    for old, new in EDITS:
        assert src.count(old) == 1, f"edit target not found exactly once: {old!r}"
        src = src.replace(old, new)
    return src


if __name__ == "__main__":
    p = sys.argv[1]
    s = open(p, encoding="utf-8").read()
    open(p, "w", encoding="utf-8").write(patch(s))
    print("patched", p)
