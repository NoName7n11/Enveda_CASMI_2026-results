"""W0.3: per-key union of two merge-input files (denovo_merge gen) -> one file; same keys / z / mass required."""
import json, sys
import numpy as np

out = sys.argv[3]
A, B = (dict(np.load(p)) for p in sys.argv[1:3])
assert list(A["key"]) == list(B["key"]), "different held-B key order"
assert np.allclose(A["z"], B["z"]) and np.allclose(A["mass"], B["mass"])
gen = []
for ga, gb in zip(A["gen"], B["gen"]):
    la, lb = json.loads(str(ga)), json.loads(str(gb))
    seen = {json.dumps(x, sort_keys=True) for x in la}
    gen.append(json.dumps(la + [x for x in lb if json.dumps(x, sort_keys=True) not in seen]))
A["gen"] = np.array(gen)
np.savez(out, **A)
n_a = np.mean([len(json.loads(str(g))) for g in np.load(sys.argv[1])["gen"]]); n_u = np.mean([len(json.loads(g)) for g in gen])
print(f"union {len(gen)} keys, mean candidates {n_a:.1f} -> {n_u:.1f} -> {out}")
