"""C4: build a drop-in replacement for the casmi26-v4b-models dataset folder, swapping only
ranker_v4b.pkl for our ranker_ours.pkl (C3 output) and fpnet_0.pt is left untouched here --
the engine bank swap (fpnet_full1, C1 output) is a separate dataset attached alongside this one.

Everything else (code/, fe_A.pt, fe_B.pt, fe_D.pt, fpnet_0.pt) is copied byte-for-byte from the
shipped dataset so MANIFEST.json's hashes keep matching except the one entry we deliberately
replace, which we re-hash in place.

    python -m casmi_tf.build_c4_dataset --src <downloaded casmi26-v4b-models dir> --ranker runs/c3/ranker_ours.pkl --out runs/c4_v4b
"""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path


def sha256(path, n=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="local copy of the shipped casmi26-v4b-models/ folder")
    ap.add_argument("--ranker", default="", help="our ranker_ours.pkl (C3 output); omitted = keep the shipped ranker")
    ap.add_argument("--engine_cfg", default="", help="EngineCfg default overrides in code/casmi/engine.py, e.g. "
                                                     "gen_n_analog=20,gen_min_sim=0.15,gen_max_total=300 (C8)")
    ap.add_argument("--replace", default="", help="model files to swap, e.g. fe_A.pt=runs/c1_out/fpnet_full1.pt,fe_B.pt=... "
                                                  "(G1: our C1 FPNet in every view slot, matching the C3 simulation)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    man_path = out / "MANIFEST.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))

    if args.ranker:
        ranker_dst = out / "ranker_v4b.pkl"
        ranker_dst.unlink()
        shutil.copyfile(args.ranker, ranker_dst)
        old_hash = man["files"]["ranker_v4b.pkl"]
        man["files"]["ranker_v4b.pkl"] = new_hash = sha256(ranker_dst)
        man["ranker"]["source"] = "ours: casmi_tf/sim_ranker.py (C3, compliance track)"
        print(f"ranker_v4b.pkl: {old_hash[:16]} -> {new_hash[:16]}")

    for kv in filter(None, args.replace.split(",")):
        rel, src_file = kv.split("=")
        assert rel in man["files"], f"{rel} not in MANIFEST"
        (out / rel).unlink()
        shutil.copyfile(src_file, out / rel)
        man["files"][rel] = sha256(out / rel)
        print(f"{rel} <- {src_file}")

    if args.engine_cfg:
        eng = out / "code" / "casmi" / "engine.py"
        text = eng.read_bytes().decode("utf-8")  # bytes in/out: keeps the shipped line endings exactly
        for kv in args.engine_cfg.split(","):
            k, v = kv.split("=")
            pat = re.compile(rf"^(    {k}: \w+ = )([^\s#]+)", re.M)
            assert len(pat.findall(text)) == 1, f"EngineCfg field {k} not found exactly once"
            text = pat.sub(lambda m: m.group(1) + v, text)
        eng.write_bytes(text.encode("utf-8"))
        man["files"]["code/casmi/engine.py"] = sha256(eng)
        print(f"engine.py EngineCfg overrides: {args.engine_cfg}")

    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")

    bad = []
    for rel, h in sorted(man["files"].items()):
        p = out / rel
        if not p.exists() or sha256(p) != h:
            bad.append(rel)
    assert not bad, f"patched dataset fails its own MANIFEST check: {bad}"
    print(f"patched dataset at {out}, {len(man['files'])} files, self-check OK")


if __name__ == "__main__":
    main()
