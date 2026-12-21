"""AMD MI300X droplet, host side (token stays on the host): inputs for the long GPU jobs.
  B  (ROADMAP C7.11): bigger de novo generator  -> /shared-docker/casmi/data/pool/{pool_meta.parquet,pool_fp.npy,fp_bits.npy}, noise.npz
  A5 (ROADMAP A5):    FPNet A reproduction with the author's published code -> /shared-docker/casmi/fpa/repo (layout of
                      docs/fpnet_a_repro_prompt.md, author's code unchanged)
"""
import glob
import os
import shutil

import kagglehub

D = "/shared-docker/casmi/data"
B = "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
os.makedirs(f"{D}/pool", exist_ok=True)
for f in ("pool_meta.parquet", "pool_fp.npy", "fp_bits.npy"):
    if not os.path.exists(f"{D}/pool/{f}"):
        shutil.copy(kagglehub.dataset_download(B, path=f"casmi26-v2-pool/{f}"), f"{D}/pool/{f}")
c2 = kagglehub.notebook_output_download("noname7n11/casmi26-c2-de-novo-generator")
shutil.copy(sorted(glob.glob(f"{c2}/**/runs/gen/noise.npz", recursive=True), key=len)[0], f"{D}/noise.npz")
print("B inputs ready", sorted(os.listdir(f"{D}/pool")), flush=True)

R = "/shared-docker/casmi/fpa/repo"
if not os.path.exists(f"{R}/scripts/06_train_fpnet.py"):
    pkg = kagglehub.dataset_download("ahmedberatozer/casmi26-training-code")
    spec = kagglehub.dataset_download("ahmedberatozer/casmi26-spec-cache")
    pool = kagglehub.dataset_download("ahmedberatozer/casmi26-v2-pool")
    one = lambda root, pat: sorted(glob.glob(f"{root}/**/{pat}", recursive=True), key=len)[0]
    os.makedirs(f"{R}/work", exist_ok=True)
    shutil.copytree(os.path.dirname(one(pkg, "casmi/fpnet.py")), f"{R}/src/casmi")
    shutil.copytree(os.path.dirname(one(pkg, "scripts/06_train_fpnet.py")), f"{R}/scripts")
    shutil.copytree(os.path.dirname(one(pkg, "logs/log_train_a.txt")), f"{R}/logs")
    sc = os.path.dirname(one(spec, "split.parquet"))
    for f in glob.glob(f"{sc}/spec_*.npy") + [f"{sc}/spec_meta.parquet", f"{sc}/split.parquet"]:
        shutil.copy(f, f"{R}/work/")
    pd_ = os.path.dirname(one(pool, "pool_fp.npy"))
    for f in ("train_structs.parquet", "pool_meta.parquet", "pool_fp.npy", "fp_bits.npy"):
        shutil.copy(f"{pd_}/{f}", f"{R}/work/")
print("A5 layout ready", sorted(os.listdir(f"{R}/work")), flush=True)
