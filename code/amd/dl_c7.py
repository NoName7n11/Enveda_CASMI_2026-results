"""ROADMAP C7.9 on the AMD MI300X droplet, host side: fetch the merge-gate inputs with kagglehub into /shared-docker/casmi/data
(the docker container `rocm` sees /shared-docker). Token: KAGGLE_API_TOKEN from /root/.kaggle/access_token (host only).
Writes data/paths.json with container-visible paths."""
import glob
import json
import os
import shutil

import kagglehub

D = "/shared-docker/casmi/data"
os.makedirs(f"{D}/v3code/casmi", exist_ok=True)
B = "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
for c in ["__init__", "build", "chem", "derive", "engine", "fpnet", "frag", "graphs", "library", "pool", "ranker", "spectra",
          "structs", "traindata", "xenc"]:
    shutil.copy(kagglehub.dataset_download(B, path=f"casmi26-v3-models/code/casmi/{c}.py"), f"{D}/v3code/casmi/{c}.py")


def cp(src, name):
    shutil.copy(src, f"{D}/{name}")
    return f"{D}/{name}"


P = {"v3a": cp(kagglehub.dataset_download(B, path="casmi26-v3-models/fpnet_0.pt"), "fpnet_0.pt"),
     "v3b": cp(kagglehub.dataset_download(B, path="casmi26-v3-models/fpnet_1.pt"), "fpnet_1.pt"),
     "dreams": cp(kagglehub.dataset_download(B, path="casmi26-v4b-models/code/casmi/dreams_model.py"), "dreams_model.py"),
     "pool_meta": cp(kagglehub.dataset_download(B, path="casmi26-v2-pool/pool_meta.parquet"), "pool_meta.parquet"),
     "train": cp(kagglehub.competition_download("enveda-CASMI26-molecule-id-mass-spectra", path="train.parquet"), "train.parquet")}
c9 = kagglehub.notebook_output_download("noname7n11/casmi26-c9-own-fe-d-dreams-finetune")
P["d"] = cp(sorted(glob.glob(f"{c9}/**/fe/fe_D.pt", recursive=True), key=len)[0], "fe_D.pt")
c2 = kagglehub.notebook_output_download("noname7n11/casmi26-c2-de-novo-generator")
P["gen"] = cp(sorted(glob.glob(f"{c2}/**/runs/gen/gen.pt", recursive=True), key=len)[0], "gen.pt")
P["held"] = cp(sorted(glob.glob(f"{c2}/**/runs/gen/held.npz", recursive=True), key=len)[0], "held.npz")
json.dump({k: P[k] for k in ("v3a", "v3b", "d")}, open(f"{D}/models.json", "w"))
json.dump(P, open(f"{D}/paths.json", "w"), indent=1)
print(json.dumps(P, indent=1))
