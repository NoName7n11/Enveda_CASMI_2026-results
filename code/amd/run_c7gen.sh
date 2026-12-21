#!/bin/bash
# ROADMAP C7.9 on the AMD MI300X droplet (host): inputs -> denovo_merge gen at n=512 and n=1024 in the rocm container -> upload.
set -euo pipefail
C=/shared-docker/casmi; D=$C/data; O=$C/out
mkdir -p "$O"
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
[ -f "$D/paths.json" ] || /root/kgl/bin/python "$C/code/../dl_c7.py"
for N in 512 1024; do
  [ -f "$O/merge_in$N.npz" ] && continue
  docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code -e PC_DREAMS_PY=$D/dreams_model.py -w $C/code rocm \
    python3 -m casmi_tf.denovo_merge gen --held $D/held.npz --model $D/gen.pt --v3code $D/v3code --models $D/models.json \
    --train $D/train.parquet --pool_meta $D/pool_meta.parquet --out $O/merge_in$N.npz --n $N --max 200
done
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-merge-in-512', '$O', version_notes='C7.9 merge inputs n=512 / 1024 (AMD MI300X)')"
echo C7.9 DONE
