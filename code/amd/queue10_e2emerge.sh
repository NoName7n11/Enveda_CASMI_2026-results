#!/bin/bash
# AMD queue 10 (host), 12-03 ~14:55 UTC: E2E-C2 passed the full held-B gate (hit@128 0.224 vs B2 0.128) -> merge-gate
# inputs at n=512 with the E2E decoder (held_e2e.npz: E2E z + emb) -> casmi26-c7-merge-in-e2e -> Kaggle CPU probe.
# E2E-B2 (paused for this, max 2 GPU jobs beside the bigger FPNet) restarts afterwards.
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; O=$C/out_e2em; L=$C/logs; S=$L/status; E=$C/e2e; mkdir -p $O
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
$X -e PC_DREAMS_PY=$D/dreams_model.py -w $C/code rocm python3 -m casmi_tf.denovo_merge gen \
  --held $E/held_e2e.npz --model $E/gen_e2e.pt --v3code $D/v3code --models $D/models.json --train $D/train.parquet \
  --pool_meta $D/pool_meta.parquet --out $O/merge_inE2E_512.npz --n 512 --max 200 > $L/mergegen_E2E.log 2>&1
rc=$?; echo "E2EM exit $rc" >> $S
if [ $rc -eq 0 ]; then
  export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
  /root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-merge-in-e2e', '$O', version_notes='E2E-C2 generator merge inputs n=512 (AMD)')" > $L/upload_e2em.log 2>&1
  echo "E2EM upload done" >> $S
fi
$X -w $C/e2e_b2 rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $C/out/gen_B2.pt \
  --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $C/e2e_b2/e2e_b2.pt \
  --steps 100000 --eval_every 2000 --n_val 2000 --max_minutes 900 > $L/e2e_b2.log 2>&1
echo "E2EB2 exit $?" >> $S
