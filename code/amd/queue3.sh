#!/bin/bash
# AMD queue 3 (host): C7.10 follow-up on the C2 generator (runs beside the long jobs; small GPU share).
#   gate at temperature 0.7 and 0.5 on 200 held-B (C7.10 had 100: t1.0 0.100 -> t0.7 0.140)
#   merge-gate inputs at n=128 with temperature 0.7 / 0.5 -> dataset noname7n11/casmi26-c7-merge-in-temp
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; O=$C/out_temp; L=$C/logs; S=$L/status
mkdir -p $O
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code -e PC_DREAMS_PY=$D/dreams_model.py -w $C/code rocm"
for t in 0.7 0.5; do
  $X python3 -m casmi_tf.denovo_gate gate --held $D/held.npz --model $D/gen.pt --v3code $D/v3code --fp_bits $D/pool/fp_bits.npy \
     --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 200 --temp $t --out $O/gate_t$t.parquet > $L/gate_t$t.log 2>&1
  $X python3 -m casmi_tf.denovo_merge gen --held $D/held.npz --model $D/gen.pt --v3code $D/v3code --models $D/models.json \
     --train $D/train.parquet --pool_meta $D/pool_meta.parquet --out $O/merge_in128_t$t.npz --n 128 --max 200 --temp $t > $L/mergegen_t$t.log 2>&1
  echo "T$t exit $?" >> $S
done
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
cp $L/gate_t*.log $O/
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-merge-in-temp', '$O', version_notes='C7.10 follow-up: gate + merge inputs at temperature 0.7 / 0.5 (AMD MI300X)')" > $L/upload_temp.log 2>&1
echo "Q3 DONE" >> $S
