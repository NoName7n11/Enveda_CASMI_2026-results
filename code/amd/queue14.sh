#!/bin/bash
# AMD queue 14 (host), 12-03 19:50 UTC. E3d done (120k); s80k gate running (left from queue 13, whose wrapper is stopped).
#  A) gate s120k now, then s100k after the s80k gate -> pick best snapshot by MRR@25 -> E2E merge inputs n=512 -> upload
#  B) E3e: E2E-C2 recipe, 240k-step cosine, snapshots every 40k (gated later)
# GPU processes: s80k gate + one gate + E3e = max 3 (gates are light, ~180 W).
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; W=$C/e2e_long
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
gate() {  # ckpt tag
  $X -w $C/code rocm python3 -m casmi_tf.e2e held --code $C/v4b --ckpt $1 --core $C/code/probe_core2.py --held $D/held.npz \
     --hold_np_iso $D/train.parquet --out ${1%.pt}_held.npz > $L/held_$2.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.e2e export --ckpt $1 --out ${1%.pt}_gen.pt >> $L/held_$2.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.denovo_gate gate --held ${1%.pt}_held.npz --model ${1%.pt}_gen.pt --v3code $D/v3code \
     --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp 1.0 \
     --out $C/out_full/gate_$2.parquet > $L/full_$2.log 2>&1
  echo "FULL $2 exit $?" >> $S
}
E=$C/e2e_xl; mkdir -p $E/work && for f in spec_it.npy spec_meta.parquet spec_mz.npy spec_off.npy train_structs.parquet pool_meta.parquet pool_fp.npy fp_bits.npy; do ln -sf $C/fpa/repo/work/$f $E/work/$f; done
( $X -w $E rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $D/gen.pt \
    --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $E/e2e_xl.pt \
    --steps 240000 --eval_every 4000 --n_val 2000 --max_minutes 600 --keep_every 40000 > $L/e2e_xl.log 2>&1
  echo "E2EXL exit $?" >> $S ) &
gate $W/e2e_long_s120000.pt E2Elong_s120000
until grep -q "^FULL E2Elong_s80000 exit" $S; do sleep 60; done
gate $W/e2e_long_s100000.pt E2Elong_s100000
# best snapshot by MRR@25 among the E3d gates
best=$(for s in 20000 40000 60000 80000 100000 120000; do m=$(grep -o "MRR@25 [0-9.]*" $L/full_E2Elong_s$s.log 2>/dev/null | tail -1 | cut -d" " -f2); [ -n "$m" ] && echo "$m $s"; done | sort -rn | head -1 | cut -d" " -f2)
echo "E3D BEST s$best" >> $S
O=$C/out_e2em2; mkdir -p $O
$X -e PC_DREAMS_PY=$D/dreams_model.py -w $C/code rocm python3 -m casmi_tf.denovo_merge gen \
  --held $W/e2e_long_s${best}_held.npz --model $W/e2e_long_s${best}_gen.pt --v3code $D/v3code --models $D/models.json --train $D/train.parquet \
  --pool_meta $D/pool_meta.parquet --out $O/merge_inE2Ed_512.npz --n 512 --max 200 > $L/mergegen_E2Ed.log 2>&1
rc=$?; echo "E2EDM exit $rc" >> $S
if [ $rc -eq 0 ]; then
  echo "s$best" > $O/snapshot.txt
  export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
  /root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-merge-in-e2ed', '$O', version_notes='E3d best-gate snapshot merge inputs n=512 (AMD)')" > $L/upload_e2edm.log 2>&1
  echo "E2EDM upload done" >> $S
fi
wait
echo "Q14 DONE" >> $S
