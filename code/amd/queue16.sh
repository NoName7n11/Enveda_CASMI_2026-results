#!/bin/bash
# AMD queue 16 (host), 12-04 ~00:00 UTC: after E3e (240k) ends -> E3f 400k-step run; after the s240k gate -> best-E3e-snapshot
# merge inputs n=512 -> casmi26-c7-merge-in-e2exl. Gates of E3f snapshots run one at a time beside it.
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; XL=$C/e2e_xl; F=$C/e2e_f
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
gate() {  # ckpt-stem tag
  $X -w $C/code rocm python3 -m casmi_tf.e2e held --code $C/v4b --ckpt $1.pt --core $C/code/probe_core2.py --held $D/held.npz \
     --hold_np_iso $D/train.parquet --out ${1}_held.npz > $L/held_$2.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.e2e export --ckpt $1.pt --out ${1}_gen.pt >> $L/held_$2.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.denovo_gate gate --held ${1}_held.npz --model ${1}_gen.pt --v3code $D/v3code \
     --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp 1.0 \
     --out $C/out_full/gate_$2.parquet > $L/full_$2.log 2>&1
  echo "FULL $2 exit $?" >> $S
}
until grep -q "^E2EXL exit" $S; do sleep 60; done
mkdir -p $F/work && for f in spec_it.npy spec_meta.parquet spec_mz.npy spec_off.npy train_structs.parquet pool_meta.parquet pool_fp.npy fp_bits.npy; do ln -sf $C/fpa/repo/work/$f $F/work/$f; done
( $X -w $F rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $D/gen.pt \
    --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $F/e2e_f.pt \
    --steps 400000 --eval_every 8000 --n_val 2000 --max_minutes 600 --keep_every 80000 > $L/e2e_f.log 2>&1
  echo "E2EF exit $?" >> $S ) &
until grep -q "^Q15 DONE" $S; do sleep 60; done   # queue 15 gates s200k / s240k
best=$(for s in 40000 80000 120000 160000 200000 240000; do m=$(grep -o "MRR@25 [0-9.]*" $L/full_E2Exl_s$s.log 2>/dev/null | tail -1 | cut -d" " -f2); [ -n "$m" ] && echo "$m $s"; done | sort -rn | head -1 | cut -d" " -f2)
echo "E3E BEST s$best" >> $S
O=$C/out_e2exl; mkdir -p $O
$X -e PC_DREAMS_PY=$D/dreams_model.py -w $C/code rocm python3 -m casmi_tf.denovo_merge gen \
  --held $XL/e2e_xl_s${best}_held.npz --model $XL/e2e_xl_s${best}_gen.pt --v3code $D/v3code --models $D/models.json --train $D/train.parquet \
  --pool_meta $D/pool_meta.parquet --out $O/merge_inE2Exl_512.npz --n 512 --max 200 > $L/mergegen_E2Exl.log 2>&1
rc=$?; echo "E2EXLM exit $rc" >> $S
if [ $rc -eq 0 ]; then
  echo "s$best" > $O/snapshot.txt
  export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
  /root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-merge-in-e2exl', '$O', version_notes='E3e best-gate snapshot merge inputs n=512 (AMD)')" > $L/upload_e2exlm.log 2>&1
  echo "E2EXLM upload done" >> $S
fi
for s in 80000 160000 240000 320000 400000; do
  until [ -f $F/e2e_f_s$s.pt ] || grep -q "^E2EF exit" $S; do sleep 60; done
  [ -f $F/e2e_f_s$s.pt ] || break
  sleep 30; gate $F/e2e_f_s$s E2Ef_s$s
done
wait
echo "Q16 DONE" >> $S
