#!/bin/bash
# AMD queue 8 (host), 12-03 13:50 UTC: restart after the 12:56 GPU hang (all 3 jobs froze; GPU "100%" at 267 W; killed).
#  A) bigger FPNet resumes from fpnet_big_last.pt (step ~30.8k) -> copy + sha + upload (as queue5)
#  B) E2E-B2 from scratch (no checkpoint existed yet)
#  C) E2E-C2 (val flat since 12k) -> held views from e2e_best.pt -> export decoder -> full held-B gate (n128 t1.0)
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; R=$C/fpa/repo
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
echo "Q8 START $(date +%T)" >> $S

( docker exec -w $R rocm python3 scripts/06_train_fpnet.py --steps 80000 --d 768 --layers 12 --seed 11 --out work/fpnet_big.pt \
    --resume work/fpnet_big_last.pt >> $L/fpnet_big.log 2>&1
  echo "FPBIG2 exit $?" >> $S
  mkdir -p $C/out_fpbig && cp $R/work/fpnet_big.pt $L/fpnet_big.log $C/out_fpbig/ && ( cd $C/out_fpbig && sha256sum fpnet_big.pt ) >> $S
  export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
  /root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-amd-fpnet-big', '$C/out_fpbig', version_notes='FPNet d768/12L 80k final (author code, AMD MI300X)')" > $L/upload_fpbig.log 2>&1
  echo "Q8A DONE" >> $S ) &

( $X -w $C/e2e_b2 rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $C/out/gen_B2.pt \
    --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $C/e2e_b2/e2e_b2.pt \
    --steps 100000 --eval_every 2000 --n_val 2000 --max_minutes 900 > $L/e2e_b2.log 2>&1
  echo "E2EB2 exit $?" >> $S ) &

( E=$C/e2e
  $X -w $C/code rocm python3 -m casmi_tf.e2e held --code $C/v4b --ckpt $E/e2e_best.pt --core $C/code/probe_core2.py --held $D/held.npz \
     --hold_np_iso $D/train.parquet --out $E/held_e2e.npz > $L/e2e_held.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.e2e export --ckpt $E/e2e_best.pt --out $E/gen_e2e.pt >> $L/e2e_held.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.denovo_gate gate --held $E/held_e2e.npz --model $E/gen_e2e.pt --v3code $D/v3code \
     --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp 1.0 \
     --out $C/out_full/gate_E2E_t1.0.parquet > $L/full_E2E_t1.0.log 2>&1
  echo "FULL E2E_t1.0 exit $?" >> $S ) &

wait
echo "Q8 DONE" >> $S
