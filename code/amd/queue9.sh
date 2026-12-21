#!/bin/bash
# AMD queue 9 (host), 12-03 14:10 UTC: after two GPU hangs (12:56, 13:49; both right after a 3rd/4th GPU process joined,
# no amdgpu kernel messages, GFX "100 %" at ~270 W). Max 2 GPU jobs at once; uploads only on exit 0; watchdog marks hangs.
#  1) bigger FPNet resume from fpnet_big_last.pt  ||  E2E-C2 best -> held views -> export -> full held-B gate
#  2) after the gate: E2E-B2 from scratch (FPNet still running -> 2 jobs)
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; R=$C/fpa/repo; E=$C/e2e
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
echo "Q9 START $(date +%T)" >> $S

# watchdog: GPU jobs alive but no log written for 10 min and power < 350 W -> HANG line (run check acts on it)
( sleep 90; while pgrep -f "06_train_fpnet|casmi_tf.e2e|casmi_tf.denovo_gate" > /dev/null; do
    age=$(( $(date +%s) - $(stat -c %Y $(ls -t $L/fpnet_big.log $L/e2e_b2.log $L/e2e_held.log $L/full_E2E_t1.0.log 2>/dev/null | head -1)) ))
    w=$(amd-smi metric -p 2>/dev/null | awk '/SOCKET_POWER/{print int($2)}')
    [ "$age" -gt 600 ] && [ "${w:-999}" -lt 350 ] && echo "HANG $(date +%T) log age ${age}s power ${w}W" >> $S
    sleep 120; done ) &

( docker exec -w $R rocm python3 scripts/06_train_fpnet.py --steps 80000 --d 768 --layers 12 --seed 11 --out work/fpnet_big.pt \
    --resume work/fpnet_big_last.pt >> $L/fpnet_big.log 2>&1
  rc=$?; echo "FPBIG3 exit $rc" >> $S
  if [ $rc -eq 0 ]; then
    mkdir -p $C/out_fpbig && cp $R/work/fpnet_big.pt $L/fpnet_big.log $C/out_fpbig/ && ( cd $C/out_fpbig && sha256sum fpnet_big.pt ) >> $S
    export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
    /root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-amd-fpnet-big', '$C/out_fpbig', version_notes='FPNet d768/12L 80k final (author code, AMD MI300X)')" > $L/upload_fpbig.log 2>&1
    echo "Q9A DONE" >> $S
  fi ) &

( $X -w $C/code rocm python3 -m casmi_tf.e2e held --code $C/v4b --ckpt $E/e2e_best.pt --core $C/code/probe_core2.py --held $D/held.npz \
     --hold_np_iso $D/train.parquet --out $E/held_e2e.npz > $L/e2e_held.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.e2e export --ckpt $E/e2e_best.pt --out $E/gen_e2e.pt >> $L/e2e_held.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.denovo_gate gate --held $E/held_e2e.npz --model $E/gen_e2e.pt --v3code $D/v3code \
     --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp 1.0 \
     --out $C/out_full/gate_E2E_t1.0.parquet > $L/full_E2E_t1.0.log 2>&1
  echo "FULL E2E_t1.0 exit $?" >> $S
  $X -w $C/e2e_b2 rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $C/out/gen_B2.pt \
    --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $C/e2e_b2/e2e_b2.pt \
    --steps 100000 --eval_every 2000 --n_val 2000 --max_minutes 900 > $L/e2e_b2.log 2>&1
  echo "E2EB2 exit $?" >> $S ) &

wait
echo "Q9 DONE" >> $S
