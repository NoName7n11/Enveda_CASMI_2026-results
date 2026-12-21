#!/bin/bash
# AMD queue 11 (host), 12-03 16:05 UTC (max 2 GPU jobs; bigger FPNet finishing beside it):
#  1) stop E2E-B2 (val best 0.1798 at 8k, rising since) -> held views / export / full held-B gate of e2e_b2_best.pt
#  2) after the bigger FPNet ends (FPBIG3 exit): E3c = E2E-C2 with --lr_enc 3e-6 (encoder-drift test), own dir e2e_lo
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; E=$C/e2e_b2
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
$C/kill_e2eb2.sh; sleep 20
$X -w $C/code rocm python3 -m casmi_tf.e2e held --code $C/v4b --ckpt $E/e2e_b2_best.pt --core $C/code/probe_core2.py --held $D/held.npz \
   --hold_np_iso $D/train.parquet --out $E/held_e2eb2.npz > $L/e2eb2_held.log 2>&1 && \
$X -w $C/code rocm python3 -m casmi_tf.e2e export --ckpt $E/e2e_b2_best.pt --out $E/gen_e2eb2.pt >> $L/e2eb2_held.log 2>&1 && \
$X -w $C/code rocm python3 -m casmi_tf.denovo_gate gate --held $E/held_e2eb2.npz --model $E/gen_e2eb2.pt --v3code $D/v3code \
   --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp 1.0 \
   --out $C/out_full/gate_E2EB2_t1.0.parquet > $L/full_E2EB2_t1.0.log 2>&1
echo "FULL E2EB2_t1.0 exit $?" >> $S
until grep -q "^FPBIG3 exit" $S 2>/dev/null; do sleep 60; done
W=$C/e2e_lo; mkdir -p $W/work && for f in spec_it.npy spec_meta.parquet spec_mz.npy spec_off.npy train_structs.parquet pool_meta.parquet pool_fp.npy fp_bits.npy; do ln -sf $C/fpa/repo/work/$f $W/work/$f; done
$X -w $W rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $D/gen.pt \
  --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $W/e2e_lo.pt \
  --steps 60000 --eval_every 2000 --n_val 2000 --max_minutes 600 --lr_enc 3e-6 > $L/e2e_lo.log 2>&1
echo "E2ELO exit $?" >> $S
