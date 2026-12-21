#!/bin/bash
# Queue 8 branch C rerun (droplet e2e.py was stale: no --core): E2E-C2 best -> held views -> export -> full held-B gate.
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; E=$C/e2e
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
$X -w $C/code rocm python3 -m casmi_tf.e2e held --code $C/v4b --ckpt $E/e2e_best.pt --core $C/code/probe_core2.py --held $D/held.npz \
   --hold_np_iso $D/train.parquet --out $E/held_e2e.npz > $L/e2e_held.log 2>&1 && \
$X -w $C/code rocm python3 -m casmi_tf.e2e export --ckpt $E/e2e_best.pt --out $E/gen_e2e.pt >> $L/e2e_held.log 2>&1 && \
$X -w $C/code rocm python3 -m casmi_tf.denovo_gate gate --held $E/held_e2e.npz --model $E/gen_e2e.pt --v3code $D/v3code \
   --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp 1.0 \
   --out $C/out_full/gate_E2E_t1.0.parquet > $L/full_E2E_t1.0.log 2>&1
echo "FULL E2E_t1.0 exit $?" >> $S
