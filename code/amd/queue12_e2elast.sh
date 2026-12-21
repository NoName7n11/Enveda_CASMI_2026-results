#!/bin/bash
# Checkpoint-selection check: E2E-C2 last (e2e.pt, step ~36k, val 0.1814) vs best (26k, val 0.1791, gate 0.224).
# E2E-B2 best (val 0.1798) gated far below E2E-C2 -> is held val CE a usable selector at all?
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; E=$C/e2e
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
$X -w $C/code rocm python3 -m casmi_tf.e2e held --code $C/v4b --ckpt $E/e2e.pt --core $C/code/probe_core2.py --held $D/held.npz \
   --hold_np_iso $D/train.parquet --out $E/held_e2elast.npz > $L/e2elast_held.log 2>&1 && \
$X -w $C/code rocm python3 -m casmi_tf.e2e export --ckpt $E/e2e.pt --out $E/gen_e2elast.pt >> $L/e2elast_held.log 2>&1 && \
$X -w $C/code rocm python3 -m casmi_tf.denovo_gate gate --held $E/held_e2elast.npz --model $E/gen_e2elast.pt --v3code $D/v3code \
   --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp 1.0 \
   --out $C/out_full/gate_E2Elast_t1.0.parquet > $L/full_E2Elast_t1.0.log 2>&1
echo "FULL E2Elast_t1.0 exit $?" >> $S
