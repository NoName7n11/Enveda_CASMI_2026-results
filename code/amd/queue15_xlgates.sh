#!/bin/bash
# AMD queue 15 (host), 12-03 21:20 UTC: full held-B gate of each E3e (240k) snapshot as it lands, one at a time
# beside the E3e trainer (2 GPU processes). GPU was at 646 W with E3e alone.
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; E=$C/e2e_xl
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
for s in 40000 80000 120000 160000 200000 240000; do
  until [ -f $E/e2e_xl_s$s.pt ] || grep -q "^E2EXL exit" $S; do sleep 60; done
  [ -f $E/e2e_xl_s$s.pt ] || break
  sleep 30; k=$E/e2e_xl_s$s; t=E2Exl_s$s
  $X -w $C/code rocm python3 -m casmi_tf.e2e held --code $C/v4b --ckpt $k.pt --core $C/code/probe_core2.py --held $D/held.npz \
     --hold_np_iso $D/train.parquet --out ${k}_held.npz > $L/held_$t.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.e2e export --ckpt $k.pt --out ${k}_gen.pt >> $L/held_$t.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.denovo_gate gate --held ${k}_held.npz --model ${k}_gen.pt --v3code $D/v3code \
     --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp 1.0 \
     --out $C/out_full/gate_$t.parquet > $L/full_$t.log 2>&1
  echo "FULL $t exit $?" >> $S
done
echo "Q15 DONE" >> $S
