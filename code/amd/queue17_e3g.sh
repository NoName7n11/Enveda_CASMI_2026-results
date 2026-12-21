#!/bin/bash
# AMD queue 17 (host), 12-04 04:25 UTC: E3g = E2E-C2 recipe seed 1, 240k cosine, beside E3f (GPU underused with one job).
# Gates its s200k / s240k snapshots when they land (queue 16 keeps gating E3f's).
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; G=$C/e2e_g
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
mkdir -p $G/work && for f in spec_it.npy spec_meta.parquet spec_mz.npy spec_off.npy train_structs.parquet pool_meta.parquet pool_fp.npy fp_bits.npy; do ln -sf $C/fpa/repo/work/$f $G/work/$f; done
( $X -w $G rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $D/gen.pt \
    --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $G/e2e_g.pt \
    --steps 240000 --eval_every 8000 --n_val 2000 --max_minutes 900 --keep_every 40000 --seed 1 > $L/e2e_g.log 2>&1
  echo "E2EG exit $?" >> $S ) &
for s in 200000 240000; do
  until [ -f $G/e2e_g_s$s.pt ] || grep -q "^E2EG exit" $S; do sleep 60; done
  [ -f $G/e2e_g_s$s.pt ] || break
  sleep 30; k=$G/e2e_g_s$s; t=E2Eg_s$s
  $X -w $C/code rocm python3 -m casmi_tf.e2e held --code $C/v4b --ckpt $k.pt --core $C/code/probe_core2.py --held $D/held.npz \
     --hold_np_iso $D/train.parquet --out ${k}_held.npz > $L/held_$t.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.e2e export --ckpt $k.pt --out ${k}_gen.pt >> $L/held_$t.log 2>&1 && \
  $X -w $C/code rocm python3 -m casmi_tf.denovo_gate gate --held ${k}_held.npz --model ${k}_gen.pt --v3code $D/v3code \
     --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp 1.0 \
     --out $C/out_full/gate_$t.parquet > $L/full_$t.log 2>&1
  echo "FULL $t exit $?" >> $S
done
wait
echo "Q17 DONE" >> $S
