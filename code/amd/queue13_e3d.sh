#!/bin/bash
# AMD queue 13 (host), 12-03 17:30 UTC: E2E-C2's last checkpoint (36k) gated above its best-val one (0.251 vs 0.224)
#  -> E3d: same recipe, 120k steps, snapshots every 20k, each snapshot fully gated as it lands (max 2 GPU jobs).
#  Also: full gate of E3c's last checkpoint (enc lr 3e-6, 60k) when it ends.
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
until grep -q "^E2ELO exit" $S 2>/dev/null; do sleep 60; done
mkdir -p $W/work && for f in spec_it.npy spec_meta.parquet spec_mz.npy spec_off.npy train_structs.parquet pool_meta.parquet pool_fp.npy fp_bits.npy; do ln -sf $C/fpa/repo/work/$f $W/work/$f; done
( $X -w $W rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $D/gen.pt \
    --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $W/e2e_long.pt \
    --steps 120000 --eval_every 2000 --n_val 2000 --max_minutes 900 --keep_every 20000 > $L/e2e_long.log 2>&1
  echo "E2ELONG exit $?" >> $S ) &
gate $C/e2e_lo/e2e_lo.pt E2Elo_last
for s in 20000 40000 60000 80000 100000 120000; do
  until [ -f $W/e2e_long_s$s.pt ] || grep -q "^E2ELONG exit" $S; do sleep 60; done
  [ -f $W/e2e_long_s$s.pt ] && sleep 30 && gate $W/e2e_long_s$s.pt E2Elong_s$s
done
wait
echo "Q13 DONE" >> $S
