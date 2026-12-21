#!/bin/bash
# AMD queue 4 (host): full held-B generator gates (all ~1,544 structures instead of 100-200: hit-rate sd ~0.008 instead
# of ~0.02-0.03), so generator decisions stop riding on sampling noise. C2 at t1.0 / t0.7 after queue 3; B1 / B2 at t1.0
# as soon as their training ends (gen_B*.pt written by run_big.sh).
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; O=$C/out_full; L=$C/logs; S=$L/status
mkdir -p $O
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code -w $C/code rocm"
gate() {  # model tag temp
  $X python3 -m casmi_tf.denovo_gate gate --held $D/held.npz --model $1 --v3code $D/v3code --fp_bits $D/pool/fp_bits.npy \
     --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 0 --temp $3 --out $O/gate_$2.parquet > $L/full_$2.log 2>&1
  echo "FULL $2 exit $?" >> $S
}
until grep -q "^Q3 DONE" $S 2>/dev/null; do sleep 60; done
gate $D/gen.pt C2_t1.0 1.0 & gate $D/gen.pt C2_t0.7 0.7 & wait
for b in B2 B1; do
  until grep -q "^$b exit" $S 2>/dev/null; do sleep 60; done
  gate $C/out/gen_$b.pt ${b}_t1.0 1.0
done
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
cp $L/full_*.log $O/
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-full-gates', '$O', version_notes='full held-B generator gates (AMD MI300X)')" > $L/upload_full.log 2>&1
echo "Q4 DONE" >> $S
