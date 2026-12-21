#!/bin/bash
# Track E3b: E2E with the B2 decoder (C7.11 winner) after the B2 merge inputs are generated
C=/shared-docker/casmi; D=$C/data; L=$C/logs
until grep -q "^B2M exit" $L/status 2>/dev/null; do sleep 60; done
mkdir -p $C/e2e_b2/work && for f in spec_it.npy spec_meta.parquet spec_mz.npy spec_off.npy train_structs.parquet pool_meta.parquet pool_fp.npy fp_bits.npy; do ln -sf $C/fpa/repo/work/$f $C/e2e_b2/work/$f; done
docker exec -e PYTHONPATH=$C/code -w $C/e2e_b2 rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $C/out/gen_B2.pt \
  --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $C/e2e_b2/e2e_b2.pt \
  --steps 100000 --eval_every 2000 --n_val 2000 --max_minutes 900 > $L/e2e_b2.log 2>&1
echo "E2EB2 exit $?" >> $L/status
