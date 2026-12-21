#!/bin/bash
# E3c now (GPU half idle: only the E2E-B2 gate runs); queue 11's own E3c step is removed by stopping queue11.sh first.
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; W=$C/e2e_lo
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
mkdir -p $W/work && for f in spec_it.npy spec_meta.parquet spec_mz.npy spec_off.npy train_structs.parquet pool_meta.parquet pool_fp.npy fp_bits.npy; do ln -sf $C/fpa/repo/work/$f $W/work/$f; done
$X -w $W rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $D/gen.pt \
  --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $W/e2e_lo.pt \
  --steps 60000 --eval_every 2000 --n_val 2000 --max_minutes 600 --lr_enc 3e-6 > $L/e2e_lo.log 2>&1
echo "E2ELO exit $?" >> $S
