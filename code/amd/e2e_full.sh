#!/bin/bash
# Track E3: full E2E run on the MI300X (keeps e2e.pt = last, e2e_best.pt = best held val CE)
C=/shared-docker/casmi; D=$C/data
docker exec -e PYTHONPATH=$C/code -w $C/e2e rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $D/gen.pt \
  --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $C/e2e/e2e.pt \
  --steps 100000 --eval_every 2000 --n_val 2000 --max_minutes 900 > $C/logs/e2e_full.log 2>&1
echo "E2E exit $?" >> $C/logs/status
