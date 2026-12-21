#!/bin/bash
C=/shared-docker/casmi; D=$C/data
docker exec -e PYTHONPATH=$C/code -w $C/e2e rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $D/gen.pt \
  --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $C/e2e/e2e_smoke.pt \
  --steps 400 --eval_every 200 --n_val 512 --max_minutes 25 > $C/logs/e2e_smoke.log 2>&1
echo "SMOKE exit $?" >> $C/logs/status
