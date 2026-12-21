#!/bin/bash
# B2 merge-gate inputs (n=512) for G30 = G29 + B2 decoder
C=/shared-docker/casmi; D=$C/data; O=$C/out_b2m; L=$C/logs; mkdir -p $O
docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code -e PC_DREAMS_PY=$D/dreams_model.py -w $C/code rocm python3 -m casmi_tf.denovo_merge gen \
  --held $D/held.npz --model $C/out/gen_B2.pt --v3code $D/v3code --models $D/models.json --train $D/train.parquet \
  --pool_meta $D/pool_meta.parquet --out $O/merge_inB2_512.npz --n 512 --max 200 > $L/mergegen_B2.log 2>&1
echo "B2M exit $?" >> $L/status
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-merge-in-b2', '$O', version_notes='B2 generator merge inputs n=512 (AMD)')" > $L/upload_b2m.log 2>&1
echo "B2M upload done" >> $L/status
