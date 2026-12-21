#!/bin/bash
# AMD queue 18 (host), 12-04: after E3f's s400k gate -> best E3f snapshot by MRR@25 -> merge inputs n=512
# (casmi26-c7-merge-in-e2ef) + model dataset casmi26-e2e-model-f (separate from casmi26-e2e-model, which G31 uses now).
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; F=$C/e2e_f
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
until grep -q "^FULL E2Ef_s400000 exit" $S || grep -q "^Q16 DONE" $S; do sleep 60; done
best=$(for s in 80000 160000 240000 320000 400000; do m=$(grep -o "MRR@25 [0-9.]*" $L/full_E2Ef_s$s.log 2>/dev/null | tail -1 | cut -d" " -f2); [ -n "$m" ] && echo "$m $s"; done | sort -rn | head -1 | cut -d" " -f2)
echo "E3F BEST s$best" >> $S
O=$C/out_e2efm; mkdir -p $O
$X -e PC_DREAMS_PY=$D/dreams_model.py -w $C/code rocm python3 -m casmi_tf.denovo_merge gen \
  --held $F/e2e_f_s${best}_held.npz --model $F/e2e_f_s${best}_gen.pt --v3code $D/v3code --models $D/models.json --train $D/train.parquet \
  --pool_meta $D/pool_meta.parquet --out $O/merge_inE2Ef_512.npz --n 512 --max 200 > $L/mergegen_E2Ef.log 2>&1
rc=$?; echo "E2EFM exit $rc" >> $S
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
if [ $rc -eq 0 ]; then
  echo "s$best" > $O/snapshot.txt
  /root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-merge-in-e2ef', '$O', version_notes='E3f best-gate snapshot merge inputs n=512 (AMD)')" > $L/upload_e2efm.log 2>&1
  echo "E2EFM upload exit $?" >> $S
fi
M=$C/out_e2emodel_f; mkdir -p $M
cp $F/e2e_f_s$best.pt $M/ && cp $C/code/casmi_tf/e2e.py $M/casmi_tf_e2e.py && ( cd $M && sha256sum e2e_f_s$best.pt casmi_tf_e2e.py ) > $M/SHA256SUMS
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-e2e-model-f', '$M', version_notes='E3f s$best E2E model + e2e.py (AMD MI300X)')" > $L/upload_e2emodel_f.log 2>&1
echo "E2EMODELF upload exit $?" >> $S
