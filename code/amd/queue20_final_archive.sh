#!/bin/bash
# AMD queue 20 (host), 12-04: after the all-data model ends -> model dataset casmi26-e2e-model-all -> archive part 2 (all)
C=/shared-docker/casmi; L=$C/logs; S=$L/status; W=$C/e2e_all0
until grep -q '"best_val"' $L/e2e_all0.log 2>/dev/null; do sleep 60; done
echo "E2EALL0 done $(date +%T)" >> $S
M=$C/out_e2emodel_all; mkdir -p $M
cp $W/e2e_all0.pt $M/ && cp $C/code/casmi_tf/e2e.py $M/casmi_tf_e2e.py && ( cd $M && sha256sum e2e_all0.pt casmi_tf_e2e.py ) > $M/SHA256SUMS
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-e2e-model-all', '$M', version_notes='E2E-C2 recipe trained on all structures (no hold-out), 320k steps (AMD MI300X)')" > $L/upload_e2emodel_all.log 2>&1
echo "E2EMODELALL upload exit $?" >> $S
$C/archive.sh e2e-f e2e_f
$C/archive.sh e2e-g e2e_g
$C/archive.sh e2e-all e2e_all0
mkdir -p $C/scripts && cp $C/*.sh $C/*.py $C/*.log $C/scripts/ 2>/dev/null
echo "ARCHIVE misc starting $(date +%T)" >> $S
$C/archive.sh misc data code v4b scripts $(cd $C && ls -d out out_* logs)
echo "ARCHIVE PART2 DONE $(date +%T)" >> $S
