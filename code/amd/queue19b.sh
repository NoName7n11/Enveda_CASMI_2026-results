#!/bin/bash
# queue 19 revised (12-04 11:05 UTC): user wants all work done by end of day -> final all-data model seed 0 only
# (seed 1 dropped). queue19.sh wrapper stopped; its seed-0 trainer and E3g merge-gen keep running. This finishes W0.3.
set -uo pipefail
C=/shared-docker/casmi; L=$C/logs; S=$L/status; O=$C/out_e2egm; U=$C/out_e2eu
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
until grep -q "^merge inputs 200" $L/mergegen_E2Eg.log 2>/dev/null; do sleep 30; done
echo "E2EGM exit 0" >> $S
mkdir -p $U
$X -w $C/code rocm python3 $C/union_inputs.py $C/out_e2exl/merge_inE2Exl_512.npz $O/merge_inE2Eg_512.npz $U/merge_inE2Eu_512.npz > $L/union_e2eu.log 2>&1
rc=$?; echo "E2EU exit $rc" >> $S
if [ $rc -eq 0 ]; then
  export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
  /root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-merge-in-e2eu', '$U', version_notes='E3e s200k U E3g s200k merge inputs n=512+512 (AMD)')" > $L/upload_e2eu.log 2>&1
  echo "E2EU upload exit $?" >> $S
fi
