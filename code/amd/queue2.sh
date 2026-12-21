#!/bin/bash
# AMD queue 2 (host): as soon as A5 (FPNet A reproduction) exits, train two more FPNet A seeds with the author's code and
# recipe unchanged except --seed (seed spread for the reproduction + extra PubChem-bank members), then upload.
set -uo pipefail
C=/shared-docker/casmi; L=$C/logs; S=$L/status; R=$C/fpa/repo
until grep -q "^A5 exit" $S 2>/dev/null; do sleep 60; done
for s in 8 9; do
  ( docker exec -w $R rocm python3 scripts/06_train_fpnet.py --steps 40000 --seed $s --out work/fpnet_s$s.pt > $L/fpnet_s$s.log 2>&1;
    echo "FP$s exit $?" >> $S ) &
done
wait
mkdir -p $C/out_fp && cp $R/work/fpnet_a.pt $R/work/fpnet_s8.pt $R/work/fpnet_s9.pt $L/fpnet_*.log $C/out_fp/ 2>/dev/null
( cd $C/out_fp && sha256sum *.pt ) >> $S
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-amd-fpnet-seeds', '$C/out_fp', version_notes='A5 FPNet A repro seed 7 + seeds 8, 9 (author code, AMD MI300X)')" > $L/upload_fp.log 2>&1
echo "Q2 DONE" >> $S
