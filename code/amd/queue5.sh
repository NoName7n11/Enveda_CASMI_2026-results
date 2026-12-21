#!/bin/bash
# AMD queue 5 (host): after queue 2 (FPNet A seeds) finishes, train a bigger FPNet with the author's script (arguments only:
# d 768, 12 layers, 80k steps; everything else default) -> candidate PubChem-bank member, judged on the replica gate.
set -uo pipefail
C=/shared-docker/casmi; L=$C/logs; S=$L/status; R=$C/fpa/repo
until grep -q "^Q2 DONE" $S 2>/dev/null; do sleep 60; done
docker exec -w $R rocm python3 scripts/06_train_fpnet.py --steps 80000 --d 768 --layers 12 --seed 11 --out work/fpnet_big.pt > $L/fpnet_big.log 2>&1
echo "FPBIG exit $?" >> $S
mkdir -p $C/out_fpbig && cp $R/work/fpnet_big.pt $L/fpnet_big.log $C/out_fpbig/ && ( cd $C/out_fpbig && sha256sum fpnet_big.pt ) >> $S
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-amd-fpnet-big', '$C/out_fpbig', version_notes='FPNet d768/12L 80k (author code, AMD MI300X)')" > $L/upload_fpbig.log 2>&1
echo "Q5 DONE" >> $S
