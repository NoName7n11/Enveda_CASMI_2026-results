#!/bin/bash
# AMD MI300X droplet (host): long GPU jobs in parallel inside the rocm container, then gates + uploads.
#   A5   FPNet A reproduction (author's code unchanged, author's command: --steps 40000, seed 7 default)
#   B1   generator d 768 / 12 layers, B2 generator d 512 / 8 layers (C2 = d 384 / 6), same data + noise model as C2
# Each B model then runs the C7.1 gate (fe fp, mass formulas, 128 samples, 200 held-B) -> compare with C2 hit@128 0.095.
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; O=$C/out; L=$C/logs
mkdir -p "$O" "$L"
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
/root/kgl/bin/python $C/dl_big.py > $L/dl_big.log 2>&1 || { echo "download failed"; exit 1; }
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code -w $C/code rocm"

( cd /; docker exec -w $C/fpa/repo rocm python3 scripts/06_train_fpnet.py --steps 40000 --out work/fpnet_a.pt > $L/fpnet_a.log 2>&1;
  echo "A5 exit $?" >> $L/status ) &

[ -f $D/gen_data.npz ] || $X python3 -m casmi_tf.gen_data --pool $D/pool --train $D/train.parquet --out $D/gen_data.npz > $L/gen_data.log 2>&1
for cfg in "B1 768 12" "B2 512 8"; do
  set -- $cfg
  ( $X python3 -m casmi_tf.gen_model --data $D/gen_data.npz --noise $D/noise.npz --out $O/gen_$1.pt --d $2 --layers $3 \
        --steps 150000 --bs 256 --lr 2e-4 --max_minutes 600 --seed 1 > $L/gen_$1.log 2>&1;
    $X python3 -m casmi_tf.denovo_gate gate --held $D/held.npz --model $O/gen_$1.pt --v3code $D/v3code \
        --fp_bits $D/pool/fp_bits.npy --pool_meta $D/pool/pool_meta.parquet --modes mass --n 128 --max 200 \
        --out $O/gate_$1.parquet > $L/gate_$1.log 2>&1;
    echo "$1 exit $?" >> $L/status ) &
done
wait
cp $C/fpa/repo/work/fpnet_a.pt $O/ 2>/dev/null; sha256sum $C/fpa/repo/work/fpnet_a.pt >> $L/status 2>/dev/null
cp $L/*.log $O/ 2>/dev/null
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-amd-big-runs', '$O', version_notes='A5 FPNet A repro + B1/B2 generators + gates (AMD MI300X)')" > $L/upload.log 2>&1
echo ALL DONE >> $L/status
