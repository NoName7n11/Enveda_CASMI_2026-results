#!/bin/bash
# AMD queue 19 (host), 12-04 (user: use the credit to ~90-95 % on useful work): after E3g's s240k gate
#  W0.3 E3g s200k merge inputs -> union with E3e s200k inputs -> casmi26-c7-merge-in-e2eu   (beside W0.1 seed 0)
#  W0.1 final E2E models on all structures (--no_hold), E3f recipe at 320k steps, seeds 0 and 1
set -uo pipefail
C=/shared-docker/casmi; D=$C/data; L=$C/logs; S=$L/status; G=$C/e2e_g
X="docker exec -e PYTHONHASHSEED=0 -e PYTHONPATH=$C/code"
until grep -q "^Q17 DONE" $S; do sleep 60; done
final() {  # seed
  W=$C/e2e_all$1; mkdir -p $W/work && for f in spec_it.npy spec_meta.parquet spec_mz.npy spec_off.npy train_structs.parquet pool_meta.parquet pool_fp.npy fp_bits.npy; do ln -sf $C/fpa/repo/work/$f $W/work/$f; done
  $X -w $W rocm python3 -m casmi_tf.e2e train --code $C/v4b --c9 $D/fe_D.pt --gen $D/gen.pt --no_hold --seed $1 \
    --gendata $D/gen_data.npz --noise $D/noise.npz --hold_np_iso $D/train.parquet --out $W/e2e_all$1.pt \
    --steps 320000 --eval_every 16000 --n_val 1000 --max_minutes 720 --keep_every 160000 > $L/e2e_all$1.log 2>&1
  echo "E2EALL$1 exit $?" >> $S
}
( final 0 ) &
O=$C/out_e2egm; mkdir -p $O
$X -e PC_DREAMS_PY=$D/dreams_model.py -w $C/code rocm python3 -m casmi_tf.denovo_merge gen \
  --held $G/e2e_g_s200000_held.npz --model $G/e2e_g_s200000_gen.pt --v3code $D/v3code --models $D/models.json --train $D/train.parquet \
  --pool_meta $D/pool_meta.parquet --out $O/merge_inE2Eg_512.npz --n 512 --max 200 > $L/mergegen_E2Eg.log 2>&1
echo "E2EGM exit $?" >> $S
( final 1 ) &
U=$C/out_e2eu; mkdir -p $U
$X -w $C/code rocm python3 $C/union_inputs.py $C/out_e2exl/merge_inE2Exl_512.npz $O/merge_inE2Eg_512.npz $U/merge_inE2Eu_512.npz > $L/union_e2eu.log 2>&1
rc=$?; echo "E2EU exit $rc" >> $S
if [ $rc -eq 0 ]; then
  export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
  /root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-c7-merge-in-e2eu', '$U', version_notes='E3e s200k U E3g s200k merge inputs n=512+512 (AMD)')" > $L/upload_e2eu.log 2>&1
  echo "E2EU upload exit $?" >> $S
fi
wait
echo "Q19 DONE" >> $S
