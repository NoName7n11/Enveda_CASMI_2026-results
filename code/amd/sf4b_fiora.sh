#!/bin/bash
# S-F / SF4b (Track Z3) on the MI300X droplet, container `rocm` (FIORA + PyG 2.8.1 already installed by sf4_fiora.sh):
# continue from our SF4 checkpoint on ~3x more timsTOF data (sf_eval trainset --n_mol 90000 --seed 1, held keys excluded),
# 12 epochs at lr 5e-5, then score SF4 vs SF4b on the held-out eval set. Gate: SF4b np MRR > SF4 np (paired, ../sf_eval).
# Run: docker exec -d rocm bash -lc 'bash /shared-docker/sf/sf4b_fiora.sh > /shared-docker/sf/sf4b.log 2>&1'
set -euo pipefail
W=/shared-docker/sf
cd "$W"
[ -s "$W/fiora_ft_big_ok.csv" ] || python3 "$W/sf4_prep_b.py"
date; echo "== fine-tune SF4b, 12 epochs from fiora_ft.pt"
fiora-train -i "$W/fiora_ft_big_ok.csv" -o "$W/fiora_ftb.pt" --resume "$W/fiora_ft.pt" --device cuda:0 \
  --epochs 12 --learning-rate 5e-5 --batch-size 32 --precursor-modes '[M+H]+,[M-H]-,[M]+,[M]-' --instruments HCD \
  --history-out "$W/fiora_ftb_history.json"
date; echo "== eval SF4b"
fiora-predict -i "$W/fiora_in_qtof_ok.csv" -o "$W/pred_finetuned_b.mgf" --model "$W/fiora_ftb.pt" --dev cuda:0
python3 "$W/sf_eval.py" score --eval "$W/sf_eval.parquet" --pred "$W/pred_finetuned_b.mgf"
sha256sum "$W"/fiora_ftb*.pt "$W"/fiora_ftb_*.json > "$W/SHA256SUMS_b"
date; echo SF4B_DONE
