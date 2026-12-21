#!/bin/bash
# S-F / SF4 on the MI300X droplet, inside container `rocm`: install FIORA v1.1.0, pre-check SMILES with FIORA's own
# build_metabolites, fine-tune from the released fiora_OS_v1.0.0 (--resume), then score released vs fine-tuned on the
# held-out eval set (sf_eval.py score). Inputs in /shared-docker/sf: sf_eval.py sf_eval.parquet fiora_in.csv fiora_ft.csv.
# Run: docker exec -d rocm bash -lc 'bash /shared-docker/sf/sf4_fiora.sh > /shared-docker/sf/sf4.log 2>&1'
set -euo pipefail
W=/shared-docker/sf
cd "$W"
EPOCHS="${SF_EPOCHS:-40}"
# torch_geometric 2.6 (FIORA pin) breaks on Python 3.14 (typing.Union has no _name); 2.8.1 works
# released model: instrument set [HCD] only (+ OTHERS bit) -> --instruments HCD; timsTOF (Q-TOF label) lands in OTHERS
# the image has no venv module; the container is disposable, so install into it (torch stays the ROCm build: --no-deps)
python() { python3 "$@"; }
pip3 install -q --break-system-packages 'https://github.com/BAMeScience/fiora/archive/refs/tags/v1.1.0.tar.gz' --no-deps
pip3 install -q --break-system-packages 'lightning-fabric>=2.6,<2.7' 'torch_geometric>=2.8' torchmetrics dill rdkit regex treelib spectrum_utils seaborn scikit-learn pyarrow
python - <<'EOF'
import torch; print('torch', torch.__version__, 'gpu', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
EOF
[ -s "$W/fiora_ft_ok.csv" ] && [ -s "$W/fiora_in_qtof_ok.csv" ] || python "$W/sf4_prep.py"  # prep output kept between runs (group_id already int)
date; echo "== fine-tune, $EPOCHS epochs"
MD=$(python -c "import os,fiora.cli.predict as p; print(os.path.abspath(os.path.join(os.path.dirname(p.__file__),'..','resources','models')))")
fiora-train -i "$W/fiora_ft_ok.csv" -o "$W/fiora_ft.pt" --resume "$MD/fiora_OS_v1.0.0.pt" --device cuda:0 \
  --epochs "$EPOCHS" --learning-rate 1e-4 --batch-size 32 --precursor-modes '[M+H]+,[M-H]-,[M]+,[M]-' --instruments HCD \
  --history-out "$W/fiora_ft_history.json"
date; echo "== eval"
for tag in released finetuned; do
  model=default; [ "$tag" = finetuned ] && model="$W/fiora_ft.pt"
  fiora-predict -i "$W/fiora_in_qtof_ok.csv" -o "$W/pred_$tag.mgf" --model "$model" --dev cuda:0
  echo "== $tag"; python "$W/sf_eval.py" score --eval "$W/sf_eval.parquet" --pred "$W/pred_$tag.mgf"
done
sha256sum "$W"/fiora_ft*.pt "$W"/fiora_ft_*.json > "$W/SHA256SUMS" || true
date; echo SF4_DONE
