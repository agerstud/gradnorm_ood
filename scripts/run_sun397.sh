#!/usr/bin/env bash
# Usage: ./run_sun397.sh [GradNorm|MSP|ODIN|Energy|Mahalanobis]
# Run from the repo root. Starts the full SUN397 OOD test in the background on GPU 1.
set -euo pipefail
cd "$(dirname "$0")"

METHOD="${1:-GradNorm}"
NAME="test_${METHOD}_SUN397full"
LOG="checkpoints/test_log/${NAME}.out"

[ -d /home/datasets/SUN397/SUN397 ] || { echo "SUN397 not found at /home/datasets/SUN397/SUN397"; exit 1; }
[ -d dataset/id_data/ILSVRC-2012/val ] || { echo "ImageNet val link missing: dataset/id_data/ILSVRC-2012/val"; exit 1; }
[ -f checkpoints/pretrained_models/BiT-S-R101x1-flat-finetune.pth.tar ] || { echo "Checkpoint missing"; exit 1; }
[ -f utils/recursive_dataset.py ] || { echo "utils/recursive_dataset.py missing; copy it into the repo first"; exit 1; }

mkdir -p checkpoints/test_log
source venv/bin/activate
export CUDA_VISIBLE_DEVICES=1

nohup python -u test_ood.py \
  --name "$NAME" \
  --in_datadir dataset/id_data/ILSVRC-2012/val \
  --model_path checkpoints/pretrained_models/BiT-S-R101x1-flat-finetune.pth.tar \
  --batch 256 \
  --logdir checkpoints/test_log \
  --score "$METHOD" \
  > "$LOG" 2>&1 &

echo "started $NAME (PID $!), log: $LOG"
echo "follow with: tail -f $LOG"
