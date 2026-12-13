#!/usr/bin/env bash
# Usage (from the repo root): bash run_cnn_emnist.sh [N_MODELS]
# Trains N CNNs (default 10) on EMNIST digits as in Oberdiek et al., then runs
# MSP / ODIN / Energy / GradNorm OOD detection against EMNIST letters, CIFAR10 and noise.
set -uo pipefail
cd "$(dirname "$0")"
N="${1:-10}"
source venv/bin/activate
mkdir -p checkpoints/test_log checkpoints/emnist_cnn

echo "$(date '+%F %T') training $N CNNs"
python -u train_cnn_emnist.py --n_models "$N" > checkpoints/test_log/train_cnn_emnist.out 2>&1 \
  || { echo "training failed, see checkpoints/test_log/train_cnn_emnist.out"; exit 1; }

echo "$(date '+%F %T') OOD tests"
python -u test_cnn_ood.py --verify > checkpoints/test_log/test_cnn_ood.out 2>&1
rc=$?
echo "$(date '+%F %T') done (exit $rc); results: checkpoints/test_log/test_cnn_ood.out and emnist_cnn_ood.json"
