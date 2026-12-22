#!/usr/bin/env bash
# Stage 2: the text-to-image readout of a frozen stage-1 model. AdamW (0.9, 0.999), lr 1e-4, no weight decay,
# cosine with 500 warmup steps, batch 256, EMA 0.9999, 100k steps (8 GPUs).
#
#   SIZE=0.37b bash scripts/readout.sh
set -euo pipefail
SIZE=${SIZE:-0.37b}
torchrun --nproc_per_node ${NPROC_PER_NODE:-8} train_readout.py \
    --backbone outputs/let-$SIZE/final \
    --data_spec configs/data_readout.json \
    --output_dir outputs/let-$SIZE-t2i "$@"
