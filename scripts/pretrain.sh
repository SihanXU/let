#!/usr/bin/env bash
# Stage 1 at the recipe of the paper: per step 256 text windows of 4096 tokens (1M tokens) and 3,584
# image-caption pairs; AdamW (0.9, 0.95), lr 3e-4, 4,000 warmup steps, cosine to 1.5e-5, weight decay 0.1,
# 250k steps. Any number of GPUs that divides the 3,584 pairs works; gradient accumulation makes up the rest.
# The per-GPU batches below fit H200s (141 GB).
#
#   SIZE=0.37b NNODES=2 NODE_RANK=0 MASTER_ADDR=<node 0> bash scripts/pretrain.sh
set -euo pipefail
SIZE=${SIZE:-0.37b}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}

case $SIZE in
    0.16b|0.37b) PER_GPU="--text_batch 4 --pair_batch 56" ;;
    0.76b|1.4b) PER_GPU="--text_batch 2 --pair_batch 28" ;;
    7b) PER_GPU="--text_batch 4 --pair_batch 56 --gradient_checkpointing" ;;
    *) echo "unknown SIZE $SIZE"; exit 1 ;;
esac

torchrun --nnodes $NNODES --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port 29500 \
    --nproc_per_node $NPROC_PER_NODE train.py \
    --config configs/let-$SIZE.json \
    --text_tokens data/text/train.bin \
    --data_spec configs/data.json \
    --output_dir outputs/let-$SIZE \
    $PER_GPU --compile "$@"
