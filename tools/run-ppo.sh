#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/learning-env.sh"
cd "$ROOM_ROOT"
# Accept physical indices or GPU UUIDs; preserve an existing device selection.
export CLEAN_ROOM_PPO_GPUS="${CLEAN_ROOM_PPO_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
ppo_gpu_uuids=$(nvidia-smi --id="$CLEAN_ROOM_PPO_GPUS" --query-gpu=uuid --format=csv,noheader | paste -sd, -)
export CUDA_VISIBLE_DEVICES="$ppo_gpu_uuids"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
IFS=',' read -ra ppo_devices <<< "$ppo_gpu_uuids"
exec "${CLEAN_ROOM_TORCHRUN:-$CLEAN_ROOM_RUNTIME/venv/bin/torchrun}" \
  --standalone --nnodes=1 --nproc_per_node="${#ppo_devices[@]}" \
  --max_restarts=0 -m clean_room_env.learning.ppo \
  --checkpoint "${CLEAN_ROOM_CHECKPOINT:-$CLEAN_ROOM_RUNTIME/runs/vit-tiny/epoch-040.pt}" \
  --data "${CLEAN_ROOM_DATA:-$CLEAN_ROOM_RUNTIME/data/expert-300/dataset.json}" "$@"
