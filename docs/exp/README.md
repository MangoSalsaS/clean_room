# Learning experiments

Run commands from the repository root and source `tools/learning-env.sh`.
Runtime artifacts default to the ignored `runtime/` directory. To reuse the
existing sibling artifacts, set `CLEAN_ROOM_RUNTIME="$(cd ../runtime && pwd)"`
before sourcing the setup script. It preserves existing cache and GPU settings.

- [Imitation learning setup and training](learning.md)
- [Rooms with 1–5 garments: dataset and complete comparison](multi-item.md)
- [PPO fine-tuning](ppo.md)
- [PPO continuation](ppo-continuation.md)
- [SmolVLM comparison](smolvlm.md)
- [DAgger recovery training](dagger.md)
- [Original imitation experiment plan](imitation-plan.md)
- [Original SmolVLM experiment plan](smolvlm-plan.md)
- [Measured results](../results/README.md)

GPU allocation is configurable. `CLEAN_ROOM_PPO_GPUS` accepts physical indices or
UUIDs; the PPO launcher defaults to `CUDA_VISIBLE_DEVICES`, then GPU 0. Override
its executable, initial checkpoint, and dataset with `CLEAN_ROOM_TORCHRUN`,
`CLEAN_ROOM_CHECKPOINT`, and `CLEAN_ROOM_DATA`, or pass `--checkpoint` and `--data`.
DAgger and the SmolVLM runner use `CLEAN_ROOM_EXPERIMENT_GPUS`, defaulting to
`CUDA_VISIBLE_DEVICES`, then GPU 0. SmolVLM also accepts `--gpus`.
Direct `torchrun` commands use one process per visible GPU.

The SmolVLM runner accepts `--runtime`, `--run`, `--data`, `--cache`, `--checkpoint`,
`--overfit-checkpoint`, `--python`, and `--torchrun`; use `--help` for details.
`tools/smolvlm-videos.py` accepts the same options. Offline model loading is optional:
set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` only after caching weights.
