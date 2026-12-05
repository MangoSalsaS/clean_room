# Rooms with 1–5 garments

This benchmark extends the original one-garment experiments. The simulator's
eight-garment default is retained. Collection and each controller explicitly
select between one and five garments. Item count is `1 + seed % 5`; garment
appearance, positions, and robot starts follow the existing seeded simulator.
This evaluates new scenes on the same layout with familiar clothing types.

## Fixed protocol

- Collect 1,500 expert episodes at seeds 510000–511499: 300 per item count.
- Split complete episodes within each count: 1,200 training and 300 validation
  episodes, with 240/60 at each count. Validation lists interleave the five counts.
- Require accepted, successful training demonstrations to cover all 24 variants
  in every one of the 10 colors (240 appearances), plus all five item counts.
  Failed or rejected demonstrations are retained for inspection and excluded by
  the existing loader and the coverage audit.
- Use 512 actions for collection, PPO training, DAgger collection, validation,
  and final evaluation. A 25-scene pilot and the expert collection check the
  budget; the recovery teacher has a separate training-only browser preflight.
- Train ViT imitation for 60 epochs and select among epochs 20/40/60 on all 300
  validation scenes. PPO and DAgger start from that selected new baseline.
- Run approximately 300k PPO transitions, rounded up to a full distributed
  rollout batch. Use four DAgger rounds, each with 5,000 queried labels and
  1,000 updates, preserving the existing expert mixing schedule and loss.
- Fine-tune the existing SmolVLM-256M baseline with LoRA seeds 42/43/44 on a new
  feature cache. Select epochs 10/20/30 on the same 300 validation scenes.
  This is the existing SmolVLM controller; SmolVLA is a different integration.
- After every method is selected, evaluate each with the shared evaluator on
  seeds 900000–900199: 200 unseen scenes, 40 per item count. Final scenes never
  select checkpoints or tune hyperparameters.

Policies retain four robot RGB frames, their existing preprocessing, and the
13-action interface. Item counts, appearance inventories, progress, and other
simulator state are used for collection or scoring only. They are not model inputs.

## Run

Run from the repository root. Start the simulator in a separate shell:

```bash
export CLEAN_ROOM_RUNTIME="$(cd ../runtime && pwd)"
source tools/learning-env.sh
npm run dev -- --host 127.0.0.1
```

Then run the entire workflow, using any explicitly selected local GPUs:

```bash
export CLEAN_ROOM_RUNTIME="$(cd ../runtime && pwd)"
source tools/learning-env.sh
"$CLEAN_ROOM_RUNTIME/venv/bin/python" tools/run-multi-item-experiment.py \
  --runtime "$CLEAN_ROOM_RUNTIME" --gpus 0,1,2,3 --nccl-host-transport
```

The current host needs `--nccl-host-transport`: four-GPU training passed with
GPU fabric transports disabled for this job because its fabric manager service
is stopped. This sets `NCCL_CUMEM_ENABLE=0`, `NCCL_P2P_DISABLE=1`,
`NCCL_NVLS_ENABLE=0`, and `NCCL_MNNVL_ENABLE=0`; it does not change system services.
These transport controls are described in the
[NVIDIA NCCL environment reference](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html).
Omit the flag on hosts with working GPU fabric.

The runner also accepts `--phase data`, `--phase train`, and `--phase report`.
Collection and teacher preflight run without CUDA. Training stops with a
`blocked` status if CUDA initialization or allocation fails; it does not substitute CPU training.
After CUDA becomes available, repeat the command with `--phase train` and the
same GPU configuration and output directory.

Completed stages have command receipts and expected artifact checks. Collection
resumes completed episodes. Partial training is preserved and deliberately
rejected by trainers rather than silently restarted or treated as complete.
Use a new run directory for a changed protocol or an interrupted training job
that cannot be resumed by its trainer.

For an independent coverage check:

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m clean_room_env.learning.coverage \
  --data "$CLEAN_ROOM_RUNTIME/data/expert-multi-1500"
```

For a CPU/browser-only DAgger teacher check:

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m clean_room_env.learning.dagger train \
  --smoke-only --data "$CLEAN_ROOM_RUNTIME/data/expert-multi-1500" \
  --output "$CLEAN_ROOM_RUNTIME/runs/multi-item-teacher-check" \
  --min-garments 1 --garments 5 --max-steps 512 --envs 4
```

## Artifacts and comparison

The new dataset lives in `runtime/data/expert-multi-1500`; the new feature cache
lives in `runtime/data/smolvlm-multi-features`. The default run directory is
`runtime/runs/multi-item-v1`. Original datasets and model checkpoints are retained.

The run records its protocol, status, stage commands, logs, selected checkpoints,
per-episode traces, and sample videos. `comparison.json` contains all six trained
controllers (the three ViT methods and three SmolVLM training seeds), paired
completion differences against imitation, and confidence intervals. `report.md`
reports full-room completion, stored fraction, rejections, measured inference
latency, and results separately for every item count. The extra SmolVLM seeds
measure training variability; they are not independent architectures.

## Parallel SmolVLM training

While the primary workflow uses GPUs 0–3, launch the independent SmolVLM work
on GPUs 4–7 from another shell:

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" tools/run-multi-item-smolvlm.py \
  --runtime "$CLEAN_ROOM_RUNTIME" --gpus 4,5,6,7
```

Feature preparation starts on GPU 4; the three fine-tuning seeds then use all
four secondary GPUs. This branch reuses the shared dataset and writes the
standard feature, overfit, and training artifacts. The primary workflow reuses
them, waits for parallel training if necessary, and performs validation selection
and final comparison. Actual training devices remain in each checkpoint's
configuration and the SmolVLM protocol. Progress is recorded separately in
`parallel-smolvlm-status.json`.
