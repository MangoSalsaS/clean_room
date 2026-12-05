# Camera-only imitation baseline

Run commands from the repository root. Source `tools/learning-env.sh` first.
The runtime directory defaults to `./runtime`; to reuse existing sibling artifacts,
set `export CLEAN_ROOM_RUNTIME="$(cd ../runtime && pwd)"` before sourcing it.


All commands below run from the repository root. All environments,
packages, caches, browser profiles, temporary files, data, model weights, checkpoints,
logs and videos are kept under that directory. No remote compute is used.

## Setup and simulator

```bash
source tools/learning-env.sh
uv venv "$CLEAN_ROOM_RUNTIME/venv" --python 3.12
uv pip install --python "$CLEAN_ROOM_RUNTIME/venv/bin/python" -r tools/requirements-learning.txt
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m playwright install chromium
npm ci --no-audit --no-fund
npm run dev -- --host 127.0.0.1
```

A supported CUDA driver is required. Set `CUDA_VISIBLE_DEVICES` and use one
`torchrun` process per selected GPU; the original run used eight GPUs. The browser uses software WebGL, so collection
can run independently of GPU training. `tools/learning-env.sh` directs caches and
temporary files locally and preserves your device selection. It must be sourced in
each shell before running commands. Training on CPU is explicitly rejected.

The `?batch=1` simulator mode uses a square 256×256 robot camera, renders only on
actions/captures and skips overview rendering. This camera configuration is shared
by collection and evaluation. `?collect=1` additionally exposes `expertAction()`;
policy evaluation does not enable it. Normal interactive behavior is unchanged.
The `reset(seed, garmentCount)` browser method selects a reproducible subset of
existing garments. Omitting the count retains the usual eight-garment task.

## Collect

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m clean_room_env.learning.collect \
  --output "$CLEAN_ROOM_RUNTIME/data/expert-300" --episodes 300 --workers 4
```

Default seeds are 1000–1299, with one garment and a 256-decision limit. The seed
manifest is fixed before collection and split by complete episode into 240 train
and 60 validation episodes. There is no offline test split. Each PNG frame is
stored once at 256×256. Per-episode JSONL files contain pre-action frame paths,
action IDs/payloads, accepted/rejected outcomes, and final success. Failed and
rejected episodes remain identifiable on disk and are excluded by the loader.
`smoke.json` checks deterministic resets, image variation and accepted expert
execution. `collection.json` records totals, split sizes, duration and storage.
Reusing the same configuration resumes finished episodes; incompatible manifests
are rejected. Use a new output directory for another experiment.

## Overfit check and training

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m clean_room_env.learning.train \
  --data "$CLEAN_ROOM_RUNTIME/data/expert-300" --output "$CLEAN_ROOM_RUNTIME/runs/overfit-new" \
  --limit 64 --epochs 100 --save-every 100 --batch-size 64 \
  --workers 0 --lr 0.001 --weight-decay 0

"$CLEAN_ROOM_RUNTIME/venv/bin/torchrun" --standalone --nnodes=1 --nproc_per_node=8 \
  --max_restarts=0 -m clean_room_env.learning.train \
  --data "$CLEAN_ROOM_RUNTIME/data/expert-300" --output "$CLEAN_ROOM_RUNTIME/runs/vit-tiny-new" \
  --epochs 60 --save-every 20 --batch-size 32 --workers 2
```

The policy is standard pretrained ViT-Tiny/16 (192 hidden dimensions, 12 blocks)
with a 13-class head, resized positional embeddings, and 256×256 input. At each
sample the loader pads/resizes each of the last four robot frames to 128×128 and
stitches them online: oldest at top left, newest at bottom right. Initial history
repeats the first frame; no sample crosses an episode boundary. Rollouts use the
same preprocessing. There are no additional inputs, recurrence, temporal modules,
legal-action masks or geometric augmentations.

Training uses cross-entropy, AdamW, cosine learning-rate decay and bfloat16. The
full-run effective batch size is 256 (32 per GPU). Checkpoints include model and
optimizer state, preprocessing, action mapping, dataset splits, epoch and metrics.
Metrics include validation loss, accuracy, per-action recall and a confusion
matrix. Choose a new run directory for each training run.

## Environment evaluation and checkpoint selection

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m clean_room_env.learning.evaluate \
  --checkpoint "$CLEAN_ROOM_RUNTIME/runs/vit-tiny/epoch-020.pt" \
  --output "$CLEAN_ROOM_RUNTIME/runs/val-020-new" --episodes 12 \
  --seeds-file "$CLEAN_ROOM_RUNTIME/data/expert-300/dataset.json" --videos 1
```

Evaluate each candidate on the identical validation seeds, then select it with:

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m clean_room_env.learning.select \
  "$CLEAN_ROOM_RUNTIME/runs/val-020/results.json" "$CLEAN_ROOM_RUNTIME/runs/val-040/results.json" \
  "$CLEAN_ROOM_RUNTIME/runs/val-060/results.json" --output "$CLEAN_ROOM_RUNTIME/runs/selection-new.json"
```

Candidates are ranked by validation completion rate, correctly stored fraction,
then lower rejection fraction; earlier epoch breaks a remaining tie. No fresh
final evaluation seeds are used for selection. Evaluate the chosen checkpoint on
fresh environment seeds, without creating an offline test dataset:

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m clean_room_env.learning.evaluate \
  --checkpoint PATH_PRINTED_BY_SELECTION \
  --output "$CLEAN_ROOM_RUNTIME/runs/final-new" --episodes 30 --videos 3
```

Final default seeds are 100000–100029 and the decision limit is 256. Evaluation
rejects training-seed overlap. Only the four camera images reach the model; hidden
state is used separately to score completion and stop an episode. `results.json`
reports completion with a Wilson 95% interval, garment correctness, steps per
success, rejection fraction, model-only CUDA inference latency, parameter count
and hardware. JSON action traces and MP4 videos make failures inspectable.

## Verification and limitations

```bash
npm --prefix clean-room-env run build
npm --prefix clean-room-env test
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m pytest python/tests
CLEAN_ROOM_INTEGRATION=1 "$CLEAN_ROOM_RUNTIME/venv/bin/python" -m pytest \
  python/tests/test_integration.py -rs
```

These experiments establish a one-garment baseline on the existing fixed layout.
New seeds vary starts, garments and placements; they do not establish layout or
full-room generalization. The shared oracle can route toward garments outside the
four-frame view, and cardinal movement does not automatically turn the camera.
Identical observations may therefore demand different expert actions. Closed-loop
rollouts can also leave the demonstration distribution. High offline accuracy
alone does not establish successful autonomous cleaning. Future work is an expert
that visibly searches, additional observations/longer memory if the model contract
is changed, or on-policy data aggregation. None is silently supplied to this policy.

Model API and input-size behavior follow the [timm documentation](https://huggingface.co/docs/timm/main/model_api).
Single-machine distributed training follows [PyTorch torchrun](https://docs.pytorch.org/docs/main/elastic/run.html).
