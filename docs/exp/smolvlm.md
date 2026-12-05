# SmolVLM supervised visual-control baseline

Run commands from the repository root. Source `tools/learning-env.sh` first.
The runtime directory defaults to `./runtime`; to reuse existing sibling artifacts,
set `export CLEAN_ROOM_RUNTIME="$(cd ../runtime && pwd)"` before sourcing it.


This experiment skips zero-shot evaluation. It adapts the pinned
`HuggingFaceTB/SmolVLM-256M-Instruct` checkpoint to the existing expert actions,
then compares autonomous rollouts with the existing ViT checkpoint. All commands
below run from the repository root. The recorded experiment used GPUs 0–3;
set `CLEAN_ROOM_EXPERIMENT_GPUS` to choose another GPU list for the runner.

## Environment

```bash
source tools/learning-env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
export CLEAN_ROOM_EXPERIMENT_GPUS="$CUDA_VISIBLE_DEVICES"
uv pip install --python "$CLEAN_ROOM_RUNTIME/venv/bin/python" -r tools/requirements-smolvlm.txt
```

The base checkpoint revision is `7e3e67edbbed1bf9888184d9df282b700a323964`.
Download its safetensors and processor/tokenizer files into the configured HF cache
before enabling offline mode. The experiment uses Transformers 4.57.1, PEFT 0.17.1,
Accelerate 1.11.0, and the existing PyTorch 2.7.1+cu128 environment. Runs save their
actual package versions. The upstream interfaces are documented in the
[model card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) and
[Transformers documentation](https://huggingface.co/docs/transformers/model_doc/idefics3).

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## Data and policy

The shared dataset has 240 training episodes (3,843 decisions) and 60 validation
episodes (962 decisions). Whole episodes are split before four-frame windows are
formed. The first image repeats to fill initial history; resets clear history.
The loader reads only RGB frame paths and action labels as features/targets.

The official chat template presents a fixed task/action instruction and four
separate chronological images. Each image is processed at 512×512, without
high-resolution image splitting, producing 64 visual tokens per frame. No token
truncation is applied. The loss supervises the assistant action string and
`<end_of_utterance>`, including the template's leading response space. All prompt,
image and padding labels are masked. Generation is greedy with token-prefix
constraints spanning exactly 13 complete action strings, terminated by the same
assistant end token. No simulator legality mask is used.

LoRA rank 16 / alpha 32 targets the actual decoder q/k/v/o and gate/up/down linear
layers. The vision encoder and multimodal projector remain frozen. Their image
features are cached offline, independently of action labels. Preparation checks
that individual frame encodings match the four-image forward and that cached
features reproduce model logits. Rollouts compute features from live camera images.

## Preparation and smoke checks

Use a new output directory for a new experiment; the trainer appends metrics.

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" -m pytest python/tests/test_smolvlm.py python/tests/test_learning.py -q
"$CLEAN_ROOM_RUNTIME/venv/bin/torchrun" --standalone --nproc_per_node=4 \
  -m clean_room_env.learning.smolvlm_train prepare \
  --data "$CLEAN_ROOM_RUNTIME/data/expert-300" --cache "$CLEAN_ROOM_RUNTIME/data/smolvlm-features" --batch-size 16
"$CLEAN_ROOM_RUNTIME/venv/bin/torchrun" --standalone --nproc_per_node=4 \
  -m clean_room_env.learning.smolvlm_train train \
  --data "$CLEAN_ROOM_RUNTIME/data/expert-300" --cache "$CLEAN_ROOM_RUNTIME/data/smolvlm-features" \
  --output "$CLEAN_ROOM_RUNTIME/runs/smolvlm-overfit" --limit 64 --epochs 100 \
  --save-every 100 --batch-size 16 --lr 0.001
```

Inspect the cached metadata's decoded action targets and the overfit checkpoint's
`run.json`. The trainer checks nonzero, finite adapter gradients and absent frozen
parameter gradients. A successful overfit check means at least 95% constrained
action accuracy on those 64 examples, not autonomous task completion.

## Full experiment

The simulator server is needed for rollouts, but not for offline training:

```bash
npm run dev -- --host 127.0.0.1
```

In a second shell with the environment above:

```bash
"$CLEAN_ROOM_RUNTIME/venv/bin/python" tools/run-smolvlm-experiment.py
"$CLEAN_ROOM_RUNTIME/venv/bin/python" tools/smolvlm-videos.py
"$CLEAN_ROOM_RUNTIME/venv/bin/python" tools/summarize-smolvlm.py
```

The runner checks the overfit result, executes a trained-adapter validation episode,
then trains seeds 42/43/44 independently with four-GPU DDP. Each run uses 30 epochs,
per-GPU batch 16 (effective batch 64), AdamW, initial LR 0.0003, cosine decay,
gradient clipping at 1.0, and bfloat16. Candidate epochs 10/20/30 are compared on
the same first 12 validation episode seeds. Selection uses completion, correct
fraction, lower rejection fraction, then earlier epoch.

Final seeds 200000–200199 are fixed in `protocol.json` before training. Each selected
adapter and the original selected ViT checkpoint run on all 200 seeds, one garment,
256-action limit. Four independent evaluator processes each handle 50 episodes on
one GPU. The primary comparison is SmolVLM training seed 42 against ViT; seeds 43
and 44 measure training variability. Final results do not select models.
The runner also recomputes action accuracy for each selected adapter after merging
LoRA into the bfloat16 deployment weights. Both training-time and deployment-model
validation metrics are retained so small numerical differences remain visible.

Individual adapter evaluation uses the shared evaluator:

```bash
CUDA_VISIBLE_DEVICES=0 "$CLEAN_ROOM_RUNTIME/venv/bin/python" -m clean_room_env.learning.evaluate \
  --checkpoint "$CLEAN_ROOM_RUNTIME/runs/smolvlm-comparison/seed-42/epoch-010" \
  --output "$CLEAN_ROOM_RUNTIME/runs/smolvlm-manual-eval" --episodes 30 --seed-start 300000 --videos 2
```

Replace the example checkpoint with the path recorded in `selected.json`.

## Artifacts and measurement

`$CLEAN_ROOM_RUNTIME/runs/smolvlm-comparison/` contains the protocol, progress status, selected
paths, training metrics, optimizer/RNG state, adapters, processors, fixed prompts,
base revision, action mapping, split manifests, validation selection, confusion
matrices, final episode traces/videos, and per-call timings. The summary writes
`docs/results/smolvlm.md` and `comparison.json`, including Wilson intervals, a paired
episode-bootstrap interval, and an exact McNemar comparison for the primary run.

`smolvlm-videos.py` records one success and one failure for the primary SmolVLM
and ViT when those outcomes exist. It reuses scored videos when available;
otherwise it replays a scored seed and verifies the complete action/outcome trace
matches exactly. Paths and verification results are written to `videos.json`.

Both policies memoize deterministic actions for exactly identical four-frame pixel
histories within an episode. They still execute and score every action until success
or the fixed limit. SmolVLM also reuses frozen features for repeated frame pixels.
Reported latency excludes memoized action calls. Policy latency includes image
preprocessing/transfer and inference; inference latency excludes preprocessing.
Neither includes browser capture. Raw samples and cache-hit counts are saved.

SmolVLM's four 512×512 inputs differ from ViT's 256×256 composite of four 128×128
tiles. The comparison measures these configured systems. The original dataset's
partial observability and conflicting labels remain, and validation action
accuracy is distinct from fresh-seed autonomous completion.
