# Camera-only room cleaning: implementation plan

This document preserves the original experiment plan and recorded run settings.
Use the [current setup guide](learning.md) for commands and configurable paths.

## Implemented baseline (November 8, 2026)

Steps 1–5 are implemented in `python/clean_room_env/learning/`.
See `docs/exp/learning.md` for setup and independent collection,
training and evaluation commands. Generated files use `CLEAN_ROOM_RUNTIME`. The recorded baseline ran on eight H200 GPUs.

The first dataset contains 300 one-garment expert episodes: 240 train and 60
validation, with 4,805 individual frames (3,843 train / 962 validation), about
100.6 MB. There is no offline test split. Four-frame 2×2 composites are constructed
online during training and rollout. Final testing uses fresh environment seeds. See `docs/results/imitation.md` for measured results.

## PPO fine-tuning

The GT-reward PPO trainer is implemented in
`python/clean_room_env/learning/ppo.py`. Its original run used physical GPUs 4–7; the launcher now accepts a GPU list. See `docs/exp/ppo.md` for the 100,000-transition
experiment, reward rules, episode limits, checkpoint selection and rerun commands.
The actor and critic both retain camera-only inputs; environment GT is used for
rewards, completion and scoring.

The first PPO run completed 100,000 training transitions. On 30 fresh, paired
one-garment episodes, PPO completed 11/30 versus the frozen imitation policy's
7/30; rejected actions fell from 82.7% to 8.8%. See `docs/results/ppo.md` for confidence
intervals, validation selection, traces, videos, and the selected checkpoint.


## Controlled PPO continuation results

The controlled extension from 100k to 300k total transitions is complete, using
only GPUs 4–7 with actor, critic, and Adam state restored. Rewards and architecture
were unchanged. Validation on all 60 seeds selected the 300k checkpoint. On 200 fresh
paired environment seeds, completion was 43/200 for imitation, 51/200 for 100k PPO,
and 78/200 for 300k PPO. Pickup improved from 26% to 40% between PPO checkpoints.
See `docs/results/ppo-continuation.md` and `docs/exp/ppo-continuation.md` for the
learning-rate schedule, GT stage metrics, uncertainty, checkpoints, and reruns.

## Directory layout

```text
<repository>/
  docs/exp/          # Experiment guides and plans
  docs/results/      # Measured result reports
  python/            # Controller and learning package
  tools/             # Launchers and report generators
  runtime/           # Ignored artifacts; override with CLEAN_ROOM_RUNTIME
```

The simulator is a Three.js/TypeScript browser environment controlled from Python
through Playwright. It is a discrete room-cleaning task, not PyBullet or physical
robot-arm simulation. The first objective is to train a lightweight visual policy
by imitating the existing expert, then evaluate autonomous cleaning on unseen seeds.

## Agreed model and input

Use a **small standard Vision Transformer (ViT)** with a 13-class action head.
The only policy input is one image made by stitching the last four robot-camera
frames into a fixed 2x2 grid. Do not use a CNN-GRU, recurrent state, separate
temporal model, global camera, coordinates, object lists, or carrying flags.

At decision step t, the composite image is:

```text
+----------------+----------------+
| frame t-3      | frame t-2      |
| oldest         |                |
+----------------+----------------+
| frame t-1      | frame t        |
|                | newest         |
+----------------+----------------+
```

Resize each robot frame to a fixed tile size, preserving aspect ratio with padding
if necessary. A reasonable first experiment is 128x128 pixels per tile, producing
a 256x256 RGB image. Confirm that garments and drawers remain recognizable.
Use a ViT implementation/checkpoint that supports the chosen resolution (including
positional-embedding resizing when needed). Start with a pretrained ViT-Tiny and
replace its classifier with a 13-action head; compare to training from scratch if
time permits. Treat model size and input resolution as experimental choices.

The ViT's ordinary spatial positions identify each frame's location in the grid.
No separate temporal embeddings are needed for this baseline. Tile order must
remain identical during collection, training, and evaluation.

Repeat the first frame to fill missing history at episode start. Clear the frame
buffer on every reset. Never build a composite across episode boundaries. Capture
the current frame before executing the action used as its label. Initially use
four consecutive decision frames; four frames may not provide enough history for
long-range navigation, so record failures caused by limited memory explicitly.

## What already exists and what must be built

Existing foundations:

- `src/sim/actions.ts`: 13 discrete actions.
- `src/sim/traces.ts`: `nextOracleAction` and `oracleTrace`, using privileged state.
- `src/sim/selectors.ts`: progress and completion predicates.
- `python/clean_room_env/env.py`: reset, step, robot RGB capture, state access.
- `python/clean_room_env/browser.py`: headless Chromium through Playwright.
- Seeded episodes, action logs, and simulator tests.

Now implemented in `python/clean_room_env/learning/`: expert collection interface,
dataset exporter, four-frame composite loader, ViT training, learned-policy rollout
evaluation, and metrics. The sections below describe the design of that baseline.
The included `simple_agent.py` chooses random drawers; it is not the demonstration
expert. The baseline trainer is now implemented; robustness and RL remain future work.

## Phase 1: headless server smoke test

From ``, install the JavaScript dependencies and start Vite:

```bash
npm ci
npm run dev -- --host 127.0.0.1
```

In another shell, from the same directory:

```bash
uv sync --directory python --extra dev
uv run --directory python playwright install --with-deps chromium
uv run --directory python python -m clean_room_env.demo
```

The demo is an existing API/capture smoke test, not the dataset collector. Review
its saved outputs. Chromium dependency installation may need administrator access.
Use a supported Linux environment, Node compatible with the pinned Vite version,
Python >=3.11, and uv. PyTorch and the ViT library are pinned in
`tools/requirements-learning.txt`. Training will benefit from a CUDA GPU.

No desktop display is required. WebGL availability and performance must be checked
on this particular server. Confirm nonblank robot captures, reproducible resets,
and accepted action execution. Measure steps/second before scaling collection.
Software rendering may be needed if GPU-backed WebGL is unavailable. The current
page renders both cameras; capture only the robot view for the dataset, and consider
disabling unused overview rendering/background animation if throughput is poor.

## Phase 2: export expert demonstrations

Expose `nextOracleAction` through a collection-only browser method, or implement a
Python bridge to the same expert. Query it using authoritative simulator state.
The expert may access privileged state to generate labels; the student may not.

For each seed:

1. Reset the environment and clear image history.
2. Capture the current robot frame.
3. Ask the expert for the next action.
4. Save the current frame and action label, then execute that action.
5. Repeat until completion or a documented step limit; record the outcome.

Store individual frames once, with one JSONL manifest per episode containing
episode ID, seed, step, frame path, action ID/payload, outcome, and final success.
Create the four-frame composite in the dataset loader instead of duplicating
overlapping images on disk. Store debugging state separately, if useful, and never
load it as a model feature. Keep rejected actions and failed episodes identifiable;
inspect their cause before deciding whether to include them as demonstrations.

Start with a few hundred short, one-garment episodes as a pipeline test, then
increase diversity and difficulty based on measured rollout performance. Save a
fixed seed manifest and split complete episodes 80/20 into train/validation before constructing examples.
There is no offline test split; final testing uses fresh simulator episodes.
Never split individual frames randomly.

Critical limitation: the current oracle knows where unseen clothes are. It can
choose actions that cannot be inferred even from the last four views. Inspect
demonstrations and start with short tasks where the relevant garment/destination
can be observed. An expert that looks around before selecting a target is a later
extension; a full-room state-aware oracle alone does not solve observability.

## Phase 3: supervised imitation training

```text
Four-frame robot-view composite (RGB)
                 |
             Small ViT
                 |
         13-class linear head
                 |
        Next action probabilities
```

This is behavior cloning through ordinary supervised classification. It does not
need a VLM chat template, text generation, GRPO, or a reward model. Fine-tuning a
pretrained ViT is supervised fine-tuning in the general sense, rather than LLM SFT.

- Minimize cross-entropy against the expert action ID.
- Define one stable action-ID mapping from the existing 13 discrete actions.
- Apply identical preprocessing during training and rollout.
- Start with no geometric augmentation: flipping or rotating images changes action
  semantics, and rearranging tiles destroys temporal order.
- If adding color augmentation, use mild, consistent transforms across all tiles
  and verify that task-relevant colors remain distinguishable.
- Track validation loss, overall accuracy, and per-action confusion, especially
  uncommon pickup/drop/drawer actions. Address imbalance if it causes failures.
- Save checkpoint, optimizer state, seed splits, preprocessing, and action mapping.
- Select checkpoints using validation rollouts; reserve fresh environment seeds for final
  comparisons. Browser simulation is not required during offline training.

First verify that the model can overfit a small demonstration subset. Then train
on the full training split. High held-out action accuracy is useful but does not
establish that autonomous cleaning works.

## Phase 4: autonomous rollout evaluation

Replace expert actions with the ViT's highest-probability action. At each step,
capture the robot view, update the four-frame buffer, stitch it, infer the next
action, and execute. Keep this loop identical to collection timing.

Only the four robot images enter the policy. Do not feed progress, rejection
reasons, coordinates, debug state, or simulator-derived legal-action masks into it.
The evaluator may use hidden simulator state to measure success and stop completed
episodes; this is separate from policy input. Keep the fixed step limit explicit.

Report on fixed held-out episodes:

- Task completion rate and fraction of correctly stored garments.
- Steps per successful episode and rejected-action fraction.
- Inference latency, parameter count, and hardware.
- Representative success/failure videos and action confusion.

Suggested ablations: one frame versus the four-frame composite, pretrained versus
random initialization, and demonstration count. Use multiple training seeds when
practical and report uncertainty. If claiming layout generalization, hold out room
layouts explicitly; new scene seeds alone do not establish it.

## Phase 5: improve robustness, then consider visual-reward RL

If imitation drifts into unfamiliar states, collect additional expert labels on
student rollouts (DAgger-style aggregation), subject to the same observability
limitations. Expand from one garment to several and finally full-room episodes.

After a functioning imitation baseline, consider a frozen VLM judge that scores
short robot-view clips for observable progress. Validate it against camera turns,
failed pickups, wrong-drawer placements, repeated interactions, and hidden objects
before using it for training. A single image's apparent cleanliness cannot verify
whole-room cleaning. Use independent success metrics, not the judge score alone.

For a ViT action classifier, PPO is a more natural first RL extension than a
language-model GRPO pipeline. GRPO remains an optional later direction if the
controller is changed to a generative VLM. Neither is needed for the first result.

## First deliverable

A headless, reproducible pipeline that exports robot-view expert episodes, trains
a small ViT on four-frame stitched images, and measures autonomous task completion
on held-out seeds. Keep dataset generation, offline training, and rollout evaluation
as separate commands so each can be debugged and rerun independently.
