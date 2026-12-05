# PPO with environment-ground-truth rewards

Run commands from the repository root. Source `tools/learning-env.sh` first.
The runtime directory defaults to `./runtime`; to reuse existing sibling artifacts,
set `export CLEAN_ROOM_RUNTIME="$(cd ../runtime && pwd)"` before sourcing it.


Set `CLEAN_ROOM_PPO_GPUS=4,5,6,7` to reproduce the original hardware allocation.
The launcher otherwise preserves `CUDA_VISIBLE_DEVICES`, defaulting to GPU 0.

Run from the repository root, with the local simulator running on `127.0.0.1:5173`:

```bash
tools/run-ppo.sh --output "$CLEAN_ROOM_RUNTIME/runs/ppo-100k" \
  --total-steps 100000 --eval-every 10000
```

Use a new output directory for every run. The launcher sources the local cache and
temporary-file settings, obtains the UUIDs of the selected GPUs, and exposes
only those GPUs to a single-node `torchrun` job, with one process per GPU.
The trainer verifies the selected UUIDs. Chromium uses SwiftShader software rendering.
The existing imitation checkpoints and datasets are preserved.

## Initial experiment

- Actor: imitation checkpoint `$CLEAN_ROOM_RUNTIME/runs/vit-tiny/epoch-040.pt`.
- Critic: a zero-initialized scalar linear head on the same ViT image features.
- Policy and critic inputs: only the four-frame, 2×2 robot-camera composite.
- Training: 4 environments per GPU, 16 total, sampled actions, 125 vector steps
  per rollout, 2,000 total transitions per update, 50 updates = exactly 100,000
  training transitions. Evaluation transitions are tracked separately.
- One garment on the existing layout; training episodes use only the 240 fixed
  training seeds, sampled with replacement. History is cleared on every reset.
- End immediately when the simulator GT reports `complete`: all garments in their
  correct drawers, no held garment, all drawers closed. Otherwise truncate after
  128 actions, including rejected actions. Success wins if reached on action 128.
- Reward: +1 for completion, -0.001 per action, an additional -0.01 for a rejected
  action. No reward-model or VLM calls, and no repeated pickup/deposit bonuses.
- PPO-Clip with GAE (`gamma=0.99`, `lambda=0.95`), clip 0.2, value-loss clipping
  0.2, value coefficient 0.5, entropy coefficient 0.01, gradient norm cap 0.5.
- AdamW: ViT backbone LR 1e-5, action-head LR 3e-5, value-head LR 1e-4, decayed
  linearly to 10% of initial rates. Four optimization epochs, local minibatch 64.
- KL early stopping at approximate old-policy KL 0.02; logs expose entropy,
  policy/value losses, gradient norm, clip fraction, and optimizer-step count.
- Rollout images are uint8 tensors in RAM. They are normalized identically to
  imitation training before inference and optimization. Rollout frames are not
  accumulated as another on-disk image dataset.

Ground truth is used for rewards, completion, and metrics, never as a feature for
either actor or critic. The critic therefore cannot introduce privileged state
into deployed behavior. Both heads share the existing visual backbone; evaluation
mode disables dropout during PPO while keeping gradients enabled for updates.

## Time limits and returns

Successful episodes have `terminated=True`. Timeouts have `truncated=True` and
bootstrap the value of the **final pre-reset image**. GAE recursion stops at both
kinds of episode boundary. It never uses a reset image as the timeout's bootstrap
observation or carries advantages/history into a new episode. A rollout boundary
without an episode ending bootstraps normally and preserves the running episode.

## Evaluation and artifacts

The frozen BC actor is evaluated before updates on the same 12 validation seeds
used in the imitation experiment. Every 10,000 training transitions, the PPO
policy is evaluated greedily on those seeds with a 256-action limit. Checkpoints
are ranked by completion, correctly stored fraction, then lower rejection rate;
the earliest checkpoint wins an exact tie. The untouched final seeds do not enter
selection.

After training, the best PPO checkpoint and frozen BC actor are evaluated on the
same 30 fresh environment seeds, 300000–300029, with the original 256-action
limit. Report the paired baseline/PPO comparison, Wilson completion intervals,
rejection fractions, and steps per successful episode. Final PPO traces and
representative success/failure MP4s are saved. These final episodes are distinct
from both training and validation seeds and from the previous experiment's final
seeds.

Output files include:

- `config.json`: hyperparameters, physical GPU UUIDs, reward rule, all seed lists.
- `metrics.jsonl` and `status.json`: update metrics and current/completed status.
- `episodes-rank-*.jsonl`: training episode outcomes, returns, and truncations.
- `validation-*.json`: fixed-seed validation results.
- `step-*.pt`, `best.pt`, `selection.json`: checkpoints and validation selection.
- `results.json`: final paired PPO/BC results and total training transitions.
- `final-ppo-*.json`, `final-bc-*.json`, `*.mp4`: final traces and videos.

The model checkpoint's `model` key contains the compatible 13-class actor; the
`actor_critic` key additionally stores the value head. Optimizer state is saved.
No automatic extension past the initial 100,000-transition budget occurs.

## Checks

```bash
source tools/learning-env.sh
CUDA_VISIBLE_DEVICES='' "$CLEAN_ROOM_RUNTIME/venv/bin/python" -m pytest \
  python/tests/test_ppo.py \
  python/tests/test_learning.py

tools/run-ppo.sh --output "$CLEAN_ROOM_RUNTIME/runs/ppo-smoke-new" \
  --total-steps 256 --rollout-steps 64 --envs 1 --eval-every 256 \
  --val-episodes 4 --final-episodes 4 --max-steps 32 --eval-max-steps 32 \
  --update-epochs 2 --minibatch 32
```

PPO follows the [CleanRL implementation reference](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py).
Termination/truncation follows [Gymnasium's time-limit guidance](https://gymnasium.farama.org/main/tutorials/handling_time_limits/).
The four-frame observability limitation persists; improved rewards cannot supply
missing visual memory, and improved completion is an experimental outcome.
