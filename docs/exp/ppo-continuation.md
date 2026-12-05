# Controlled PPO continuation: 100k to 300k transitions

Run commands from the repository root. Source `tools/learning-env.sh` first.
The runtime directory defaults to `./runtime`; to reuse existing sibling artifacts,
set `export CLEAN_ROOM_RUNTIME="$(cd ../runtime && pwd)"` before sourcing it.


From the repository root, with the existing local simulator running:

```bash
tools/run-ppo.sh \
  --resume "$CLEAN_ROOM_RUNTIME/runs/ppo-100k/step-100000.pt" \
  --output "$CLEAN_ROOM_RUNTIME/runs/ppo-300k" \
  --total-steps 300000 --eval-every 20000 \
  --val-episodes 60 --final-episodes 200 --final-seed-start 400000 \
  --eval-envs 8 --warmup-steps 5000 \
  --peak-lr-multiplier 0.3 --end-lr-multiplier 0.1
```

`total-steps` is the cumulative training count, so this performs exactly 200,000
additional transitions. Evaluation transitions are separate. The existing launcher
binds UUIDs from `CLEAN_ROOM_PPO_GPUS` (or `CUDA_VISIBLE_DEVICES`, default GPU 0)
and launches one process per selected GPU. Set `CLEAN_ROOM_PPO_GPUS=4,5,6,7`
to reproduce the original allocation. Artifacts use `CLEAN_ROOM_RUNTIME`. Browser
rendering uses CPU SwiftShader.

## Controlled settings and state restoration

The original actor, critic, Adam moments, and Adam step counters are restored.
`resume-verification.json` records exact SHA-256 agreement of the optimizer tensors
before and after restoration, restored learning rates, model equality verification,
and the source transition/update counts. The source checkpoint is preserved.

The reward remains +1 for GT completion, -0.001 per action, and -0.01 extra for a
rejected action. The model and its four-frame input, PPO/GAE settings, seed 42,
training seeds and 128-action training limit are unchanged. There are still four
training environments per GPU and 2,000 transitions per PPO update. The continuation
has 100 updates, numbered 51–150 cumulatively.

The schedule explicitly starts from the saved rates, 11.8% of the original rates:
backbone 1.18e-6, action head 3.54e-6, value head 1.18e-5. Over the first 5,000
additional transitions it warms toward 30% of the original rates (3e-6, 9e-6,
3e-5), then decays toward 10% by 300k total transitions. Rates are sampled at the
start of each 2,000-transition update, so the 5k peak is discretized. Actual used
rates are written to every update's metrics. They are never silently restored to
the original high rates or decayed to zero.

The old checkpoint did not snapshot running browser episodes, rollout buffers or
per-rank RNG states. Those are restarted with seed 42; this is a weight/optimizer
continuation, not bit-for-bit continuation of uninterrupted browser trajectories.

## Ground-truth progress diagnostics

GT is read after each action for diagnostics, reward and stopping only. Neither
actor nor critic receives state, held flags, legal-action masks or progress fields.
The reward function is unchanged by the new counters. Each episode records:

- Whether a garment was ever successfully picked up, with first pickup step.
- Whether a garment was ever stored correctly, with first correct-storage step.
- Whether correct storage was followed by an accepted drawer close completing
  the task, with first completion step.
- Empty-handed drawer attempts and accepted interactions, both overall and before
  the first correct storage. The latter excludes the legitimate final close.

Aggregate metrics include pickup, correct-storage and completion-stage rates,
conditional storage given pickup, conditional completion given storage, and failure
counts for no pickup, pickup without correct storage, loss of previously correct
storage, and stored-but-not-closed outcomes. Empty-handed interactions are diagnostic:
preparing an empty drawer can be legitimate, so counts do not automatically imply
wasted behavior. They do not change the reward or terminate an episode early.

## Validation and final comparison

Before any continuation updates, the original 100k PPO checkpoint is evaluated on
**all 60 existing validation seeds**, with a 256-action cap. It is retained as a
candidate, so a worse continuation cannot displace it. Every 20k additional
transitions (120k, 140k, ..., 300k total), evaluate on the identical 60 seeds.
Select by completion, then correctly stored fraction, then lower rejected-action
fraction. Keep the earliest checkpoint on an exact tie. Stage counters explain
behavior but do not replace completion in the selection rule.

Evaluation uses eight browser environments per GPU for throughput; training still
uses four. No reward, model, camera geometry, action timing or episode limit changes
are introduced by this parallelism.

Once the 300k budget is complete, evaluate all three policies greedily on the same
**200 fresh seeds, 400000–400199**, with a 256-action limit:

1. Validation-selected continuation checkpoint (which may remain the original 100k
   checkpoint if continuation does not improve validation).
2. Frozen original 100k PPO checkpoint.
3. Frozen imitation checkpoint `$CLEAN_ROOM_RUNTIME/runs/vit-tiny/epoch-040.pt`.

Report completion with Wilson intervals, progress stages, rejection rates,
empty-handed pre-storage drawer interactions, steps per success and paired
win/loss counts. The final seeds do not inform checkpoint selection. They are
disjoint from training, validation, earlier final evaluations and smoke tests.
No automatic extension to 500k or recovery-data imitation is performed.

## Output

New artifacts are under `$CLEAN_ROOM_RUNTIME/runs/ppo-300k/`, including configuration, resume
verification, 100-update metrics, stage-annotated episode logs, complete 60-seed
validation records, compatible actor/critic checkpoints, selection evidence and
200-seed results for each of the three policies. `baseline-validation.json` in
this resumed run means the starting **100k PPO** policy, not the imitation policy.
Final trace tags are `final-ppo`, `final-ppo100k`, and `final-bc` respectively.

The implementation is in `python/clean_room_env/learning/ppo.py`, with restoration
and schedule helpers in `ppo_resume.py`, and diagnostic stage tracking in
`ppo_progress.py`. CPU unit tests and a short live four-GPU resume smoke test
validate state restoration, schedule boundaries, frame consistency, rewards,
termination/truncation and stage classification before the full run.
