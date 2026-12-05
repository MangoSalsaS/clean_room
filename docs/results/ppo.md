# PPO fine-tuning results

The initial **100,000-training-transition PPO run is complete**. It used only
physical GPUs **4–7** on this machine. The camera-only policy received simulator
GT rewards and completion signals; there were no reward-model or VLM calls.

The selected PPO checkpoint improved the frozen imitation baseline on the same
30 fresh environment seeds: **11/30 (36.7%)**
versus **7/30 (23.3%)**, a change of
**+13.3 percentage points**. This is a single training run with a small
final evaluation sample; uncertainty and paired outcomes are reported below.

## Experiment

- Initial actor: `runtime/runs/vit-tiny/epoch-040.pt`, a pretrained ViT-Tiny
  imitation policy with 5,538,445 parameters and 13 actions.
- Added critic: 193 parameters, using the same image features.
- Observation: four robot-camera frames, stitched online into a 256×256 2×2 RGB
  image. No coordinates, carrying flags, GT state, legal-action masks, or memory
  beyond those images enter either head.
- Reward: +1 on GT completion, -0.001 per action, -0.01 extra for a rejected action.
- GT success: every garment correctly stored, nothing held, all drawers closed.
- Training: one garment, 240 fixed training seeds sampled with replacement;
  128-action episode limit, success terminates immediately, invalid actions count.
- Timeouts bootstrap from the final image; GAE does not cross reset boundaries.
- 16 parallel training environments, 2,000 transitions/update, 50 updates.
- PPO-Clip/GAE, four update epochs with KL early stopping at 0.02, entropy bonus
  0.01, backbone/action/value learning rates 1e-5 / 3e-5 / 1e-4 with linear decay.
- Measured run duration including simulator startup, validation and final testing:
  10.85 minutes; excludes initial imports and GPU initialization.
- No automatic extension to 500,000 transitions was performed.

## Validation and checkpoint selection

Every 10,000 training transitions, greedy evaluation used the same 12 validation
seeds with a 256-action limit. The frozen BC baseline completed 2/12. Selection
used completion, then correctly stored fraction, then lower rejection fraction;
earlier checkpoints win exact ties. The selected checkpoint is from
**100,000 training transitions**. Fresh final outcomes
were not used for checkpoint selection.

| Training transitions | Validation completion | Validation rejected actions | Training policy entropy |
|---:|---:|---:|---:|
| 10,000 | 2/12 (16.7%) | 64.5% | 0.421 |
| 20,000 | 3/12 (25.0%) | 52.3% | 0.488 |
| 30,000 | 2/12 (16.7%) | 2.5% | 0.541 |
| 40,000 | 1/12 (8.3%) | 54.2% | 0.460 |
| 50,000 | 2/12 (16.7%) | 21.7% | 0.438 |
| 60,000 | 0/12 (0.0%) | 12.1% | 0.405 |
| 70,000 | 3/12 (25.0%) | 8.1% | 0.492 |
| 80,000 | 4/12 (33.3%) | 4.3% | 0.383 |
| 90,000 | 4/12 (33.3%) | 7.0% | 0.422 |
| 100,000 | 5/12 (41.7%) | 1.4% | 0.445 |

## Paired fresh-environment evaluation

Both policies were evaluated greedily on seeds 300000–300029, one garment per
episode, with an identical 256-action limit and preprocessing. These seeds are
disjoint from training, validation, the PPO smoke run, and the earlier imitation
experiment's final seeds. There is no offline test image dataset.

| Metric | Frozen imitation | Selected PPO |
|---|---:|---:|
| Completion | 7/30 (23.3%) | 11/30 (36.7%) |
| Completion 95% Wilson interval | 11.8%–40.9% | 21.9%–54.5% |
| Correctly stored garments | 23.3% | 36.7% |
| Rejected actions | 82.7% | 8.8% |
| Steps per successful episode | 12.6 | 25.1 |

Paired outcomes: PPO alone succeeded on **6** seeds; BC alone succeeded on
**2** seeds. Rejected PPO actions by reason: `{'nothing_to_pick_up': 147, 'not_carrying': 29, 'drawer_already_open': 37, 'out_of_bounds': 236, 'not_at_dresser': 1, 'no_drawer_open': 4}`.

The 1,007 completed stochastic training episodes include
282 successes. These training outcomes are not
interchangeable with the greedy held-out completion metric; partially completed
episodes at the budget boundary are excluded from episode summaries.

## Checks and limitations

- 15 Python unit tests passed, including reward/termination boundaries, timeout
  bootstrapping, GAE across resets, identical preprocessing and actor preservation.
- Four-GPU live smoke test passed: updates, checkpoints and GT evaluation.
- Exactly 100,000 training transitions; all 50 update metrics are finite.
- Fixed train/validation/final seeds are disjoint, and checkpoint selection matches
  the recorded validation ranking.
- GPU UUID restriction enforces physical devices 4–7; periodic utilization records
  are saved in `runtime/logs/ppo-gpu-audit.csv`.
- This experiment retains one garment, a fixed room layout, four-frame memory and
  one training seed. The prior observability limitation remains. It does not
  establish full-room or layout generalization.

## Artifacts

- [Run configuration](../../../runtime/runs/ppo-100k/config.json)
- [Machine-readable summary](../../../runtime/runs/ppo-100k/summary.json)
- [Final paired results](../../../runtime/runs/ppo-100k/results.json)
- [Selected PPO checkpoint](../../../runtime/runs/ppo-100k/best.pt)
- [Validation selection](../../../runtime/runs/ppo-100k/selection.json)
- [Training metrics](../../../runtime/runs/ppo-100k/metrics.jsonl)
- [Run log](../../../runtime/logs/ppo-100k.log)
- [Implementation and rerun instructions](../exp/ppo.md)
- [Success video, seed 300008](../../../runtime/runs/ppo-100k/final-ppo-success-seed-300008.mp4)
- [Failure video, seed 300000](../../../runtime/runs/ppo-100k/final-ppo-failure-seed-300000.mp4)
- [Success video, seed 300005](../../../runtime/runs/ppo-100k/final-ppo-success-seed-300005.mp4)
- [Failure video, seed 300001](../../../runtime/runs/ppo-100k/final-ppo-failure-seed-300001.mp4)
- [Success video, seed 300002](../../../runtime/runs/ppo-100k/final-ppo-success-seed-300002.mp4)
- [Failure video, seed 300006](../../../runtime/runs/ppo-100k/final-ppo-failure-seed-300006.mp4)
- [Success video, seed 300011](../../../runtime/runs/ppo-100k/final-ppo-success-seed-300011.mp4)
- [Failure video, seed 300003](../../../runtime/runs/ppo-100k/final-ppo-failure-seed-300003.mp4)

All generated data, caches, temporary files, checkpoints and videos remain under
`the experiment workspace`. The original imitation dataset and checkpoints
were preserved. Compute stayed on this machine, on GPUs 4–7 only.
