# Controlled PPO continuation: results at 300k total transitions

The continuation is complete: **200,000 additional training transitions**, from
100k to **300k cumulative transitions**, on physical **GPUs 4–7 only**. Architecture,
rewards and camera-only observations were unchanged. Actor, critic, Adam moments
and step counters were restored and verified before training.

The validation-selected checkpoint is from **300,000
total training transitions**. On the same 200 fresh episodes it completed
**78/200 (39.0%)**, compared with the original
100k PPO policy's **51/200 (25.5%)** and
imitation's **43/200 (21.5%)**. The change versus
100k PPO is **+13.5 percentage points**.

This remains one RL training seed, one-garment tasks and the existing layout.
The 200-seed evaluation improves measurement precision for these trained policies;
it does not establish reproducibility across training seeds or layout generalization.

## Controlled continuation and checks

- Source: `runtime/runs/ppo-100k/step-100000.pt`; original checkpoint preserved.
- Exact restoration checked all 462 optimizer-state
  tensors across 154 parameters. Saved Adam step
  counters started at 977; SHA-256 signatures
  match before/after restoration. Actor and critic weights also match exactly.
- Saved backbone/action/value learning rates:
  `[1.1800000000000001e-06, 3.54e-06, 1.18e-05]`. Warmup over 5k additional transitions
  toward 30% of the original rates, then decay toward 10%, sampled per 2k update.
- Final Adam step counter: 4158, exactly the original
  977 plus 3181 logged continuation optimizer steps.
- First used rates: `[1.1800000000000001e-06, 3.54e-06, 1.18e-05]`.
- Last used rates: `[1.0205128205128204e-06, 3.061538461538461e-06, 1.0205128205128203e-05]`.
- 100 continuation updates, numbered 51–150; exactly 200,000 new transitions.
- Reward unchanged: +1 GT completion, -0.001/action, -0.01 extra/rejected action.
- Actor and critic still use only four robot-camera frames, stitched online.
- Same PPO/GAE coefficients, clipping, entropy bonus, seed 42 and 128-action
  training limit. Evaluation keeps the 256-action limit and greedy actions.
- Browser episodes/rollout buffers and RNG sequences were restarted because the
  old checkpoint did not snapshot them; this is optimizer/weight continuation,
  not bit-for-bit replay of uninterrupted trajectories.
- CPU suite: 23 tests passed; one opt-in integration test skipped. Live four-GPU
  resume smoke passed. All continuation losses/metrics are finite.
- Measured run duration, including simulator startup, full validation and all
  three final evaluations: **32.2 minutes**. Imports and
  GPU/model initialization before the run timer are excluded.

## Validation selection: all 60 seeds

The original 100k checkpoint was evaluated on the full 60 validation seeds before
updates and retained as a candidate. Each 20k continuation milestone used the same
60 seeds. Selection ranked completion, then correctly stored fraction, then lower
rejections; the earliest checkpoint wins a remaining tie. Progress-stage counters
were diagnostics and never changed the reward or selection rule.

| Total transitions | Completion | Ever picked up | Ever correctly stored | Rejected actions |
|---:|---:|---:|---:|---:|
| 100,000 | 16/60 (26.7%) | 28.3% | 26.7% | 4.4% |
| 120,000 | 14/60 (23.3%) | 26.7% | 23.3% | 5.1% |
| 140,000 | 22/60 (36.7%) | 38.3% | 36.7% | 7.1% |
| 160,000 | 17/60 (28.3%) | 28.3% | 28.3% | 4.9% |
| 180,000 | 18/60 (30.0%) | 38.3% | 30.0% | 7.0% |
| 200,000 | 20/60 (33.3%) | 36.7% | 33.3% | 9.6% |
| 220,000 | 16/60 (26.7%) | 30.0% | 26.7% | 7.9% |
| 240,000 | 16/60 (26.7%) | 30.0% | 26.7% | 19.5% |
| 260,000 | 22/60 (36.7%) | 40.0% | 36.7% | 9.1% |
| 280,000 | 22/60 (36.7%) | 38.3% | 36.7% | 11.9% |
| 300,000 | 25/60 (41.7%) | 45.0% | 41.7% | 11.6% |

## Paired final evaluation: 200 fresh environment seeds

All three frozen policies were evaluated on identical seeds 400000–400199, which
were excluded from training and validation and differ from all earlier final and
smoke evaluation seeds. Final results did not inform checkpoint selection.

| Metric | Imitation | PPO 100k | Selected continuation |
|---|---:|---:|---:|
| Completion | 43/200 (21.5%) | 51/200 (25.5%) | 78/200 (39.0%) |
| Completion 95% Wilson interval | 16.4%–27.7% | 20.0%–32.0% | 32.5%–45.9% |
| Ever picked up | 22.0% | 26.0% | 40.0% |
| Ever correctly stored | 21.5% | 25.5% | 39.0% |
| Closed after correct storage | 21.5% | 25.5% | 39.0% |
| Correctly stored at episode end | 21.5% | 25.5% | 39.0% |
| Rejected actions | 85.7% | 4.8% | 12.3% |
| Empty-handed pre-storage drawer attempts / episode | 173.21 | 4.28 | 1.84 |
| Accepted empty-handed pre-storage drawer actions / episode | 1.15 | 1.44 | 0.13 |
| Steps per successful episode | 16.2 | 22.4 | 28.5 |

Steps per success compare potentially different subsets of successful seeds.
Empty-handed pre-storage drawer counts are diagnostic; preparing an empty drawer
can be legitimate. The normal final close after storage is excluded from these
pre-storage counts. Accepted interactions are separated from rejected attempts.

| Failure stage | Imitation | PPO 100k | Selected continuation |
|---|---:|---:|---:|
| Never picked up | 156 | 148 | 120 |
| Picked up, never correctly stored | 1 | 1 | 2 |
| Correct storage later lost | 0 | 0 | 0 |
| Stored correctly, not closed | 0 | 0 | 0 |

## Paired uncertainty and interpretation

Compared with 100k PPO, continuation alone succeeded on **49** seeds; 100k PPO alone succeeded on **22**. The paired completion difference is +13.5 percentage points; a seed-bootstrap 95% interval is [+5.5, +21.5] points.

Compared with imitation, continuation alone succeeded on **46** seeds; imitation alone succeeded on **11**. The paired completion difference is +17.5 percentage points; a seed-bootstrap 95% interval is [+10.5, +24.5] points.

Intervals reflect variation across the evaluated scene seeds, conditional on
these trained policies. They do not account for training-seed variation. Completion
and the pickup/storage stages should guide interpretation; a reduction in rejected
actions alone does not establish useful task progress. The persistent four-frame
observability limitation has not been removed. No DAgger, new reward shaping,
architecture changes, or automatic extension to 500k was introduced in this run.

## Artifacts

- [Machine-readable summary](../../../runtime/runs/ppo-300k/summary.json)
- [Three-policy final results](../../../runtime/runs/ppo-300k/results.json)
- [Selected checkpoint](../../../runtime/runs/ppo-300k/best.pt)
- [Final 300k checkpoint](../../../runtime/runs/ppo-300k/step-300000.pt)
- [Resume verification](../../../runtime/runs/ppo-300k/resume-verification.json)
- [Final optimizer continuity audit](../../../runtime/runs/ppo-300k/optimizer-final-verification.json)
- [Run configuration](../../../runtime/runs/ppo-300k/config.json)
- [Selection evidence](../../../runtime/runs/ppo-300k/selection.json)
- [Training metrics](../../../runtime/runs/ppo-300k/metrics.jsonl)
- [Starting 100k validation](../../../runtime/runs/ppo-300k/baseline-validation.json)
- [Run log](../../../runtime/logs/ppo-300k.log)
- [Implementation and rerun instructions](../exp/ppo-continuation.md)
- [Success video, seed 400012](../../../runtime/runs/ppo-300k/final-ppo-success-seed-400012.mp4)
- [Failure video, seed 400000](../../../runtime/runs/ppo-300k/final-ppo-failure-seed-400000.mp4)
- [Success video, seed 400009](../../../runtime/runs/ppo-300k/final-ppo-success-seed-400009.mp4)
- [Failure video, seed 400001](../../../runtime/runs/ppo-300k/final-ppo-failure-seed-400001.mp4)
- [Success video, seed 400030](../../../runtime/runs/ppo-300k/final-ppo-success-seed-400030.mp4)
- [Failure video, seed 400002](../../../runtime/runs/ppo-300k/final-ppo-failure-seed-400002.mp4)
- [Success video, seed 400019](../../../runtime/runs/ppo-300k/final-ppo-success-seed-400019.mp4)
- [Failure video, seed 400003](../../../runtime/runs/ppo-300k/final-ppo-failure-seed-400003.mp4)

All created data, caches, temporary files, logs, checkpoints and videos remain
inside `the experiment workspace`. Compute stayed on this machine and
CUDA was restricted to the UUIDs of physical GPUs 4–7.
