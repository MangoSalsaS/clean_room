# ViT + DAgger: one training seed

The selected DAgger policy improves completion on the shared final scenes in this single training run.

| Policy | Original-expert validation action accuracy | Final completion | Completion 95% Wilson CI | Rejected actions |
|---|---:|---:|---:|---:|
| Original imitation | 93.76% | 43/200 (21.5%) | 16.4%–27.7% | 85.7% |
| Validation-selected DAgger | 90.02% | 166/200 (83.0%) | 77.2%–87.6% | 1.1% |

The DAgger-minus-imitation difference is +61.5 percentage points; paired episode-bootstrap 95% interval [+54.0, +69.0] points. DAgger-only successes: 129; imitation-only successes: 6; exact McNemar p=3.615e-31.

Selected DAgger round: **3** (round 0 denotes the frozen initial policy). [Selected checkpoint](../../../runtime/runs/dagger-seed42/round-03/policy.pt).

The selected checkpoint has seen 15,000 additional query labels and 3,000 optimizer updates. The full four-round experiment collected 20,000 labels and performed 4,000 updates; later candidates may be rejected by validation.

## Protocol

One optimizer run, training seed 42, starting from `runtime/runs/vit-tiny/epoch-040.pt`. The original 5,538,445-parameter ViT, 13-action head, four consecutive robot-camera frames stitched into a 256×256 image, one-garment task, and simulator are unchanged. Only physical GPUs 0–3 are used. PPO on GPUs 4–7 is a separate job.

Four collection/retraining rounds use expert execution probabilities 80%, 50%, 20%, and 0%. Each round queries the expert on 5,000 visited states, including student-controlled states, for 20,000 additional training labels. Failed/rejected/partial-episode states are retained. The model receives only the actual four camera frames, with reset padding and no hidden state or legal-action mask.

The teacher gates loose-target selection on camera visibility in the last four frames, looks before moving, uses a central dresser inspection pose, and probes occluded drawer contents to make the held item visible. Hidden garment locations do not select search targets or directions. The teacher can use simulator state for supervision. Search phase and rejected interactions can still be ambiguous with four-frame observations; exact student-input conflicts are audited below.

AdamW LR 3e-5, weight decay 0.01, batch 128, bfloat16, gradient clipping 1.0; 1,000 updates per round, 4,000 total. Each batch contains 50% original and 50% aggregated recovery histories. Both pools sample unique histories uniformly; contradictory expert labels are retained as empirical soft targets. The model and optimizer continue across rounds.

All 60 original validation scenes select among the initial model and the four round checkpoints by completion, correct fraction, lower rejection fraction, then earlier checkpoint. Final evaluation uses 200 shared scenes, seeds **400000–400199**, with deterministic student-only actions and a 256-action limit. The final scenes are shared with the planned longer PPO run and are never used for DAgger collection, selection, or tuning.

## Validation across rounds

| Candidate | Completion on 60 scenes | Rejected actions |
|---|---:|---:|
| Initial | 13/60 (21.7%) | 84.2% |
| Round 1 | 33/60 (55.0%) | 29.1% |
| Round 2 | 31/60 (51.7%) | 28.4% |
| Round 3 | 46/60 (76.7%) | 0.3% |
| Round 4 | 37/60 (61.7%) | 0.5% |

## Label and recovery audit

| Pool | Query labels | Unique four-frame histories | Conflicting histories | Minimum errors from exact conflicts |
|---|---:|---:|---:|---:|
| original | 3843 | 2778 | 29 | 181 |
| new | 20000 | 9114 | 206 | 701 |
| combined | 23843 | 11517 | 521 | 1384 |

The final teacher completed 12/16 training-only smoke scenes. Its 1407 smoke queries are additional diagnostics and are not included in the 20,000 training-label budget. Dedicated carrying/wrong-open-drawer, retrieving an item from an open wrong drawer, and post-storage closure checks passed. Earlier teacher-development preflights are archived separately and performed no optimizer updates. The teacher is not a complete recovery oracle; search and inspection can still fail within the fixed limit.

Seven targeted tests passed: retained failed/rejected labels, exact image preprocessing/history equivalence, conflicting-label targets, episode history behavior, seed-paired statistics, bitwise equivalence of cached camera preprocessing through repeated views/reset, and preservation of every original validation batch during parallel evaluation. Training rejects nonfinite losses/gradients. Per-round audits preserve representative conflict examples and teacher-reason diagnostics.

## Final behavior stages

| Policy | Ever picked up | Ever stored correctly | Closed after storage | Steps per successful episode |
|---|---:|---:|---:|---:|
| Original imitation | 22.0% | 21.5% | 21.5% | 16.2 |
| Selected DAgger | 85.0% | 83.0% | 83.0% | 39.4 |

## Comparison with the separately completed PPO run

| Policy | Success on the same 200 scenes |
|---|---:|
| Original imitation (this evaluator) | 21.5% |
| DAgger, selected round 3 | 83.0% |
| PPO at 100k transitions | 25.5% |
| Longer PPO, selected at 300,000 transitions | 39.0% |

DAgger minus the selected longer-PPO policy: +44.0 percentage points, paired episode-bootstrap 95% interval [+35.5, +52.5] points. The independent PPO job trained through 300,000 cumulative transitions. Its frozen-imitation success outcomes differ from this evaluator on 0 of 200 seeds; both use the same scene seeds and action limit, with different batch grouping. No PPO results enter DAgger selection.

[PPO source results](../../../runtime/runs/ppo-300k/results.json) and [paired comparison details](../../../runtime/runs/dagger-seed42/ppo-comparison.json).

## Interpretation limits

This is one training seed, with no matched-label ordinary-demonstration control and no continued-imitation-only optimization control. It compares practical configured controllers; it cannot isolate recovery-state coverage from extra labels, the changed teacher convention, resampling, or additional optimization. The four-frame observability limitation remains. Original-expert action accuracy is diagnostic because the new teacher intentionally adds looking/inspection actions.

PPO uses a different supervision and environment-interaction budget. Its shared-scene comparison is secondary and does not enter DAgger selection; it compares practical outcomes rather than isolating the causal effect of the learning method.

## Artifacts

- [Complete results and paired comparison](../../../runtime/runs/dagger-seed42/results.json)
- [Configuration and fixed scene lists](../../../runtime/runs/dagger-seed42/config.json)
- [Validation selection evidence](../../../runtime/runs/dagger-seed42/selection.json)
- [Final label ambiguity audit](../../../runtime/runs/dagger-seed42/round-04/ambiguity.json)
- [Representative round-1 conflicting input](../../../runtime/runs/dagger-seed42/round-01/audit-examples/conflict-0.png)
- [Teacher recovery checks](../../../runtime/runs/dagger-seed42/teacher-recovery-cases.json)
- [Training log](../../../runtime/logs/dagger-seed42.log)
- [Rerun instructions](../exp/dagger.md)
- Round directories contain labels, teacher diagnostics, collection outcomes, training metrics, and actor/optimizer/RNG checkpoints. Final shard directories contain scored action traces and representative success/failure MP4s.

- [dagger: representative success video](../../../runtime/runs/dagger-seed42/final/dagger/shard-0/success-seed-400007.mp4)
- [dagger: representative failure video](../../../runtime/runs/dagger-seed42/final/dagger/shard-0/failure-seed-400000.mp4)
- [imitation: representative success video](../../../runtime/runs/dagger-seed42/final/imitation/shard-0/success-seed-400009.mp4)
- [imitation: representative failure video](../../../runtime/runs/dagger-seed42/final/imitation/shard-0/failure-seed-400000.mp4)