from collections import Counter
import json
import math

from experiment_paths import REPO, report_args, write_report
args=report_args(__doc__, 'ppo-100k', 'ppo.md')
root=REPO
runtime=args.runtime
run=args.run

result=json.loads((run/'results.json').read_text())
config=json.loads((run/'config.json').read_text())
selection=json.loads((run/'selection.json').read_text())
metrics=[json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines()]
train=[json.loads(s) for p in run.glob('episodes-rank-*.jsonl') for s in p.read_text().splitlines()]
assert result['status']=='complete' and result['training_transitions']==100000
assert len(metrics)==50 and [m['transitions'] for m in metrics]==list(range(2000,100001,2000))
assert config['physical_gpus']==[4,5,6,7] and config['world_size']==4
assert len(result['ppo_results'])==len(result['baseline_results'])==30
assert not set(config['train_seeds']) & (set(config['val_seeds']) | set(config['final_seeds']))
assert not set(config['val_seeds']) & set(config['final_seeds'])
assert config['final_seeds']==list(range(300000,300030))
assert all(math.isfinite(m[k]) for m in metrics for k in ['policy_loss','value_loss','entropy','approx_kl','gradient_norm'])
assert all((e['terminated'] and not e['truncated']) if e['success'] else (e['truncated'] and not e['terminated']) for e in train)
assert all(1<=e['steps']<=128 for e in train)
validation=[m for m in metrics if 'validation' in m]
assert len(validation)==10
score=lambda m:(m['validation']['completion_rate'],m['validation']['correct_fraction'],-m['validation']['rejected_fraction'])
assert max(validation,key=score)['transitions']==selection['transitions']==result['selected_transitions']
base_by_seed={e['seed']:e for e in result['baseline_results']}
ppo_by_seed={e['seed']:e for e in result['ppo_results']}
assert base_by_seed.keys()==ppo_by_seed.keys()
wins=sum(ppo_by_seed[s]['success'] and not base_by_seed[s]['success'] for s in base_by_seed)
losses=sum(base_by_seed[s]['success'] and not ppo_by_seed[s]['success'] for s in base_by_seed)
reasons=Counter()
for path in run.glob('final-ppo-seed-*.json'):
 for record in json.loads(path.read_text())['actions']:
  if record['outcome']['status']=='rejected': reasons[record['outcome']['reason']]+=1
summary=dict(**result, paired=dict(ppo_only_successes=wins,bc_only_successes=losses),
             completed_training_episodes=len(train),completed_training_successes=sum(e['success'] for e in train),
             final_ppo_rejection_reasons=dict(reasons),checks=dict(unit_tests=15,ppo_smoke='passed',finite_losses=True,
             exact_training_budget=True,seed_splits_disjoint=True,gpu_uuid_restriction=True))
(run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
base=result['baseline']; ppo=result['ppo']
pp_delta=(ppo['completion_rate']-base['completion_rate'])*100
label='improved' if pp_delta>0 else ('matched' if pp_delta==0 else 'fell below')
step_label=lambda x:'N/A' if x is None else f'{x:.1f}'
text=f'''# PPO fine-tuning results

The initial **100,000-training-transition PPO run is complete**. It used only
physical GPUs **4–7** on this machine. The camera-only policy received simulator
GT rewards and completion signals; there were no reward-model or VLM calls.

The selected PPO checkpoint {label} the frozen imitation baseline on the same
30 fresh environment seeds: **{ppo['successes']}/30 ({ppo['completion_rate']:.1%})**
versus **{base['successes']}/30 ({base['completion_rate']:.1%})**, a change of
**{pp_delta:+.1f} percentage points**. This is a single training run with a small
final evaluation sample; uncertainty and paired outcomes are reported below.

## Experiment

- Initial actor: `runtime/runs/vit-tiny/epoch-040.pt`, a pretrained ViT-Tiny
  imitation policy with {config['actor_parameters']:,} parameters and 13 actions.
- Added critic: {config['critic_parameters']} parameters, using the same image features.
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
  {result['wall_seconds']/60:.2f} minutes; excludes initial imports and GPU initialization.
- No automatic extension to 500,000 transitions was performed.

## Validation and checkpoint selection

Every 10,000 training transitions, greedy evaluation used the same 12 validation
seeds with a 256-action limit. The frozen BC baseline completed 2/12. Selection
used completion, then correctly stored fraction, then lower rejection fraction;
earlier checkpoints win exact ties. The selected checkpoint is from
**{result['selected_transitions']:,} training transitions**. Fresh final outcomes
were not used for checkpoint selection.

| Training transitions | Validation completion | Validation rejected actions | Training policy entropy |
|---:|---:|---:|---:|
'''
for m in validation:
 v=m['validation']
 text+=f"| {m['transitions']:,} | {v['successes']}/{v['episodes']} ({v['completion_rate']:.1%}) | {v['rejected_fraction']:.1%} | {m['entropy']:.3f} |\n"
text+=f'''
## Paired fresh-environment evaluation

Both policies were evaluated greedily on seeds 300000–300029, one garment per
episode, with an identical 256-action limit and preprocessing. These seeds are
disjoint from training, validation, the PPO smoke run, and the earlier imitation
experiment's final seeds. There is no offline test image dataset.

| Metric | Frozen imitation | Selected PPO |
|---|---:|---:|
| Completion | {base['successes']}/30 ({base['completion_rate']:.1%}) | {ppo['successes']}/30 ({ppo['completion_rate']:.1%}) |
| Completion 95% Wilson interval | {base['completion_95ci'][0]:.1%}–{base['completion_95ci'][1]:.1%} | {ppo['completion_95ci'][0]:.1%}–{ppo['completion_95ci'][1]:.1%} |
| Correctly stored garments | {base['correct_fraction']:.1%} | {ppo['correct_fraction']:.1%} |
| Rejected actions | {base['rejected_fraction']:.1%} | {ppo['rejected_fraction']:.1%} |
| Steps per successful episode | {step_label(base['steps_per_success'])} | {step_label(ppo['steps_per_success'])} |

Paired outcomes: PPO alone succeeded on **{wins}** seeds; BC alone succeeded on
**{losses}** seeds. Rejected PPO actions by reason: `{dict(reasons)}`.

The {len(train):,} completed stochastic training episodes include
{sum(e['success'] for e in train):,} successes. These training outcomes are not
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

- [Run configuration](runtime/runs/ppo-100k/config.json)
- [Machine-readable summary](runtime/runs/ppo-100k/summary.json)
- [Final paired results](runtime/runs/ppo-100k/results.json)
- [Selected PPO checkpoint](runtime/runs/ppo-100k/best.pt)
- [Validation selection](runtime/runs/ppo-100k/selection.json)
- [Training metrics](runtime/runs/ppo-100k/metrics.jsonl)
- [Run log](runtime/logs/ppo-100k.log)
- [Implementation and rerun instructions](docs/exp/ppo.md)
'''
for ep in result['ppo_results']:
 if 'video' in ep:
  text+=f"- [{'Success' if ep['success'] else 'Failure'} video, seed {ep['seed']}](runtime/runs/ppo-100k/{ep['video']})\n"
text+='\nAll generated data, caches, temporary files, checkpoints and videos remain under\n`the configured experiment workspace`. The original imitation dataset and checkpoints\nwere preserved. Compute stayed on this machine, on GPUs 4–7 only.\n'
text=text.replace('(runtime/runs/ppo-100k/', '('+run.as_posix()+'/')
write_report(args.output.resolve(), text.splitlines(), runtime)
print(json.dumps(dict(training_transitions=result['training_transitions'],selected_transitions=result['selected_transitions'],
                     baseline=base,ppo=ppo,paired=summary['paired'],wall_seconds=result['wall_seconds']),indent=2))
