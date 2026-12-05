from collections import Counter
import json
import math
import numpy as np

from experiment_paths import REPO, report_args, write_report
args=report_args(__doc__, 'ppo-300k', 'ppo-continuation.md')
root=REPO
runtime=args.runtime
run=args.run

def read(name): return json.loads((run/name).read_text())
result=read('results.json')
config=read('config.json')
resume=read('resume-verification.json')
selection=read('selection.json')
optimizer_final=read('optimizer-final-verification.json')
starting=read('baseline-validation.json')
metrics=[json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines()]
assert result['status']=='complete' and result['training_transitions']==300000
assert result['start_transitions']==100000 and result['additional_training_transitions']==200000
assert resume['verified'] and resume['actor_critic_verified'] and resume['expected']==resume['restored']
assert resume['source_transitions']==100000 and resume['restored']['min_step']==977
assert optimizer_final['verified'] and optimizer_final['final_adam_step']==977+sum(m['optimizer_steps'] for m in metrics)
assert config['physical_gpus']==[4,5,6,7] and config['world_size']==4
assert config['rewards']==dict(completion=1.,step=-.001,rejected=-.01)
assert config['max_steps']==128 and config['eval_max_steps']==256
assert len(config['val_seeds'])==60 and config['final_seeds']==list(range(400000,400200))
assert not set(config['train_seeds']) & (set(config['val_seeds']) | set(config['final_seeds']))
assert not set(config['val_seeds']) & set(config['final_seeds'])
assert len(metrics)==100 and [m['transitions'] for m in metrics]==list(range(102000,300001,2000))
assert [m['update'] for m in metrics]==list(range(51,151))
assert metrics[0]['learning_rates']==resume['restored_learning_rates']
assert all(math.isfinite(m[k]) for m in metrics for k in ['policy_loss','value_loss','entropy','approx_kl','gradient_norm'])
validation=[m for m in metrics if 'validation' in m]
assert len(validation)==10 and all(m['validation']['episodes']==60 for m in validation)
candidates=[dict(transitions=100000,validation=starting['validation'])]+validation
score=lambda m:(m['validation']['completion_rate'],m['validation']['correct_fraction'],-m['validation']['rejected_fraction'])
assert max(candidates,key=score)['transitions']==selection['transitions']==result['selected_transitions']
policies={'Imitation':('baseline','baseline_results'),'PPO 100k':('previous_ppo','previous_ppo_results'),
          'Selected continuation':('ppo','ppo_results')}
for name,(key,details) in policies.items():
    eps=result[details]
    assert len(eps)==200 and len({e['seed'] for e in eps})==200
    assert {e['seed'] for e in eps}==set(range(400000,400200))
    assert sum(e['success'] for e in eps)==result[key]['successes']
    assert all(e['ever_picked_up'] or not e['ever_correctly_stored'] for e in eps)
    assert all(not e['success'] or e['closed_after_storage'] for e in eps)
    assert sum(result[key]['failure_stages'].values())==200-result[key]['successes']

def paired(reference):
    first={e['seed']:e for e in result['ppo_results']}
    second={e['seed']:e for e in result[reference]}
    diff=np.array([int(first[s]['success'])-int(second[s]['success']) for s in sorted(first)])
    rng=np.random.default_rng(1729)
    boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
    wins=int((diff==1).sum()); losses=int((diff==-1).sum())
    n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return dict(continuation_only_successes=wins,reference_only_successes=losses,
                completion_difference=float(diff.mean()),seed_bootstrap_95ci=np.percentile(boot,[2.5,97.5]).tolist(),
                exact_paired_binary_pvalue=p)
comparisons=dict(vs_100k=paired('previous_ppo_results'),vs_imitation=paired('baseline_results'))
train=[json.loads(s) for p in run.glob('episodes-rank-*.jsonl') for s in p.read_text().splitlines()]
assert all(1<=e['steps']<=128 for e in train)
assert all((e['terminated'] and not e['truncated']) if e['success'] else (e['truncated'] and not e['terminated']) for e in train)
reasons=Counter()
for path in run.glob('final-ppo-seed-*.json'):
 for record in json.loads(path.read_text())['actions']:
  if record['outcome']['status']=='rejected': reasons[record['outcome']['reason']]+=1
summary=dict(**result, paired=comparisons, resume_verification=resume, optimizer_final_verification=optimizer_final,
             starting_validation=starting['validation'],completed_training_episodes=len(train),
             final_ppo_rejection_reasons=dict(reasons),
             checks=dict(cpu_tests=23,resume_smoke='passed',exact_training_budget=True,
                         optimizer_and_model_restore_verified=True,finite_metrics=True,seed_splits_disjoint=True))
(run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
labels=list(policies)
measures=[result[policies[name][0]] for name in labels]
ext=result['ppo']; old=result['previous_ppo']; bc=result['baseline']
delta=(ext['completion_rate']-old['completion_rate'])*100
text=f'''# Controlled PPO continuation: results at 300k total transitions

The continuation is complete: **200,000 additional training transitions**, from
100k to **300k cumulative transitions**, on physical **GPUs 4–7 only**. Architecture,
rewards and camera-only observations were unchanged. Actor, critic, Adam moments
and step counters were restored and verified before training.

The validation-selected checkpoint is from **{result['selected_transitions']:,}
total training transitions**. On the same 200 fresh episodes it completed
**{ext['successes']}/200 ({ext['completion_rate']:.1%})**, compared with the original
100k PPO policy's **{old['successes']}/200 ({old['completion_rate']:.1%})** and
imitation's **{bc['successes']}/200 ({bc['completion_rate']:.1%})**. The change versus
100k PPO is **{delta:+.1f} percentage points**.

This remains one RL training seed, one-garment tasks and the existing layout.
The 200-seed evaluation improves measurement precision for these trained policies;
it does not establish reproducibility across training seeds or layout generalization.

## Controlled continuation and checks

- Source: `runtime/runs/ppo-100k/step-100000.pt`; original checkpoint preserved.
- Exact restoration checked all {resume['restored']['tensors']} optimizer-state
  tensors across {resume['restored']['parameters']} parameters. Saved Adam step
  counters started at {resume['restored']['min_step']:.0f}; SHA-256 signatures
  match before/after restoration. Actor and critic weights also match exactly.
- Saved backbone/action/value learning rates:
  `{resume['restored_learning_rates']}`. Warmup over 5k additional transitions
  toward 30% of the original rates, then decay toward 10%, sampled per 2k update.
- Final Adam step counter: {optimizer_final['final_adam_step']}, exactly the original
  977 plus {optimizer_final['additional_optimizer_steps']} logged continuation optimizer steps.
- First used rates: `{metrics[0]['learning_rates']}`.
- Last used rates: `{metrics[-1]['learning_rates']}`.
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
  three final evaluations: **{result['wall_seconds']/60:.1f} minutes**. Imports and
  GPU/model initialization before the run timer are excluded.

## Validation selection: all 60 seeds

The original 100k checkpoint was evaluated on the full 60 validation seeds before
updates and retained as a candidate. Each 20k continuation milestone used the same
60 seeds. Selection ranked completion, then correctly stored fraction, then lower
rejections; the earliest checkpoint wins a remaining tie. Progress-stage counters
were diagnostics and never changed the reward or selection rule.

| Total transitions | Completion | Ever picked up | Ever correctly stored | Rejected actions |
|---:|---:|---:|---:|---:|
'''
for m in candidates:
    v=m['validation']
    text+=f"| {m['transitions']:,} | {v['successes']}/60 ({v['completion_rate']:.1%}) | {v['pickup_rate']:.1%} | {v['ever_correctly_stored_rate']:.1%} | {v['rejected_fraction']:.1%} |\n"
text+='''
## Paired final evaluation: 200 fresh environment seeds

All three frozen policies were evaluated on identical seeds 400000–400199, which
were excluded from training and validation and differ from all earlier final and
smoke evaluation seeds. Final results did not inform checkpoint selection.

| Metric | Imitation | PPO 100k | Selected continuation |
|---|---:|---:|---:|
'''
text+='| Completion | '+' | '.join(f"{m['successes']}/200 ({m['completion_rate']:.1%})" for m in measures)+' |\n'
text+='| Completion 95% Wilson interval | '+' | '.join(f"{m['completion_95ci'][0]:.1%}–{m['completion_95ci'][1]:.1%}" for m in measures)+' |\n'
for title,key in [('Ever picked up','pickup_rate'),('Ever correctly stored','ever_correctly_stored_rate'),
                  ('Closed after correct storage','closed_after_storage_rate'),('Correctly stored at episode end','correct_fraction'),
                  ('Rejected actions','rejected_fraction')]:
    text+='| '+title+' | '+' | '.join(f"{m[key]:.1%}" for m in measures)+' |\n'
text+='| Empty-handed pre-storage drawer attempts / episode | '+' | '.join(f"{m['empty_handed_before_storage_attempts']/200:.2f}" for m in measures)+' |\n'
text+='| Accepted empty-handed pre-storage drawer actions / episode | '+' | '.join(f"{m['empty_handed_before_storage_accepted']/200:.2f}" for m in measures)+' |\n'
text+='| Steps per successful episode | '+' | '.join('N/A' if m['steps_per_success'] is None else f"{m['steps_per_success']:.1f}" for m in measures)+' |\n'
text+='''
Steps per success compare potentially different subsets of successful seeds.
Empty-handed pre-storage drawer counts are diagnostic; preparing an empty drawer
can be legitimate. The normal final close after storage is excluded from these
pre-storage counts. Accepted interactions are separated from rejected attempts.

| Failure stage | Imitation | PPO 100k | Selected continuation |
|---|---:|---:|---:|
'''
for title,key in [('Never picked up','never_picked_up'),('Picked up, never correctly stored','picked_up_no_correct_storage'),
                  ('Correct storage later lost','storage_regressed'),('Stored correctly, not closed','stored_not_closed')]:
    text+='| '+title+' | '+' | '.join(str(m['failure_stages'][key]) for m in measures)+' |\n'
text+='\n## Paired uncertainty and interpretation\n\n'
for title,key in [('100k PPO','vs_100k'),('imitation','vs_imitation')]:
    p=comparisons[key]
    text+=f"Compared with {title}, continuation alone succeeded on **{p['continuation_only_successes']}** seeds; {title} alone succeeded on **{p['reference_only_successes']}**. The paired completion difference is {p['completion_difference']*100:+.1f} percentage points; a seed-bootstrap 95% interval is [{p['seed_bootstrap_95ci'][0]*100:+.1f}, {p['seed_bootstrap_95ci'][1]*100:+.1f}] points.\n\n"
text+='''Intervals reflect variation across the evaluated scene seeds, conditional on
these trained policies. They do not account for training-seed variation. Completion
and the pickup/storage stages should guide interpretation; a reduction in rejected
actions alone does not establish useful task progress. The persistent four-frame
observability limitation has not been removed. No DAgger, new reward shaping,
architecture changes, or automatic extension to 500k was introduced in this run.

## Artifacts

- [Machine-readable summary](runtime/runs/ppo-300k/summary.json)
- [Three-policy final results](runtime/runs/ppo-300k/results.json)
- [Selected checkpoint](runtime/runs/ppo-300k/best.pt)
- [Final 300k checkpoint](runtime/runs/ppo-300k/step-300000.pt)
- [Resume verification](runtime/runs/ppo-300k/resume-verification.json)
- [Final optimizer continuity audit](runtime/runs/ppo-300k/optimizer-final-verification.json)
- [Run configuration](runtime/runs/ppo-300k/config.json)
- [Selection evidence](runtime/runs/ppo-300k/selection.json)
- [Training metrics](runtime/runs/ppo-300k/metrics.jsonl)
- [Starting 100k validation](runtime/runs/ppo-300k/baseline-validation.json)
- [Run log](runtime/logs/ppo-300k.log)
- [Implementation and rerun instructions](docs/exp/ppo-continuation.md)
'''
for ep in result['ppo_results']:
    if ep.get('video'):
        text+=f"- [{'Success' if ep['success'] else 'Failure'} video, seed {ep['seed']}](runtime/runs/ppo-300k/{ep['video']})\n"
text+='\nAll created data, caches, temporary files, logs, checkpoints and videos remain\ninside `the configured experiment workspace`. Compute stayed on this machine and\nCUDA was restricted to the UUIDs of physical GPUs 4–7.\n'
text=text.replace('(runtime/runs/ppo-300k/', '('+run.as_posix()+'/')
write_report(args.output.resolve(), text.splitlines(), runtime)
print(json.dumps(dict(selected_transitions=result['selected_transitions'],baseline=bc,ppo100k=old,
                     continuation=ext,paired=comparisons,wall_seconds=result['wall_seconds']),indent=2))
