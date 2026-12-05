"""Summarize the completed single-seed DAgger experiment without changing selection."""
import csv
import json
from pathlib import Path

from experiment_paths import REPO, RUNTIME, report_args, write_report
ROOT = REPO
RUN = RUNTIME/'runs/dagger-seed42'


def relative(path):
    return str(Path(path).resolve())


def main():
    global RUN, OUTPUT, RUNTIME
    args = report_args(__doc__, 'dagger-seed42', 'dagger.md')
    RUN, OUTPUT, RUNTIME = args.run, args.output.resolve(), args.runtime
    result=json.loads((RUN/'results.json').read_text())
    baseline=result['final']['imitation']
    dagger=result['final']['dagger']
    pair=result['paired']
    ci=pair['bootstrap_95ci']
    if ci[0]>0:
        verdict='The selected DAgger policy improves completion on the shared final scenes in this single training run.'
    elif ci[1]<0:
        verdict='The selected DAgger policy performs worse on the shared final scenes in this single training run.'
    else:
        verdict='This single run does not establish a clear completion advantage over the original imitation policy.'
    lines=['# ViT + DAgger: one training seed', '', verdict, '',
           '| Policy | Original-expert validation action accuracy | Final completion | Completion 95% Wilson CI | Rejected actions |',
           '|---|---:|---:|---:|---:|']
    for label,report,accuracy in [('Original imitation',baseline,result['initial_action_validation']['accuracy']),
                                  ('Validation-selected DAgger',dagger,result['selected_action_validation']['accuracy'])]:
        lo,hi=report['completion_95ci']
        lines.append(f'| {label} | {accuracy:.2%} | {report["successes"]}/200 ({report["completion_rate"]:.1%}) | {lo:.1%}–{hi:.1%} | {report["rejected_fraction"]:.1%} |')
    lines+=['',f'The DAgger-minus-imitation difference is {pair["difference"]*100:+.1f} percentage points; paired episode-bootstrap 95% interval [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] points. DAgger-only successes: {pair["dagger_only"]}; imitation-only successes: {pair["baseline_only"]}; exact McNemar p={pair["mcnemar_p"]:.4g}.', '',
            f'Selected DAgger round: **{result["selected_round"]}** (round 0 denotes the frozen initial policy). [Selected checkpoint]({relative(result["selected_checkpoint"])}).', '',
            f'The selected checkpoint has seen {result["selected_round"]*result["config"]["queries_per_round"]:,} additional query labels and {result["selected_round"]*result["config"]["updates_per_round"]:,} optimizer updates. The full four-round experiment collected {result["total_training_queries"]:,} labels and performed 4,000 updates; later candidates may be rejected by validation.', '',
            '## Protocol', '',
            'One optimizer run, training seed 42, starting from `runtime/runs/vit-tiny/epoch-040.pt`. The original 5,538,445-parameter ViT, 13-action head, four consecutive robot-camera frames stitched into a 256×256 image, one-garment task, and simulator are unchanged. Only physical GPUs 0–3 are used. PPO on GPUs 4–7 is a separate job.', '',
            'Four collection/retraining rounds use expert execution probabilities 80%, 50%, 20%, and 0%. Each round queries the expert on 5,000 visited states, including student-controlled states, for 20,000 additional training labels. Failed/rejected/partial-episode states are retained. The model receives only the actual four camera frames, with reset padding and no hidden state or legal-action mask.', '',
            'The teacher gates loose-target selection on camera visibility in the last four frames, looks before moving, uses a central dresser inspection pose, and probes occluded drawer contents to make the held item visible. Hidden garment locations do not select search targets or directions. The teacher can use simulator state for supervision. Search phase and rejected interactions can still be ambiguous with four-frame observations; exact student-input conflicts are audited below.', '',
            'AdamW LR 3e-5, weight decay 0.01, batch 128, bfloat16, gradient clipping 1.0; 1,000 updates per round, 4,000 total. Each batch contains 50% original and 50% aggregated recovery histories. Both pools sample unique histories uniformly; contradictory expert labels are retained as empirical soft targets. The model and optimizer continue across rounds.', '',
            'All 60 original validation scenes select among the initial model and the four round checkpoints by completion, correct fraction, lower rejection fraction, then earlier checkpoint. Final evaluation uses 200 shared scenes, seeds **400000–400199**, with deterministic student-only actions and a 256-action limit. The final scenes are shared with the planned longer PPO run and are never used for DAgger collection, selection, or tuning.', '',
            '## Validation across rounds', '',
            '| Candidate | Completion on 60 scenes | Rejected actions |',
            '|---|---:|---:|']
    for i,report in enumerate(result['validation']):
        lines.append(f'| {"Initial" if i==0 else "Round "+str(i)} | {report["successes"]}/60 ({report["completion_rate"]:.1%}) | {report["rejected_fraction"]:.1%} |')
    audit=result['label_audit']
    lines+=['','## Label and recovery audit','',
            '| Pool | Query labels | Unique four-frame histories | Conflicting histories | Minimum errors from exact conflicts |',
            '|---|---:|---:|---:|---:|']
    for name in ['original','new','combined']:
        a=audit[name]
        lines.append(f'| {name} | {a["queries"]} | {a["unique_observations"]} | {a["conflicting_observations"]} | {a["unavoidable_query_errors"]} |')
    smoke=json.loads((RUN/'teacher-smoke.json').read_text())
    lines+=['',f'The final teacher completed {smoke["successes"]}/16 training-only smoke scenes. Its {smoke["queries"]} smoke queries are additional diagnostics and are not included in the 20,000 training-label budget. Dedicated carrying/wrong-open-drawer, retrieving an item from an open wrong drawer, and post-storage closure checks passed. Earlier teacher-development preflights are archived separately and performed no optimizer updates. The teacher is not a complete recovery oracle; search and inspection can still fail within the fixed limit.', '',
            'Seven targeted tests passed: retained failed/rejected labels, exact image preprocessing/history equivalence, conflicting-label targets, episode history behavior, seed-paired statistics, bitwise equivalence of cached camera preprocessing through repeated views/reset, and preservation of every original validation batch during parallel evaluation. Training rejects nonfinite losses/gradients. Per-round audits preserve representative conflict examples and teacher-reason diagnostics.', '',
            '## Final behavior stages', '',
            '| Policy | Ever picked up | Ever stored correctly | Closed after storage | Steps per successful episode |',
            '|---|---:|---:|---:|---:|']
    for label,r in [('Original imitation',baseline),('Selected DAgger',dagger)]:
        steps=r['steps_per_success']
        lines.append(f'| {label} | {r["pickup_rate"]:.1%} | {r["ever_correctly_stored_rate"]:.1%} | {r["closed_after_storage_rate"]:.1%} | {steps:.1f} |' if steps is not None else f'| {label} | {r["pickup_rate"]:.1%} | {r["ever_correctly_stored_rate"]:.1%} | {r["closed_after_storage_rate"]:.1%} | — |')
    ppo_file=RUNTIME/'runs/ppo-300k/results.json'
    if ppo_file.exists():
        ppo=json.loads(ppo_file.read_text())
        if ppo['final_seeds']==result['config']['final_seeds'] and ppo['evaluation_max_steps']==256:
            from clean_room_env.learning.dagger import paired_comparison
            old_by_seed={e['seed']:e for e in ppo['baseline_results']}
            baseline_differences=[e['seed'] for e in baseline['results']
                                  if e['success']!=old_by_seed[e['seed']]['success']]
            comparison=dict(source=relative(ppo_file),selected_transitions=ppo['selected_transitions'],
                            total_training_transitions=ppo['training_transitions'],
                            ppo=ppo['ppo'],previous_ppo=ppo['previous_ppo'],
                            paired_dagger_minus_ppo=paired_comparison(dagger['results'],ppo['ppo_results']),
                            baseline_success_disagreements_between_evaluators=baseline_differences)
            (RUN/'ppo-comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
            lines+=['','## Comparison with the separately completed PPO run','',
                    '| Policy | Success on the same 200 scenes |','|---|---:|',
                    f'| Original imitation (this evaluator) | {baseline["completion_rate"]:.1%} |',
                    f'| DAgger, selected round {result["selected_round"]} | {dagger["completion_rate"]:.1%} |']
            if ppo['previous_ppo']:
                lines.append(f'| PPO at 100k transitions | {ppo["previous_ppo"]["completion_rate"]:.1%} |')
            lines.append(f'| Longer PPO, selected at {ppo["selected_transitions"]:,} transitions | {ppo["ppo"]["completion_rate"]:.1%} |')
            pp=comparison['paired_dagger_minus_ppo'];pc=pp['bootstrap_95ci']
            lines+=['',f'DAgger minus the selected longer-PPO policy: {pp["difference"]*100:+.1f} percentage points, paired episode-bootstrap 95% interval [{pc[0]*100:+.1f}, {pc[1]*100:+.1f}] points. The independent PPO job trained through {ppo["training_transitions"]:,} cumulative transitions. Its frozen-imitation success outcomes differ from this evaluator on {len(baseline_differences)} of 200 seeds; both use the same scene seeds and action limit, with different batch grouping. No PPO results enter DAgger selection.', '',
                    '[PPO source results](runtime/runs/ppo-300k/results.json) and [paired comparison details](runtime/runs/dagger-seed42/ppo-comparison.json).']
    lines+=['','## Interpretation limits','',
            'This is one training seed, with no matched-label ordinary-demonstration control and no continued-imitation-only optimization control. It compares practical configured controllers; it cannot isolate recovery-state coverage from extra labels, the changed teacher convention, resampling, or additional optimization. The four-frame observability limitation remains. Original-expert action accuracy is diagnostic because the new teacher intentionally adds looking/inspection actions.', '',
            'PPO uses a different supervision and environment-interaction budget. Its shared-scene comparison is secondary and does not enter DAgger selection; it compares practical outcomes rather than isolating the causal effect of the learning method.', '',
            '## Artifacts','',
            '- [Complete results and paired comparison](runtime/runs/dagger-seed42/results.json)',
            '- [Configuration and fixed scene lists](runtime/runs/dagger-seed42/config.json)',
            '- [Validation selection evidence](runtime/runs/dagger-seed42/selection.json)',
            '- [Final label ambiguity audit](runtime/runs/dagger-seed42/round-04/ambiguity.json)',
            '- [Representative round-1 conflicting input](runtime/runs/dagger-seed42/round-01/audit-examples/conflict-0.png)',
            '- [Teacher recovery checks](runtime/runs/dagger-seed42/teacher-recovery-cases.json)',
            '- [Training log](runtime/logs/dagger-seed42.log)',
            '- [Rerun instructions](docs/exp/dagger.md)',
            '- Round directories contain labels, teacher diagnostics, collection outcomes, training metrics, and actor/optimizer/RNG checkpoints. Final shard directories contain scored action traces and representative success/failure MP4s.','']
    with (RUN/'selected-action-confusion.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['true/predicted']+[str(a) for a in result['config']['actions']])
        for action,row in zip(result['config']['actions'],result['selected_action_validation']['confusion']):
            writer.writerow([str(action)]+row)
    videos=[]
    for label in ['dagger','imitation']:
        for mode in ['success','failure']:
            paths=sorted((RUN/'final'/label).glob(f'shard-*/{mode}-seed-*.mp4'))
            if paths:
                path=paths[0]
                assert path.stat().st_size>0
                lines.append(f'- [{label}: representative {mode} video]({relative(path)})')
                videos.append(dict(policy=label,outcome=mode,path=relative(path)))
    (RUN/'videos.json').write_text(json.dumps(videos,indent=2)+'\n')
    lines = [line.replace('(runtime/runs/dagger-seed42/', '('+RUN.as_posix()+'/') for line in lines]
    write_report(OUTPUT, lines, RUNTIME)
    print(json.dumps(dict(selected_round=result['selected_round'],dagger=dagger['completion_rate'],
                          imitation=baseline['completion_rate'],paired=pair)),flush=True)


if __name__=='__main__': main()
