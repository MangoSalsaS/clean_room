"""Aggregate disjoint paired test shards, without using their results for selection."""
import csv
import json
import math
from pathlib import Path

import numpy as np
from clean_room_env.learning.metrics import completion_interval

from experiment_paths import REPO, RUNTIME, report_args, write_report
ROOT = REPO
RUN = RUNTIME/'runs/smolvlm-comparison'


def aggregate(label):
    files = sorted((RUN/'final'/label).glob('shard-*/results.json'))
    assert files, f'no final shards for {label}'
    reports = [json.loads(p.read_text()) for p in files]
    episodes = sorted([e for r in reports for e in r['results']], key=lambda e:e['seed'])
    assert [e['seed'] for e in episodes] == list(range(200000,200200))
    assert all(r['max_steps'] == 256 and r['garments'] == 1 for r in reports)
    assert len({r['checkpoint'] for r in reports}) == 1
    success = [e for e in episodes if e['success']]
    timings = [json.loads((p.parent/'latencies.json').read_text()) for p in files]
    result = dict(checkpoint=reports[0]['checkpoint'], episodes=200, successes=len(success),
                  completion_rate=len(success)/200, completion_95ci=completion_interval(len(success),200),
                  correct_fraction=sum(e['correct'] for e in episodes)/sum(e['total'] for e in episodes),
                  steps_per_success=float(np.mean([e['steps'] for e in success])) if success else None,
                  rejected_fraction=sum(e['rejected'] for e in episodes)/sum(e['steps'] for e in episodes),
                  parameters=reports[0]['parameters'], results=episodes,
                  exact_observation_cache_hits=sum(r['exact_observation_cache_hits'] for r in reports),
                  latency_scope=reports[0]['latency_scope'])
    for name in ['inference_ms', 'policy_ms']:
        samples = [s for t in timings for s in t[name]]
        result[name] = dict(mean=float(np.mean(samples)), p50=float(np.median(samples)),
                            p95=float(np.percentile(samples,95)), calls=len(samples))
    result['rejection_reasons'] = {}
    for path in files:
        for tracefile in path.parent.glob('seed-*.json'):
            trace = json.loads(tracefile.read_text())
            for action in trace['actions']:
                reason = action['outcome'].get('reason')
                if reason:
                    result['rejection_reasons'][reason] = result['rejection_reasons'].get(reason,0)+1
    (RUN/'final'/label/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    global RUN, OUTPUT, RUNTIME
    args = report_args(__doc__, 'smolvlm-comparison', 'smolvlm.md')
    RUN, OUTPUT, RUNTIME = args.run, args.output.resolve(), args.runtime
    selected = json.loads((RUN/'selected.json').read_text())
    labels = ['vit'] + [f'smolvlm-{s}' for s in [42,43,44]]
    reports = {label: aggregate(label) for label in labels}
    baseline = np.array([e['success'] for e in reports['vit']['results']],dtype=int)
    primary = np.array([e['success'] for e in reports['smolvlm-42']['results']],dtype=int)
    differences = primary-baseline
    rng = np.random.default_rng(2026)
    sampled = differences[rng.integers(0,200,size=(20000,200))].mean(1)
    wins, losses = int((differences > 0).sum()), int((differences < 0).sum())
    discordant = wins+losses
    pvalue = min(1., 2*sum(math.comb(discordant,k) for k in range(min(wins,losses)+1))/2**discordant) if discordant else 1.
    paired = dict(primary_seed=42, difference=float(differences.mean()),
                  bootstrap_95ci=np.quantile(sampled,[.025,.975]).tolist(),
                  smol_only_success=wins, vit_only_success=losses, mcnemar_exact_p=pvalue)
    rates = [reports[f'smolvlm-{s}']['completion_rate'] for s in [42,43,44]]
    common_rejections = sorted(reports['smolvlm-42']['rejection_reasons'].items(), key=lambda item:-item[1])[:3]
    summary = dict(protocol=json.loads((RUN/'protocol.json').read_text()), methods=reports,
                   primary_paired_comparison=paired, smolvlm_mean_completion=float(np.mean(rates)),
                   smolvlm_sample_sd=float(np.std(rates,ddof=1)))
    baseline_metrics = next(json.loads(row) for row in
                            (RUNTIME/'runs/vit-tiny/metrics.jsonl').read_text().splitlines()
                            if json.loads(row)['epoch'] == 40)
    offline = {'vit': baseline_metrics['validation']['accuracy']}
    configs = {}
    for seed, path in selected.items():
        config = json.loads((Path(path)/'run.json').read_text())
        merged_file = Path(path)/'merged-validation.json'
        if not merged_file.exists():
            raise RuntimeError(f'merged deployment-model action validation is missing: {merged_file}')
        deployment = json.loads(merged_file.read_text())['metrics']
        configs[seed] = config
        offline['smolvlm-'+seed] = deployment['accuracy']
        with (RUN/f'seed-{seed}'/'selected-confusion.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['true/predicted']+config['action_names'])
            for name,row in zip(config['action_names'],deployment['confusion']):
                writer.writerow([name]+row)
    for label, accuracy in offline.items():
        reports[label]['validation_action_accuracy'] = accuracy
    summary['smolvlm_mean_validation_accuracy'] = float(np.mean([offline[f'smolvlm-{s}'] for s in [42,43,44]]))
    summary['smolvlm_validation_accuracy_sample_sd'] = float(np.std([offline[f'smolvlm-{s}'] for s in [42,43,44]], ddof=1))
    (RUN/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines = ['# SmolVLM finetuning versus ViT', '',
             'Completed local experiment on physical GPUs 0–3 only; no zero-shot evaluation.', '',
             '## Matched evaluation', '',
             'All methods use the same 240 training / 60 validation expert episodes. Final autonomous evaluation uses 200 fresh seeds (200000–200199), one garment, the existing layout, and a 256-action limit. These seeds were fixed before checkpoint selection. No hidden simulator state, action feedback, previous chat, or legality mask enters the policy.', '',
             '| Method | Validation action accuracy | Test completion (95% Wilson CI) | Rejected actions | Mean policy latency |',
             '|---|---:|---:|---:|---:|']
    for label in labels:
        r=reports[label]
        lo,hi=r['completion_95ci']
        lines.append(f'| {label} | {offline[label]:.2%} | {r["successes"]}/200 = {r["completion_rate"]:.1%} ({lo:.1%}–{hi:.1%}) | {r["rejected_fraction"]:.1%} | {r["policy_ms"]["mean"]:.2f} ms |')
    ci=paired['bootstrap_95ci']
    if ci[0] > 0:
        verdict = 'The primary run improves autonomous completion on this held-out episode set.'
    elif ci[1] < 0:
        verdict = 'The primary run performs worse on autonomous completion on this held-out episode set.'
    else:
        verdict = 'The primary run does not establish a clear autonomous-completion advantage over ViT; the paired interval includes zero.'
    lines += ['', verdict,
              f'Its selected checkpoint changes validation action accuracy by {(offline["smolvlm-42"]-offline["vit"])*100:+.2f} percentage points versus ViT.']
    lines += ['',f'The prespecified primary SmolVLM run (seed 42) changes completion by {paired["difference"]*100:+.1f} percentage points versus ViT; paired episode-bootstrap 95% interval [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] points. SmolVLM-only successes: {wins}; ViT-only successes: {losses}; exact McNemar p={pvalue:.4g}.', '',
              f'Across three SmolVLM training seeds, mean completion is {np.mean(rates):.1%}, with sample SD {np.std(rates,ddof=1):.1%}. The ViT comparison has one training seed; repeated environment episodes do not substitute for repeated ViT training.', '',
              '## Training and checks', '',
              'Base: HuggingFaceTB/SmolVLM-256M-Instruct, revision 7e3e67edbbed1bf9888184d9df282b700a323964. LoRA rank 16 / alpha 32 on all decoder attention and MLP projections; vision encoder and multimodal projector frozen. Assistant action plus end token are supervised; prompt, images, and padding are masked. Frozen visual features are cached during offline training.', '',
              'Four-GPU DDP, bfloat16, per-GPU batch 16 (effective batch 64), AdamW, initial LR 0.0003 with cosine decay, 30 epochs. Candidate epochs 10/20/30 are selected on the same 12 validation rollout seeds by completion, correctness, then lower rejection fraction; earlier epoch breaks ties.', '',
              'Reported SmolVLM action accuracy is recomputed using the exact merged bfloat16 deployment model used in rollouts. The original unmerged LoRA training-time validation metrics are preserved in each checkpoint and alongside the deployment score.', '',
              '| Training seed | Selected epoch | Validation rollout completion | Trainable parameters |',
              '|---|---:|---:|---:|']
    for seed,config in configs.items():
        selection=json.loads((RUN/f'seed-{seed}'/'selection.json').read_text())
        chosen=next(r for r in selection['candidates'] if r['checkpoint']==selected[seed])
        lines.append(f'| {seed} | {config["epoch"]} | {chosen["completion_rate"]:.1%} | {config["trainable_parameters"]:,} |')
    lines += ['',
              'Checks passed: six targeted tests covering four-image chronology, episode boundaries, target masking/loss alignment, and complete-action decoding constraints; full-forward versus cached-image logit agreement; finite nonzero LoRA gradients with frozen layers untouched; and 100% constrained action accuracy on a 64-example overfit subset. The overfit-adapter rollout smoke episode ran to the 256-action limit without interface or decoding failures; it did not clean successfully.', '',
              '## Interpretation limits', '',
              'SmolVLM receives four separately processed 512×512 images (256 visual tokens total), while ViT receives a 256×256 composite of four 128×128 tiles. This compares the configured systems and their pretrained representations, input resolution, static instructions, and compute; it does not isolate architecture alone. Both receive the same four camera frames and timing.', '',
              'The data contains identical visual histories with conflicting oracle labels, and the oracle can navigate toward unseen objects. A larger pretrained model cannot resolve information absent from its observation. These results cover one-garment tasks and the existing layout. Validation action accuracy is not an offline test-set estimate.', '',
              'The primary SmolVLM rejection counts are led by ' + ', '.join(f'`{name}` ({count:,})' for name,count in common_rejections) + '. Full counts are in the comparison JSON. These are observed failure categories, not an isolated causal explanation.', '',
              'Both evaluators memoize actions for exactly identical four-frame pixel histories within each episode. This preserves deterministic actions and the full step limit. Latency is measured on uncached calls; policy latency includes preprocessing and GPU transfer but excludes browser capture. SmolVLM also reuses frozen image features within an episode, so reported latency reflects that controller implementation. GPU inference timing excludes preprocessing. Cache hits are reported in JSON.', '',
              '## Artifacts', '',
              '- [Full comparison and episode-level results](runtime/runs/smolvlm-comparison/comparison.json)',
              '- [Protocol and fixed final seeds](runtime/runs/smolvlm-comparison/protocol.json)',
              '- [Selected adapters](runtime/runs/smolvlm-comparison/selected.json)',
              '- [Representative videos and replay checks](runtime/runs/smolvlm-comparison/videos.json)',
              '- [Finetuning and evaluation instructions](docs/exp/smolvlm.md)',
              '- [Experiment log](runtime/logs/smolvlm-experiment.log)',
              '- Per-seed directories contain training metrics, adapter/processor, prompt, action mapping, split manifest, package versions, optimizer/RNG state, validation selection, and selected action confusion CSV.',
              '- Final shard directories contain episode traces, rollout videos, raw latency samples, and metrics.', '']
    lines = [line.replace('(runtime/runs/smolvlm-comparison/', '('+RUN.as_posix()+'/') for line in lines]
    write_report(OUTPUT, lines, RUNTIME)
    print(json.dumps(dict(primary=paired, completion={k:v['completion_rate'] for k,v in reports.items()})),flush=True)


if __name__ == '__main__':
    main()
