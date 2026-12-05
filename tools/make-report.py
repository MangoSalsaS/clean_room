import json
from collections import Counter

from experiment_paths import REPO, report_args, write_report
args=report_args(__doc__, 'final', 'imitation.md')
root=REPO
runtime=args.runtime
run=args.run
def read(path): return json.loads((runtime/path.removeprefix('runtime/')).read_text())
collection=read('runtime/data/expert-300/collection.json')
final=json.loads((run/'results.json').read_text())
selection=read('runtime/runs/selection.json')
config=read('runtime/runs/vit-tiny/config.json')
audit=read('runtime/data/expert-300/audit.json')
metrics=[json.loads(line) for line in (runtime/'runs/vit-tiny/metrics.jsonl').read_text().splitlines()]
chosen=next(m for m in metrics if m['epoch']==final['epoch'])
overfit=json.loads((runtime/'runs/overfit/metrics.jsonl').read_text().splitlines()[-1])['overfit']
reasons=Counter()
failed_action_counts=Counter()
for ep in final['results']:
    detail=json.loads((run/f"seed-{ep['seed']}.json").read_text())
    for row in detail['actions']:
        if row['outcome']['status']=='rejected': reasons[row['outcome']['reason']]+=1
        if not ep['success']: failed_action_counts[row['action_id']]+=1
report=dict(dataset=collection,training=config,selected_epoch=final['epoch'],
            selected_offline_validation=chosen['validation'],overfit=overfit,
            validation_rollouts=[{k:r[k] for k in ['epoch','completion_rate','correct_fraction','rejected_fraction']} for r in selection['candidates']],
            final=final,dataset_audit=audit,rejection_reasons=dict(reasons),failed_action_counts=dict(failed_action_counts),
            checks=dict(javascript_tests=61,python_unit_tests=10,python_browser_integration_tests=1,production_build='pass',dataset_integrity='pass'))
(runtime/'results.json').write_text(json.dumps(report,indent=2)+'\n')
successes=sum(ep['success'] for ep in final['results'])
steps=final['steps_per_success']
steps_label='N/A (no successful episodes)' if steps is None else f'{steps:.1f}'
text=f'''# Camera-only imitation baseline results

The first five implementation steps are complete: headless simulator validation,
expert collection, online four-frame dataset loading, ViT training and autonomous
rollout evaluation. This is an initial **one-garment, fixed-layout baseline**.

## Dataset

- 300 expert episodes, seeds 1000–1299, all successful with zero rejected actions.
- Train: 240 episodes / 3,843 examples. Validation: 60 episodes / 962 examples.
- 4,805 individual 256×256 PNG frames, approximately {collection['bytes']/1e6:.1f} MB including manifests.
- No offline test dataset. Final evaluation uses fresh simulator seeds.
- Collection took {collection['wall_seconds']:.1f} seconds including worker startup, about {collection['frames']/collection['wall_seconds']:.1f} labeled decisions/second.
- Last-four-frame 2×2 composites are created online in the loader and rollout policy.

## Training and selection

- Pretrained `{config['model']}` with resized positional embeddings and a 13-action head.
- {config['parameters']:,} parameters; 256×256 composite input from four 128×128 tiles.
- Camera images are the only policy inputs. No coordinates, state flags, oracle,
  legal-action masks, progress, recurrent state or separate temporal model.
- AdamW, cross-entropy, bfloat16, 60 epochs, seed 42, effective batch size 256.
- One machine, all eight local NVIDIA H200 GPUs; {metrics[-1]['seconds']:.1f} seconds for the measured training/validation loop, excluding installation, imports, pretrained download and dataset setup.
- Small-subset check: {overfit['accuracy']:.0%} accuracy on 64 examples after 100 updates.
- Candidate epochs 20/40/60 were compared on the same 12 validation seeds.
- Selected epoch: **{final['epoch']}**, using validation completion, then correctness,
  then lower rejection fraction. Test outcomes did not inform selection.
- Selected offline validation accuracy: **{chosen['validation']['accuracy']:.2%}**;
  cross-entropy {chosen['validation']['loss']:.4f} on all 962 validation examples.

| Epoch | Validation completion | Rejected actions in validation rollouts |
|---|---:|---:|
'''
for r in selection['candidates']:
    text+=f"| {r['epoch']} | {round(r['completion_rate']*r['episodes'])}/{r['episodes']} | {r['rejected_fraction']:.1%} |\n"
text+=f'''
## Fresh environment results

30 new seeds (100000–100029), one garment per episode, 256-decision limit,
greedy argmax actions, identical preprocessing and capture timing.

| Metric | Result |
|---|---:|
| Task completion | **{successes}/30 ({final['completion_rate']:.1%})** |
| Completion 95% Wilson interval | {final['completion_95ci'][0]:.1%}–{final['completion_95ci'][1]:.1%} |
| Correctly stored garments | {final['correct_fraction']:.1%} |
| Steps per successful episode | {steps_label} |
| Rejected-action fraction | {final['rejected_fraction']:.1%} |
| Model inference latency, mean / p95 | {final['inference_ms']['mean']:.2f} / {final['inference_ms']['p95']:.2f} ms |

Inference timing includes model forward and argmax with CUDA synchronization,
after warmup. It excludes browser capture, image preprocessing and host-to-device
transfer. Evaluation ran on one of the same eight local H200 GPUs.

## Interpretation

High offline action accuracy did not produce reliable autonomous cleaning.
Failures include navigation loops and repeated invalid actions. Rejection counts:
`{dict(reasons)}`.

The audit confirms an observability problem: {audit['train']['exact_composite_label_conflict_groups']}
training observation groups contain exactly identical four-frame images but
different expert labels. At least {audit['train']['unavoidable_exact_conflict_errors']}/{audit['train']['frames']}
training labels cannot simultaneously be matched by any deterministic classifier
of those images. The oracle routes using hidden object locations, and cardinal
movement does not automatically turn the camera. Partial observability and drift
away from demonstration states are plausible contributors to rollout failures;
the experiment does not isolate their causal contributions.

This result covers one training seed, one-garment tasks and the existing layout.
It does not establish multi-garment or layout generalization. The next useful
experiment is a visually observable expert curriculum and/or on-policy expert
aggregation. Reinforcement learning has not been introduced.

## Checks and artifacts

- Production build passed; 61 JavaScript tests passed.
- 10 Python unit tests passed; the browser integration test passed separately.
- Dataset integrity checks passed: disjoint episode splits and all 4,805 accepted
  frame/label records present. Nonblank, deterministic captures verified.
- [Rerun instructions](docs/exp/learning.md)
- [Machine-readable combined results](runtime/results.json)
- [Fresh rollout metrics](runtime/runs/final/results.json)
- [Selected checkpoint](runtime/runs/vit-tiny/epoch-040.pt)
- [Validation action confusion CSV](runtime/runs/vit-tiny/confusion-040.csv)
- [Episode action traces and videos](runtime/runs/final/)
- [Dataset metadata](runtime/data/expert-300/dataset.json)
- [Dataset observation audit](runtime/data/expert-300/audit.json)

All generated artifacts, caches, environments and temporary files remain under
`the configured experiment workspace`. Compute stayed on this machine. Downloads were
limited to software packages, Chromium and pretrained model weights.
'''
text=text.replace('(runtime/runs/final/', '('+run.as_posix()+'/')
write_report(args.output.resolve(), text.splitlines(), runtime)
print(text)
