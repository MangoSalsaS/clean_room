"""Run validation selection, replicated SFT, and paired fresh-seed evaluation locally."""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiment_paths import RUNTIME
from clean_room_env.learning.config import experiment_gpus, selection_key

PY = str(RUNTIME/'venv/bin/python')
TORCHRUN = str(RUNTIME/'venv/bin/torchrun')
DATA = str(RUNTIME/'data/expert-300')
CACHE = str(RUNTIME/'data/smolvlm-features')
RUN = RUNTIME/'runs/smolvlm-comparison'
GPUS = experiment_gpus()
ENV = dict(os.environ)
TASK = dict(garments=1, min_garments=None, max_steps=256, val_episodes=12, final_seed_start=200000, final_episodes=200, url='http://127.0.0.1:5173')


def configure(args):
    global PY, TORCHRUN, DATA, CACHE, RUN, GPUS, ENV
    PY = str(args.python or args.runtime/'venv/bin/python')
    TORCHRUN = str(args.torchrun or args.runtime/'venv/bin/torchrun')
    DATA, CACHE, RUN = str(args.data), str(args.cache), args.run
    GPUS = args.gpus.split(',')
    if not all(GPUS) or len(set(GPUS)) != len(GPUS):
        raise ValueError('select distinct GPU indices or UUIDs')
    ENV = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(GPUS),
               CLEAN_ROOM_EXPERIMENT_GPUS=','.join(GPUS))
    TASK.update({key: getattr(args, key) for key in TASK})
    RUN.mkdir(parents=True, exist_ok=True)


def parser(description=__doc__):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--runtime', type=Path, default=RUNTIME)
    p.add_argument('--run', type=Path)
    p.add_argument('--data', type=Path)
    p.add_argument('--cache', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--overfit-checkpoint', type=Path)
    p.add_argument('--python', type=Path)
    p.add_argument('--torchrun', type=Path)
    p.add_argument('--gpus', default=','.join(GPUS))
    for key, value in TASK.items():
        p.add_argument('--'+key.replace('_','-'), type=str if key == 'url' else int, default=value)
    p.add_argument('--skip-final-evaluation', action='store_true')
    args = p.parse_args()
    args.runtime = args.runtime.resolve()
    args.run = (args.run or args.runtime/'runs/smolvlm-comparison').resolve()
    args.data = (args.data or args.runtime/'data/expert-300').resolve()
    args.cache = (args.cache or args.runtime/'data/smolvlm-features').resolve()
    args.checkpoint = (args.checkpoint or args.runtime/'runs/vit-tiny/epoch-040.pt').resolve()
    args.overfit_checkpoint = (args.overfit_checkpoint or args.runtime/'runs/smolvlm-overfit/epoch-100').resolve()
    return args


def status(stage, **kwargs):
    record = dict(stage=stage, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kwargs)
    (RUN/'status.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)


def run(command, logfile, gpu=None):
    env = dict(ENV)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    logfile = Path(logfile)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open('w') as f:
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)


def train(seed, epochs=30):
    output = RUN/f'seed-{seed}'
    finished = output/f'epoch-{epochs:03d}'/'run.json'
    if finished.exists():
        config = json.loads(finished.read_text())
        if config['seed'] != seed or config['epochs'] != epochs:
            raise RuntimeError(f'incompatible completed run: {output}')
        return output
    if (output/'config.json').exists():
        raise RuntimeError(f'partial training run exists: {output}; preserve it and use a new experiment directory')
    run([TORCHRUN, '--standalone', '--nproc_per_node='+str(len(GPUS)), '-m', 'clean_room_env.learning.smolvlm_train',
         'train', '--data', DATA, '--cache', CACHE, '--output', str(output),
         '--epochs', str(epochs), '--save-every', '10', '--batch-size', '16', '--lr', '0.0003', '--seed', str(seed)],
        RUN/f'smolvlm-train-{seed}.log')
    return output


def evaluate(checkpoint, output, gpu, episodes, seed_start=None, validation=False, videos=0):
    result = Path(output)/'results.json'
    if result.exists():
        report = json.loads(result.read_text())
        expected = ([int(ep.rsplit('-',1)[1]) for ep in json.loads(Path(DATA+'/dataset.json').read_text())['splits']['val']][:episodes]
                    if validation else list(range(seed_start, seed_start+episodes)))
        if report['checkpoint'] == str(Path(checkpoint).resolve()) and report['seeds'] == expected and all(report.get(k) == TASK[k] for k in ['garments','min_garments','max_steps']):
            return
        raise RuntimeError(f'incompatible existing evaluation: {output}')
    command = [PY, '-m', 'clean_room_env.learning.evaluate', '--checkpoint', str(checkpoint),
               '--output', str(output), '--episodes', str(episodes), '--videos', str(videos),
               '--garments',str(TASK['garments']),'--max-steps',str(TASK['max_steps']),'--url',TASK['url']]
    if TASK['min_garments'] is not None:
        command += ['--min-garments',str(TASK['min_garments'])]
    if validation:
        command += ['--seeds-file', DATA+'/dataset.json']
    if seed_start is not None:
        command += ['--seed-start', str(seed_start)]
    run(command, Path(output)/'run.log', gpu)


def select(output):
    paths = [output/f'epoch-{e:03d}' for e in [10, 20, 30]]
    def validate_on_gpu(index, gpu):
        for e, path in list(zip([10, 20, 30], paths))[index::len(GPUS)]:
            evaluate(path, output/f'val-{e:03d}', gpu, TASK['val_episodes'], validation=True)
    with ThreadPoolExecutor(max_workers=min(3,len(GPUS))) as pool:
        futures = [pool.submit(validate_on_gpu, index, gpu) for index,gpu in enumerate(GPUS[:3])]
        for future in futures:
            future.result()
    reports = [json.loads((output/f'val-{e:03d}/results.json').read_text()) for e in [10, 20, 30]]
    assert all(r['seeds'] == reports[0]['seeds'] for r in reports)
    selected = max(reports, key=selection_key)
    record = dict(checkpoint=selected['checkpoint'], candidates=reports,
                  selection='validation completion, correctly stored fraction, lower rejection; earlier epoch breaks ties')
    (output/'selection.json').write_text(json.dumps(record, indent=2)+'\n')
    return Path(selected['checkpoint'])


def final(checkpoint, label):
    total, start = TASK['final_episodes'], TASK['final_seed_start']
    with ThreadPoolExecutor(max_workers=len(GPUS)) as pool:
        futures = [pool.submit(evaluate, checkpoint, RUN/'final'/label/f'shard-{i}', gpu,
                               (i+1)*total//len(GPUS)-i*total//len(GPUS),
                               seed_start=start+i*total//len(GPUS), videos=1)
                   for i,gpu in enumerate(GPUS) if (i+1)*total//len(GPUS)>i*total//len(GPUS)]
        for future in futures:
            future.result()


def main(args):
    configure(args)
    parallel_status = RUN.parent/'parallel-smolvlm-status.json'
    while parallel_status.exists():
        parallel = json.loads(parallel_status.read_text())
        if parallel['stage'] == 'training-complete':
            break
        if parallel['stage'] in ['failed', 'blocked']:
            raise RuntimeError('parallel SmolVLM training did not finish: '+str(parallel))
        status('waiting-for-parallel-training', parallel_stage=parallel['stage'])
        time.sleep(15)
    (RUN/'protocol.json').write_text(json.dumps(dict(
        training_seeds=[42,43,44], primary_seed=42, candidate_epochs=[10,20,30],
        validation_rollout_episodes=TASK['val_episodes'], final_seeds=list(range(TASK['final_seed_start'],TASK['final_seed_start']+TASK['final_episodes'])),
        garments=TASK['garments'], min_garments=TASK['min_garments'], max_steps=TASK['max_steps'], zero_shot=False, physical_gpus=GPUS,
        selection='validation only; final results never used for checkpoint or hyperparameter selection',
        baseline=str(args.checkpoint)), indent=2)+'\n')
    status('overfit-rollout')
    overfit = json.loads((args.overfit_checkpoint/'run.json').read_text())
    if overfit['metrics']['overfit']['accuracy'] < .95:
        raise RuntimeError('tiny-subset overfit check did not pass 95% action accuracy')
    evaluate(args.overfit_checkpoint, RUN/'overfit-rollout', GPUS[0], 1, validation=True)
    selected = {}
    for seed in [42,43,44]:
        status('training', seed=seed)
        output = train(seed)
        protocol_path = RUN/'protocol.json'
        protocol = json.loads(protocol_path.read_text())
        config = json.loads((output/'epoch-030/run.json').read_text())
        protocol.setdefault('training_devices_by_seed', {})[str(seed)] = config.get('cuda_visible_devices')
        protocol['validation_physical_gpus'] = GPUS
        protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
        status('validation-selection', seed=seed)
        selected[str(seed)] = str(select(output))
        (RUN/'selected.json').write_text(json.dumps(selected, indent=2)+'\n')
    if not args.skip_final_evaluation:
        for seed, checkpoint in selected.items():
            status('final-smolvlm', seed=seed)
            final(checkpoint, f'smolvlm-{seed}')
        status('final-vit')
        final(args.checkpoint, 'vit')
    status('merged-action-validation')
    def score_on_gpu(index, gpu):
        for seed, path in list(selected.items())[index::len(GPUS)]:
            run([PY, '-m', 'clean_room_env.learning.smolvlm_score',
                 '--checkpoint', path, '--data', DATA, '--cache', CACHE],
                RUN/f'seed-{seed}'/'merged-validation.log', gpu)
    with ThreadPoolExecutor(max_workers=min(3,len(GPUS))) as pool:
        futures = [pool.submit(score_on_gpu, index, gpu) for index,gpu in enumerate(GPUS[:3])]
        for future in futures:
            future.result()
    status('evaluations-complete')


if __name__ == '__main__':
    try:
        main(parser())
    except Exception as exc:
        status('failed', error=repr(exc))
        raise
