"""Run the versioned 1–5 garment benchmark; keep original experiment artifacts intact."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from experiment_paths import REPO, RUNTIME
from clean_room_env.learning.config import selection_key
from clean_room_env.learning.coverage import audit
from clean_room_env.learning.task import garment_count, by_item_count


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def read(path):
    return json.loads(path.read_text())


class Experiment:
    def __init__(self, args):
        self.args = args
        self.root = args.run.resolve()
        self.data = args.runtime.resolve()/'data/expert-multi-1500'
        self.cache = args.runtime.resolve()/'data/smolvlm-multi-features'
        self.python = str(args.runtime.resolve()/'venv/bin/python')
        self.torchrun = str(args.runtime.resolve()/'venv/bin/torchrun')
        self.env = dict(os.environ, CLEAN_ROOM_RUNTIME=str(args.runtime.resolve()),
            CUDA_VISIBLE_DEVICES=args.gpus, CLEAN_ROOM_EXPERIMENT_GPUS=args.gpus,
            CLEAN_ROOM_PPO_GPUS=args.gpus)
        if args.nccl_host_transport:
            self.env.update(NCCL_CUMEM_ENABLE='0',NCCL_P2P_DISABLE='1',NCCL_NVLS_ENABLE='0',NCCL_MNNVL_ENABLE='0')
        self.devices = args.gpus.split(',')
        if not all(self.devices) or len(set(self.devices)) != len(self.devices):
            raise ValueError('choose distinct GPU indices or UUIDs')
        batch = 500 * len(self.devices)
        self.ppo_steps = ((300000+batch-1)//batch)*batch
        self.ppo_eval_every = ((10000+batch-1)//batch)*batch
        self.task = ['--min-garments','1','--garments','5','--max-steps','512']
        self.protocol = dict(version=1, data=str(self.data), train_seed_start=510000,
            episodes=1500, train_episodes=1200, validation_episodes=300,
            min_garments=1, garments=5, max_steps=512,
            final_seeds=list(range(900000,900200)), count_rule='1 + seed % 5',
            methods=['imitation','ppo','dagger','smolvlm-42','smolvlm-43','smolvlm-44'],
            vit_epochs=[20,40,60], smolvlm_epochs=[10,20,30], smolvlm_training_seeds=[42,43,44],
            ppo_steps=self.ppo_steps, ppo_eval_every=self.ppo_eval_every, dagger_queries_per_round=5000, dagger_updates_per_round=1000,
            physical_gpus=self.devices, nccl_host_transport=args.nccl_host_transport, url=args.url,
            selection='validation completion, correct fraction, lower rejection, earlier checkpoint',
            inputs='four robot RGB frames only; existing 13 discrete actions; fixed layout')
        protocol_path = self.root/'protocol.json'
        if protocol_path.exists() and read(protocol_path) != self.protocol:
            raise ValueError('existing protocol differs; use a new --run directory')
        write(protocol_path,self.protocol)

    def status(self, stage, **extra):
        record = dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
        write(self.root/'status.json',record)
        print(json.dumps(record),flush=True)

    def module(self, name, *args):
        return [self.python,'-m','clean_room_env.learning.'+name,*map(str,args)]

    def distributed(self, name, *args):
        return [self.torchrun,'--standalone','--nproc_per_node='+str(len(self.devices)),
            '--max_restarts=0','-m','clean_room_env.learning.'+name,*map(str,args)]

    def run(self, name, command, outputs):
        receipt = self.root/'stages'/f'{name}.json'
        command = list(map(str,command))
        if receipt.exists():
            previous = read(receipt)
            if previous['command'] != command or not all(Path(p).exists() for p in outputs):
                raise RuntimeError(f'{name}: stage receipt or output differs')
            return
        # Training programs intentionally reject partial runs. Preserve their artifacts for inspection.
        self.status(name,command=command)
        log = self.root/'logs'/f'{name}.log'
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a') as stream:
            subprocess.run(command,cwd=REPO,env=self.env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        if not all(Path(p).exists() for p in outputs):
            raise RuntimeError(f'{name}: missing expected output')
        write(receipt,dict(command=command,outputs=list(map(str,outputs)),
            cuda_visible_devices=self.env.get('CUDA_VISIBLE_DEVICES')))

    def collect(self):
        self.run('collection',self.module('collect','--output',self.data,'--episodes',1500,
            '--seed-start',510000,*self.task,'--workers',self.args.workers,'--url',self.args.url),
            [self.data/'collection.json'])
        result = audit(self.data)
        write(self.data/'coverage.json',result)
        if not result['passed']:
            raise RuntimeError('training coverage gate failed; inspect data coverage.json')
        summaries = [read(self.data/path/'summary.json') for path in read(self.data/'dataset.json')['splits']['train']]
        if max(s['steps'] for s in summaries) >= 512 or not all(s['success'] and not s['rejected'] for s in summaries):
            raise RuntimeError('expert collection contains failures, rejections, or exhausted action limits')
        self.status('data-ready',coverage_passed=True,collection=read(self.data/'collection.json'))

    def check_gpu(self):
        probe = subprocess.run([self.python,'-c',
            'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; '
            'buffers=[torch.ones(1,device=f"cuda:{i}") for i in range(torch.cuda.device_count())]; '
            '[torch.cuda.synchronize(i) for i in range(torch.cuda.device_count())]; print("CUDA allocation passed")'],
            env=self.env,capture_output=True,text=True)
        if probe.returncode:
            self.status('blocked',reason='CUDA initialization or allocation failed; dataset and implementation are preserved',
                diagnostic=(probe.stderr or probe.stdout).strip(),
                next_command=f'{self.python} tools/run-multi-item-experiment.py --phase train --runtime {self.args.runtime} --run {self.root} --gpus {self.args.gpus}'+(' --nccl-host-transport' if self.args.nccl_host_transport else ''))
            return False
        return True

    def rollout(self, name, checkpoint, validation=False):
        output = self.root/'evaluation'/name
        command = self.module('evaluate','--checkpoint',checkpoint,'--output',output,
            '--episodes',300 if validation else 200,'--videos',0 if validation else 3,
            '--url',self.args.url,*self.task)
        if validation:
            command += ['--seeds-file',str(self.data/'dataset.json')]
        else:
            command += ['--seed-start','900000']
        self.run(name,command,[output/'results.json'])
        return read(output/'results.json')

    def train(self):
        if not audit(self.data)['passed']:
            raise RuntimeError('training dataset does not pass coverage gate')
        self.run('teacher-preflight',self.module('dagger','train','--smoke-only','--data',self.data,
            '--output',self.root/'teacher-preflight-run','--envs',4,'--url',self.args.url,*self.task),
            [self.root/'teacher-preflight-run/teacher-smoke.json'])
        if not self.check_gpu():
            return False
        overfit = self.root/'vit-overfit'
        self.run('vit-overfit',self.module('train','--data',self.data,'--output',overfit,
            '--limit',64,'--epochs',100,'--save-every',100,'--batch-size',64,'--workers',0,
            '--lr',.001,'--weight-decay',0),[overfit/'epoch-100.pt'])
        # Read the measured accuracy in a separate process to avoid importing CUDA in the orchestrator.
        self.run('vit-overfit-check',[self.python,'-c',
            'import torch,sys; c=torch.load(sys.argv[1],map_location="cpu",weights_only=False); '
            'assert c["metrics"]["overfit"]["accuracy"] >= .95; print("overfit passed")',overfit/'epoch-100.pt'],[])
        vit = self.root/'vit'
        self.run('vit-training',self.distributed('train','--data',self.data,'--output',vit,
            '--epochs',60,'--save-every',20,'--batch-size',32,'--workers',2),[vit/'epoch-060.pt'])
        candidates = [self.rollout(f'vit-val-{epoch:03d}',vit/f'epoch-{epoch:03d}.pt',True) for epoch in [20,40,60]]
        selected = max(candidates,key=selection_key)['checkpoint']
        write(vit/'selection.json',dict(checkpoint=selected,candidates=candidates))
        ppo = self.root/'ppo'
        self.run('ppo-training',['bash','tools/run-ppo.sh','--checkpoint',selected,'--data',self.data/'dataset.json',
            '--output',ppo,'--total-steps',self.ppo_steps,'--eval-every',self.ppo_eval_every,'--val-episodes',300,
            '--final-episodes',200,'--final-seed-start',900000,'--eval-max-steps',512,
            '--url',self.args.url,*self.task,'--skip-final-evaluation'],[ppo/'best.pt',ppo/'selection.json'])
        dagger = self.root/'dagger'
        self.run('dagger-training',self.module('dagger','train','--checkpoint',selected,'--data',self.data,
            '--output',dagger,'--envs',8,'--url',self.args.url,'--final-seed-start',900000,
            *self.task,'--skip-final-evaluation'),[dagger/'selection.json'])
        self.run('smolvlm-features',self.module('smolvlm_train','prepare','--data',self.data,
            '--cache',self.cache,'--batch-size',16),[self.cache/'metadata.json'])
        smol_overfit = self.root/'smolvlm-overfit'
        self.run('smolvlm-overfit',self.module('smolvlm_train','train','--data',self.data,
            '--cache',self.cache,'--output',smol_overfit,'--limit',64,'--epochs',100,
            '--save-every',100,'--lr',.001),[smol_overfit/'epoch-100/run.json'])
        smol = self.root/'smolvlm'
        self.run('smolvlm-training',[self.python,'tools/run-smolvlm-experiment.py','--runtime',self.args.runtime,
            '--run',smol,'--data',self.data,'--cache',self.cache,'--checkpoint',selected,
            '--overfit-checkpoint',smol_overfit/'epoch-100','--gpus',self.args.gpus,
            '--val-episodes',300,'--final-seed-start',900000,'--final-episodes',200,
            '--url',self.args.url,*self.task,'--skip-final-evaluation'],[smol/'selected.json',smol/'status.json'])
        checkpoints = dict(imitation=selected,ppo=str(ppo/'best.pt'),dagger=read(dagger/'selection.json')['checkpoint'])
        checkpoints.update({'smolvlm-'+seed:path for seed,path in read(smol/'selected.json').items()})
        write(self.root/'selected.json',checkpoints)
        for name,checkpoint in checkpoints.items():
            self.rollout('final-'+name,checkpoint)
        self.report()
        self.status('complete')
        return True

    def report(self):
        reports = {}
        for name,checkpoint in read(self.root/'selected.json').items():
            report = read(self.root/'evaluation'/('final-'+name)/'results.json')
            rows = sorted(report['results'],key=lambda e:e['seed'])
            if ([e['seed'] for e in rows] != self.protocol['final_seeds'] or report['max_steps'] != 512
                or report['garments'] != 5 or report['min_garments'] != 1
                or report['checkpoint'] != str(Path(checkpoint).resolve())
                or any(e['total'] != garment_count(e['seed'],5,1) for e in rows)):
                raise RuntimeError(f'incompatible final evaluation for {name}')
            reports[name] = report
        from clean_room_env.learning.dagger import paired_comparison
        comparisons = {name:paired_comparison(r['results'],reports['imitation']['results'])
                       for name,r in reports.items() if name != 'imitation'}
        write(self.root/'comparison.json',dict(protocol=self.protocol,methods=reports,paired_vs_imitation=comparisons))
        lines = ['# Rooms with 1–5 garments','',
            'All methods use the same 200 unseen scenes, 40 at each item count, and a 512-action limit. '
            'Checkpoint selection uses separate validation episodes. Training covers the complete appearance catalog.','',
            '| Method | Full-room completion (95% CI) | Correctly stored | Rejected actions | Mean inference ms |',
            '|---|---:|---:|---:|---:|']
        for name,r in reports.items():
            lo,hi = r['completion_95ci']
            lines.append(f'| {name} | {r["completion_rate"]:.1%} ({lo:.1%}–{hi:.1%}) | '
                         f'{r["correct_fraction"]:.1%} | {r["rejected_fraction"]:.1%} | {r["inference_ms"]["mean"]:.2f} |')
        lines += ['', '| Method | Items | Episodes | Full-room completion | Correctly stored | Steps per success |',
                  '|---|---:|---:|---:|---:|---:|']
        for name,r in reports.items():
            for count,row in by_item_count(r['results']).items():
                steps = row['steps_per_success']
                lines.append(f'| {name} | {count} | {row["episodes"]} | {row["completion_rate"]:.1%} | '
                             f'{row["correct_fraction"]:.1%} | {steps if steps is not None else "—"} |')
        (self.root/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path,default=RUNTIME)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--phase',choices=['all','data','train','report'],default='all')
    parser.add_argument('--gpus',default=os.environ.get('CLEAN_ROOM_EXPERIMENT_GPUS','0'))
    parser.add_argument('--nccl-host-transport',action='store_true',help='avoid GPU fabric transports when the host fabric service is unavailable')
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--url',default='http://127.0.0.1:5173')
    args = parser.parse_args()
    args.run = args.run or args.runtime/'runs/multi-item-v1'
    experiment = Experiment(args)
    try:
        if args.phase in ['all','data']:
            experiment.collect()
        if args.phase in ['all','train']:
            if not experiment.train():
                return 2
        if args.phase == 'report':
            experiment.report()
    except Exception as error:
        experiment.status('failed',error=repr(error))
        raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
