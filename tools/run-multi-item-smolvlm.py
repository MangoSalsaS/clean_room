"""Prepare SmolVLM and train its three seeds alongside the primary workflow."""
import argparse
import importlib.util
import json
import time
from pathlib import Path

from experiment_paths import RUNTIME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, default=RUNTIME)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--gpus', default='4,5,6,7')
    args = parser.parse_args()
    args.runtime = args.runtime.resolve()
    root = (args.run or args.runtime/'runs/multi-item-v1').resolve()
    protocol = json.loads((root/'protocol.json').read_text())
    spec = importlib.util.spec_from_file_location('multi_item_runner', Path(__file__).with_name('run-multi-item-experiment.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    experiment = module.Experiment(argparse.Namespace(runtime=args.runtime,run=root,
        gpus=','.join(protocol['physical_gpus']),workers=16,url=protocol['url'],
        nccl_host_transport=protocol['nccl_host_transport']))
    devices = args.gpus.split(',')
    if not all(devices) or len(set(devices)) != len(devices) or set(devices) & set(protocol['physical_gpus']):
        raise ValueError('choose distinct secondary GPUs outside the primary GPU group')
    experiment.devices = devices
    experiment.env.update(CUDA_VISIBLE_DEVICES=args.gpus,CLEAN_ROOM_EXPERIMENT_GPUS=args.gpus)
    def status(stage, **extra):
        record = dict(stage=stage,physical_gpus=devices,
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
        module.write(root/'parallel-smolvlm-status.json',record)
        print(json.dumps(record),flush=True)
    experiment.status = status
    module.write(root/'parallel-smolvlm-protocol.json',dict(physical_gpus=devices,
        training_seeds=[42,43,44],data=str(experiment.data),
        checkpoint_selection='primary workflow selects on the shared validation scenes',
        final_evaluation='primary workflow uses the shared final scenes'))
    try:
        status('initializing')
        if not module.audit(experiment.data)['passed']:
            raise RuntimeError('dataset coverage gate failed')
        if not experiment.check_gpu():
            return 2
        # These commands and artifacts match the primary runner, so its stage
        # receipts reuse this work after the independent ViT branches finish.
        experiment.run('smolvlm-features',experiment.module('smolvlm_train','prepare',
            '--data',experiment.data,'--cache',experiment.cache,'--batch-size',16),
            [experiment.cache/'metadata.json'])
        overfit = root/'smolvlm-overfit'
        experiment.run('smolvlm-overfit',experiment.module('smolvlm_train','train',
            '--data',experiment.data,'--cache',experiment.cache,'--output',overfit,
            '--limit',64,'--epochs',100,'--save-every',100,'--lr',.001),
            [overfit/'epoch-100/run.json'])
        if module.read(overfit/'epoch-100/run.json')['metrics']['overfit']['accuracy'] < .95:
            raise RuntimeError('SmolVLM overfit check failed 95% action accuracy')
        for seed in [42,43,44]:
            output = root/'smolvlm'/f'seed-{seed}'
            experiment.run(f'smolvlm-parallel-seed-{seed}',experiment.distributed('smolvlm_train','train',
                '--data',experiment.data,'--cache',experiment.cache,'--output',output,
                '--epochs',30,'--save-every',10,'--batch-size',16,'--lr',.0003,'--seed',seed),
                [output/'epoch-030/run.json'])
        status('training-complete',next_step='primary workflow performs shared validation selection and final evaluation')
    except Exception as error:
        status('failed',error=repr(error))
        raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
