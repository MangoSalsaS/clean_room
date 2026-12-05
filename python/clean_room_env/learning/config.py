"""Local paths and device selection shared by experiment entrypoints."""
import os
from pathlib import Path


def runtime_root():
    return Path(os.environ.get('CLEAN_ROOM_RUNTIME', Path.cwd() / 'runtime')).expanduser().absolute()


def experiment_gpus():
    devices = os.environ.get('CLEAN_ROOM_EXPERIMENT_GPUS', os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    result = devices.split(',')
    if not all(result) or len(set(result)) != len(result):
        raise ValueError('select distinct GPU indices or UUIDs with CLEAN_ROOM_EXPERIMENT_GPUS')
    return result


def selection_key(report):
    return (report['completion_rate'], report['correct_fraction'],
            -report['rejected_fraction'], -report['epoch'])
