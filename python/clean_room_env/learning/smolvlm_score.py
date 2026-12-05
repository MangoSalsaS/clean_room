"""Measure held-out action accuracy with the exact merged model used in rollouts."""
import argparse
import json
from pathlib import Path

import torch

from .collect import dump
from .smolvlm import SmolPolicy, REVISION
from .smolvlm_train import CachedEpisodes, validate, setup


def main(args):
    rank, world, device = setup()
    if world != 1:
        raise RuntimeError('score one selected adapter per GPU process')
    policy = SmolPolicy(args.checkpoint, device)
    metadata = json.loads((args.cache/'metadata.json').read_text())
    shards = [torch.load(args.cache/f'features-{i}.pt', weights_only=True) for i in range(metadata['world'])]
    assert all(s['revision'] == REVISION for s in shards)
    paths = {path:j for j,path in enumerate(path for shard in shards for path in shard['paths'])}
    bank = torch.cat([s['features'] for s in shards])
    del shards
    ds = CachedEpisodes(args.data, 'val', paths)
    metrics = validate(policy.model, ds, bank, policy.codec, device, 16)
    record = dict(checkpoint=str(args.checkpoint.resolve()), mode='merged deployment model',
                  split='validation', metrics=metrics,
                  unmerged_training_validation=policy.config['metrics']['validation'])
    dump(args.checkpoint/'merged-validation.json', record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    main(p.parse_args())
