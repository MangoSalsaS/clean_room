from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from clean_room_env.actions import DISCRETE_ACTIONS
from .data import Episodes, MODEL, PREPROCESS


def make_model(pretrained=False):
    return timm.create_model(MODEL, pretrained=pretrained, num_classes=13, img_size=256)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    confusion = torch.zeros(13, 13, dtype=torch.int64, device=device)
    loss, count = 0., 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x)
            loss += torch.nn.functional.cross_entropy(logits.float(), y, reduction='sum').item()
        count += y.numel()
        confusion += torch.bincount(y * 13 + logits.argmax(1), minlength=169).reshape(13, 13)
    return dict(loss=loss/count, accuracy=confusion.diag().sum().item()/count,
                confusion=confusion.cpu().tolist(), examples=count,
                per_action_recall=[None if n == 0 else c/n for c, n in
                                   zip(confusion.diag().cpu().tolist(), confusion.sum(1).cpu().tolist())])


def main(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('choose a new output directory to preserve existing training artifacts')
    rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    if int(os.environ.get('GROUP_WORLD_SIZE', 1)) > 1:
        raise RuntimeError('only one training node is supported')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; training will not silently fall back to CPU')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl', device_id=device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    train = Episodes(args.data, 'train', args.limit)
    val = Episodes(args.data, 'val')
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, seed=args.seed) if world > 1 else None
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val, batch_size=128, num_workers=args.workers, pin_memory=True,
                            persistent_workers=args.workers > 0) if rank == 0 else None
    # Rank zero obtains weights first; the others use the shared local HF cache.
    if rank != 0 and world > 1:
        dist.barrier()
    model = make_model(pretrained=not args.scratch).to(device)
    if rank == 0 and world > 1:
        dist.barrier()
    raw = model
    if world > 1:
        model = DDP(model, device_ids=[local])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config.update(model=MODEL, preprocess=PREPROCESS, actions=DISCRETE_ACTIONS,
                      parameters=sum(p.numel() for p in raw.parameters()), world_size=world,
                      gpu=torch.cuda.get_device_name(), torch=torch.__version__, timm=timm.__version__,
                      train_examples=len(train), val_examples=len(val), effective_batch=args.batch_size*world)
        (args.output / 'config.json').write_text(json.dumps(config, indent=2)+'\n')
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        if sampler:
            sampler.set_epoch(epoch)
        model.train()
        stats = torch.zeros(3, device=device)
        # Constant LR overfit check; cosine decay on the full run.
        lr = args.lr if args.limit else args.lr * (0.1 + 0.9 * (1 + math.cos(math.pi*(epoch-1)/args.epochs))/2)
        for group in optimizer.param_groups:
            group['lr'] = lr
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            stats += torch.tensor([loss.detach().item()*len(y), (logits.argmax(1)==y).sum().item(), len(y)], device=device)
        if world > 1:
            dist.all_reduce(stats)
        if rank == 0:
            metrics = dict(epoch=epoch, train_loss=(stats[0]/stats[2]).item(), train_accuracy=(stats[1]/stats[2]).item(),
                           seconds=time.perf_counter()-start, lr=lr)
            if epoch % args.save_every == 0 or epoch == args.epochs:
                metrics['validation'] = validate(raw, val_loader, device)
                # The overfit check is evaluated after the final update, with dropout disabled.
                if args.limit:
                    metrics['overfit'] = validate(raw, DataLoader(train, batch_size=128), device)
                checkpoint = dict(model=raw.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                                  metrics=metrics, architecture=MODEL, preprocess=PREPROCESS, actions=DISCRETE_ACTIONS,
                                  splits=json.loads((args.data/'dataset.json').read_text()),
                                  rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate()))
                torch.save(checkpoint, args.output / f'epoch-{epoch:03d}.pt')
            with (args.output/'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(metrics)+'\n')
            print(json.dumps(metrics), flush=True)
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=0.0003)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--scratch', action='store_true')
    main(p.parse_args())
