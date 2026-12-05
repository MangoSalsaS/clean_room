"""Distributed frozen-vision feature preparation and action-response LoRA SFT."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from PIL import Image
import transformers, peft

from clean_room_env.actions import DISCRETE_ACTIONS
from .collect import dump
from .smolvlm import (BASE, REVISION, PROMPT, NAMES, RawEpisodes, ActionCodec,
                      processor, base_model, lora_model, messages)


def setup():
    rank, local, world = [int(os.environ.get(k, default)) for k, default in
                           [('RANK', '0'), ('LOCAL_RANK', '0'), ('WORLD_SIZE', '1')]]
    if not torch.cuda.is_available() or world > torch.cuda.device_count():
        raise RuntimeError('one process per visible CUDA device is required')
    torch.cuda.set_device(local)
    torch.set_num_threads(2)
    device = torch.device('cuda', local)
    if world > 1:
        dist.init_process_group('nccl', device_id=device)
    return rank, world, device


def prepare(args, rank, world, device):
    p, model = processor(), base_model(device).eval()
    codec = ActionCodec(p)
    train, val = RawEpisodes(args.data, 'train'), RawEpisodes(args.data, 'val')
    paths = sorted({str(path) for ds in [train, val] for history, _ in ds.examples for path in history})
    paths = paths[rank::world]
    args.cache.mkdir(parents=True, exist_ok=True)
    features = []
    start = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(paths), args.batch_size):
            images = [Image.open(path).convert('RGB') for path in paths[i:i+args.batch_size]]
            pixels = p.image_processor(images=[[im] for im in images], return_tensors='pt').to(device, torch.bfloat16)
            features.append(model.get_image_features(**pixels).cpu())
            if i % (args.batch_size*20) == 0:
                print(json.dumps(dict(rank=rank, encoded=i+len(images), total=len(paths))), flush=True)
        # Verify cached individual features match a real four-image forward, including repeated history.
        frames, action = train[0]
        full = p(text=p.apply_chat_template(messages(),
            add_generation_prompt=True), images=frames, return_tensors='pt').to(device)
        separate = [model.get_image_features(**p.image_processor(images=[im], return_tensors='pt').to(device, torch.bfloat16)) for im in frames]
        full_features = model.get_image_features(pixel_values=full['pixel_values'],
                                                pixel_attention_mask=full['pixel_attention_mask'])
        torch.testing.assert_close(torch.cat(separate), full_features, atol=.03, rtol=.03)
        assert torch.equal(full['input_ids'][0].cpu(), codec.prefix)
        # Exercise the actual multi-image model without recording zero-shot performance.
        x = {k: v for k, v in full.items() if k not in {'pixel_values', 'pixel_attention_mask'}}
        raw_logits = model(**full, logits_to_keep=1).logits
        cached_logits = model(**x, image_hidden_states=full_features, logits_to_keep=1).logits
        torch.testing.assert_close(raw_logits, cached_logits, atol=.01, rtol=.01)
    torch.save(dict(paths=paths, features=torch.cat(features), revision=REVISION), args.cache/f'features-{rank}.pt')
    if rank == 0:
        dump(args.cache/'metadata.json', dict(base=BASE, revision=REVISION, world=world,
             prompt=PROMPT, action_names=NAMES, actions=DISCRETE_ACTIONS, image_size=512,
             splitting=False, image_seq_len=p.image_seq_len, prefix_tokens=len(codec.prefix),
             targets=[p.tokenizer.decode(label[label != -100]) for label in codec.labels],
             smoke='four-image versus cached-image logits matched', seconds=time.perf_counter()-start))
        p.save_pretrained(args.cache/'processor')
    print(f'rank {rank} preparation complete in {time.perf_counter()-start:.1f}s', flush=True)


class CachedEpisodes:
    def __init__(self, data, split, paths, limit=0):
        raw = RawEpisodes(data, split, limit)
        self.rows = [(torch.tensor([paths[str(p)] for p in history]), action) for history, action in raw.examples]
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        return self.rows[i]


@torch.inference_mode()
def validate(model, ds, feature_bank, codec, device, batch_size):
    model.eval()
    confusion = torch.zeros(13, 13, dtype=torch.long)
    losses = []
    for index, target in DataLoader(ds, batch_size=batch_size):
        feats = feature_bank[index.flatten()]
        inputs, labels = codec.batch(target.tolist(), feats, device)
        losses.append((codec.loss(model, inputs, labels).item(), int((labels != -100).sum())))
        predictions = torch.tensor(codec.predict(model, feats, device))
        confusion += torch.bincount(target*13+predictions, minlength=169).reshape(13, 13)
    return dict(loss=sum(v*n for v,n in losses)/sum(n for _,n in losses),
                accuracy=confusion.diag().sum().item()/len(ds), confusion=confusion.tolist(),
                examples=len(ds), per_action_recall=[float(c/n) if n else None for c,n in zip(confusion.diag(), confusion.sum(1))])


def train(args, rank, world, device):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('choose a new output directory to preserve existing training artifacts')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    p = processor(args.cache/'processor')
    codec = ActionCodec(p)
    metadata = json.loads((args.cache/'metadata.json').read_text())
    shards = [torch.load(args.cache/f'features-{i}.pt', weights_only=True) for i in range(metadata['world'])]
    assert all(s['revision'] == REVISION for s in shards)
    paths = {path: j for j, path in enumerate(path for s in shards for path in s['paths'])}
    bank = torch.cat([s['features'] for s in shards])
    del shards
    ds = CachedEpisodes(args.data, 'train', paths, args.limit)
    val = CachedEpisodes(args.data, 'val', paths)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, seed=args.seed) if world > 1 else None
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None)
    raw, targets = lora_model(device)
    model = DDP(raw, device_ids=[device.index], find_unused_parameters=False) if world > 1 else raw
    optimizer = torch.optim.AdamW([p for p in raw.parameters() if p.requires_grad], lr=args.lr, weight_decay=.01)
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(base=BASE, revision=REVISION, prompt=PROMPT, action_names=NAMES, actions=DISCRETE_ACTIONS,
                  splits=json.loads((args.data/'dataset.json').read_text()), world_size=world,
                  seed=args.seed, lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
                  accumulation=args.accumulation, effective_batch=args.batch_size*world*args.accumulation,
                  parameters=sum(p.numel() for p in raw.parameters()),
                  trainable_parameters=sum(p.numel() for p in raw.parameters() if p.requires_grad),
                  lora_targets=targets, rank=16, alpha=32, vision_frozen=True, connector_frozen=True,
                  torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                  image_size=512, image_splitting=False, visual_tokens=4*p.image_seq_len,
                  train_examples=len(ds), validation_examples=len(val), gpu=torch.cuda.get_device_name())
    config['cuda_visible_devices'] = os.environ['CUDA_VISIBLE_DEVICES']
    if rank == 0:
        dump(args.output/'config.json', config)
    start = time.perf_counter()
    checked_gradients = False
    for epoch in range(1, args.epochs+1):
        if sampler:
            sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        stats = torch.zeros(2, device=device)
        for step, (indices, actions) in enumerate(loader):
            update = (step+1) % args.accumulation == 0 or step+1 == len(loader)
            context = model.no_sync() if world > 1 and not update else nullcontext()
            with context:
                inputs, labels = codec.batch(actions.tolist(), bank[indices.flatten()], device)
                loss = codec.loss(model, inputs, labels)
                group_size = min(args.accumulation, len(loader) - (step//args.accumulation)*args.accumulation)
                (loss/group_size).backward()
            if not checked_gradients and update:
                grads = [(n,p.grad) for n,p in raw.named_parameters() if p.requires_grad]
                assert all(g is not None and torch.isfinite(g).all() for _,g in grads)
                assert any(g.abs().sum() > 0 for _,g in grads)
                assert all(p.grad is None for n,p in raw.named_parameters() if not p.requires_grad)
                checked_gradients = True
            if update:
                progress = ((epoch-1)*len(loader)+step)/(args.epochs*len(loader))
                lr = args.lr if args.limit else args.lr*(.1+.9*(1+math.cos(math.pi*progress))/2)
                for group in optimizer.param_groups:
                    group['lr'] = lr
                torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            stats += torch.tensor([loss.detach().item()*len(actions), len(actions)], device=device)
        if world > 1:
            dist.all_reduce(stats)
        if rank == 0:
            metrics = dict(epoch=epoch, train_loss=(stats[0]/stats[1]).item(),
                           seconds=time.perf_counter()-start, peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
            if epoch % args.save_every == 0 or epoch == args.epochs:
                metrics['validation'] = validate(raw, val, bank, codec, device, args.eval_batch_size)
                if args.limit:
                    metrics['overfit'] = validate(raw, ds, bank, codec, device, args.eval_batch_size)
                checkpoint = args.output/f'epoch-{epoch:03d}'
                raw.save_pretrained(checkpoint)
                p.save_pretrained(checkpoint)
                dump(checkpoint/'run.json', dict(**config, epoch=epoch, metrics=metrics))
                torch.save(dict(optimizer=optimizer.state_dict(), epoch=epoch, torch_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state_all(), python_rng=random.getstate(),
                                numpy_rng=np.random.get_state()), checkpoint/'training-state.pt')
            with (args.output/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(metrics)+'\n')
            print(json.dumps(metrics), flush=True)
        if world > 1:
            dist.barrier()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'train'])
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--eval-batch-size', type=int, default=16)
    p.add_argument('--accumulation', type=int, default=1)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    rank, world, device = setup()
    (prepare if args.mode == 'prepare' else train)(args, rank, world, device)
    if world > 1:
        dist.destroy_process_group()
