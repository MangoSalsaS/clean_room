from __future__ import annotations

import argparse
import asyncio
import json
import time
import hashlib
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from clean_room_env.actions import DISCRETE_ACTIONS
from clean_room_env.browser import BrowserSession, decode_data_url
from .collect import dump
from .metrics import completion_interval
from .task import garment_count, by_item_count
from .data import FrameHistory, PREPROCESS
from .train import make_model


async def evaluate(args):
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    smol = args.checkpoint.is_dir()
    if smol:
        from .smolvlm import SmolPolicy
        policy = SmolPolicy(args.checkpoint, device)
        checkpoint = policy.config
        model = policy.model
    else:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if checkpoint['preprocess'] != PREPROCESS or checkpoint['actions'] != DISCRETE_ACTIONS:
            raise ValueError('checkpoint preprocessing or action mapping differs')
        model = make_model().to(device).eval()
        model.load_state_dict(checkpoint['model'])
    args.output.mkdir(parents=True, exist_ok=True)
    # Evaluation page does not expose the expert method.
    session = BrowserSession(args.url + '/?batch=1')
    await session.start()
    latencies, policy_latencies, episodes = [], [], []
    cache_hits = 0
    if args.seeds_file:
        metadata = json.loads(args.seeds_file.read_text())
        seeds = [int(ep.rsplit('-', 1)[1]) for ep in metadata['splits']['val']][:args.episodes]
    else:
        seeds = list(range(args.seed_start, args.seed_start+args.episodes))
    training_seeds = {int(ep.rsplit('-', 1)[1]) for ep in checkpoint['splits']['splits']['train']}
    if training_seeds.intersection(seeds):
        raise ValueError('evaluation seeds overlap training')
    try:
        with torch.inference_mode():
            if smol:
                for _ in range(2):
                    policy.act(Image.new('RGB', (256, 256)))
                policy.reset()
            else:
                for _ in range(5):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        model(torch.zeros(1, 3, 256, 256, device=device))
            torch.cuda.synchronize()
            for i, seed in enumerate(seeds):
                history = FrameHistory()
                history.reset()
                if smol:
                    policy.reset()
                hashes = deque(maxlen=4)
                action_cache = {}
                await session.evaluate('(p) => window.sim.reset(p.seed, p.count)', dict(seed=seed, count=garment_count(seed, args.garments, args.min_garments)))
                records, frames = [], []
                for step in range(args.max_steps):
                    # No state, legality, progress or expert information reaches this policy.
                    frame_url = await session.evaluate('() => window.sim.captureRobotFrame()')
                    image = decode_data_url(frame_url)
                    pil = Image.fromarray(image)
                    hashes.append(hashlib.sha256(image.tobytes()).hexdigest())
                    key = tuple([hashes[0]]*(4-len(hashes))+list(hashes))
                    torch.cuda.synchronize()
                    policy_start = time.perf_counter()
                    if smol:
                        action_id = policy.act(pil, cached_action=action_cache.get(key))
                        if key not in action_cache:
                            latencies.append(policy.inference_ms)
                    else:
                        x = history.add(pil).unsqueeze(0).to(device)
                        if key in action_cache:
                            action_id = action_cache[key]
                        else:
                            torch.cuda.synchronize()
                            start = time.perf_counter()
                            with torch.autocast('cuda', dtype=torch.bfloat16):
                                action_id = model(x).argmax(1).item()
                            torch.cuda.synchronize()
                            latencies.append((time.perf_counter()-start)*1000)
                    if key in action_cache:
                        cache_hits += 1
                    else:
                        torch.cuda.synchronize()
                        policy_latencies.append((time.perf_counter()-policy_start)*1000)
                    action_cache[key] = action_id
                    result = await session.evaluate('''(action) => {
                        const outcome = window.sim.act(action);
                        return {outcome, progress: window.sim.task()};
                    }''', DISCRETE_ACTIONS[action_id])
                    records.append(dict(step=step, action_id=action_id, **result))
                    if i < args.videos:
                        frames.append(image)
                    if result['progress']['complete']:
                        if i < args.videos:
                            frames.append(decode_data_url(await session.evaluate('() => window.sim.captureRobotFrame()')))
                        break
                progress = result['progress']
                rejected = sum(r['outcome']['status']=='rejected' for r in records)
                episode = dict(seed=seed, success=progress['complete'], steps=len(records), rejected=rejected,
                               correct=progress['correct'], total=progress['total'])
                episodes.append(episode)
                dump(args.output/f'seed-{seed}.json', dict(**episode, actions=records))
                if frames:
                    imageio.mimsave(args.output/f'seed-{seed}.mp4', frames, fps=6, macro_block_size=1)
                print(json.dumps(episode), flush=True)
    finally:
        await session.close()
    successes = [e for e in episodes if e['success']]
    n = len(episodes)
    rate = len(successes)/n
    report = dict(checkpoint=str(args.checkpoint.resolve()), epoch=checkpoint['epoch'], episodes=n,
                  seeds=seeds, garments=args.garments, min_garments=args.min_garments, max_steps=args.max_steps,
                  by_item_count=by_item_count(episodes),
                  completion_rate=rate, completion_95ci=completion_interval(len(successes), n),
                  correct_fraction=sum(e['correct'] for e in episodes)/sum(e['total'] for e in episodes),
                  steps_per_success=float(np.mean([e['steps'] for e in successes])) if successes else None,
                  rejected_fraction=sum(e['rejected'] for e in episodes)/sum(e['steps'] for e in episodes),
                  inference_ms=dict(mean=float(np.mean(latencies)), p50=float(np.median(latencies)), p95=float(np.percentile(latencies,95))),
                  policy_ms=dict(mean=float(np.mean(policy_latencies)), p95=float(np.percentile(policy_latencies,95))),
                  exact_observation_cache_hits=cache_hits,
                  latency_scope='uncached calls only; inference excludes preprocessing, policy includes preprocessing; both exclude browser capture',
                  policy='smolvlm' if smol else 'vit',
                  parameters=sum(p.numel() for p in model.parameters()), gpu=torch.cuda.get_device_name(),
                  results=episodes)
    dump(args.output/'results.json', report)
    dump(args.output/'latencies.json', dict(inference_ms=latencies, policy_ms=policy_latencies))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--url', default='http://127.0.0.1:5173')
    p.add_argument('--episodes', type=int, default=30)
    p.add_argument('--seed-start', type=int, default=100000)
    p.add_argument('--seeds-file', type=Path)
    p.add_argument('--garments', type=int, default=1)
    p.add_argument('--min-garments', type=int)
    p.add_argument('--max-steps', type=int, default=256)
    p.add_argument('--videos', type=int, default=3)
    asyncio.run(evaluate(p.parse_args()))
