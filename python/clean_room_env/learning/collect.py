from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from clean_room_env.actions import DISCRETE_ACTIONS, action_to_int
from clean_room_env.browser import BrowserSession, decode_data_url
from .data import PREPROCESS
from .task import garment_count, stratified_splits


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


async def worker(args, seeds):
    session = BrowserSession(args.url + '/?batch=1&collect=1')
    await session.start()
    try:
        for seed in seeds:
            name = f'episodes/seed-{seed:06d}'
            directory = args.output / name
            if (directory / 'summary.json').exists():
                continue
            directory.mkdir(parents=True, exist_ok=True)
            await session.evaluate('(p) => window.sim.reset(p.seed, p.count)', dict(seed=seed, count=garment_count(seed, args.garments, args.min_garments)))
            garments = await session.evaluate("() => Object.values(window.sim.debugState().garments).map(g => ({category:g.category, variant:g.variant, color:g.appearance.colorId, location:g.location.kind}))")
            records = []
            start = time.perf_counter()
            for step in range(args.max_steps):
                # Capture the pre-action image and obtain the expert label atomically.
                sample = await session.evaluate('''() => {
                    const frame = window.sim.captureRobotFrame();
                    const action = window.sim.expertAction();
                    if (!action) return null;
                    const outcome = window.sim.act(action);
                    return {frame, action, outcome, progress: window.sim.task()};
                }''')
                if sample is None:
                    break
                relative = f'{name}/{step:04d}.png'
                Image.fromarray(decode_data_url(sample['frame'])).save(args.output / relative)
                records.append(dict(episode_id=name, seed=seed, step=step, frame=relative,
                                    action_id=action_to_int(sample['action']), action=sample['action'],
                                    outcome=sample['outcome']))
                if sample['progress']['complete']:
                    break
            progress = await session.evaluate('() => window.sim.task()')
            success = progress['complete']
            for record in records:
                record['final_success'] = success
            (directory / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
            summary = dict(seed=seed, garments=garments, item_count=len(garments), steps=len(records), success=success, progress=progress,
                           rejected=sum(r['outcome']['status'] == 'rejected' for r in records),
                           seconds=time.perf_counter() - start,
                           stop_reason='complete' if success else ('step_limit' if len(records) == args.max_steps else 'expert_stopped'))
            dump(directory / 'summary.json', summary)
            print(json.dumps(summary), flush=True)
    finally:
        await session.close()


async def smoke(args):
    session = BrowserSession(args.url + '/?batch=1&collect=1')
    await session.start()
    try:
        async def reset():
            await session.evaluate('() => window.sim.reset(123, 1)')
            return await session.evaluate('''() => ({digest: window.sim.digest(),
              frame: window.sim.captureRobotFrame(), action: window.sim.expertAction(),
              gl: document.querySelector('#robot-scene').getContext('webgl2').getParameter(7937)})''')
        a, b = await reset(), await reset()
        image = decode_data_url(a['frame'])
        assert a['digest'] == b['digest'] and a['frame'] == b['frame']
        assert image.std() > 10 and np.unique(image.reshape(-1, 3), axis=0).shape[0] > 100
        outcome = await session.evaluate('(a) => window.sim.act(a)', a['action'])
        assert outcome['status'] == 'accepted'
        Image.fromarray(image).save(args.output / 'smoke.png')
        dump(args.output / 'smoke.json', dict(deterministic=True, nonblank=True,
              shape=list(image.shape), pixel_std=float(image.std()), renderer=a['gl'], outcome=outcome))
        return await session.evaluate('() => window.sim.clothingCatalog()')
    finally:
        await session.close()


async def main(args):
    garment_count(args.seed_start, args.garments, args.min_garments)
    if args.workers < 1 or args.max_steps < 1 or args.episodes < 2:
        raise ValueError('workers and max_steps must be positive; need at least two episodes')
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = await smoke(args)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    splits = stratified_splits(seeds, args.garments, args.min_garments)
    metadata = dict(version=2, catalog=catalog, actions=DISCRETE_ACTIONS, preprocess=PREPROCESS,
                    garments=args.garments, min_garments=args.min_garments, max_steps=args.max_steps,
                    count_rule='minimum + seed % (maximum - minimum + 1)',
                    splits={s: [f'episodes/seed-{seed:06d}' for seed in ids] for s, ids in splits.items()},
                    seed_start=args.seed_start, episodes=args.episodes)
    path = args.output / 'dataset.json'
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError('existing dataset configuration differs; choose another output')
    dump(path, metadata)
    if (args.output/'collection.json').exists() and all(
        (args.output/ep/'summary.json').exists() for eps in metadata['splits'].values() for ep in eps
    ):
        print(json.dumps(dict(stage='collection-already-complete', output=str(args.output))), flush=True)
        return
    start = time.perf_counter()
    await asyncio.gather(*(worker(args, seeds[i::args.workers]) for i in range(args.workers)))
    summaries = [json.loads(p.read_text()) for p in args.output.glob('episodes/*/summary.json')]
    total = sum(s['steps'] for s in summaries)
    dump(args.output / 'collection.json', dict(episodes=len(summaries), frames=total,
         successful=sum(s['success'] for s in summaries), rejected=sum(s['rejected'] for s in summaries),
         wall_seconds=time.perf_counter() - start, bytes=sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file()),
         split_frames={split: sum(json.loads((args.output / ep / 'summary.json').read_text())['steps']
                                  for ep in eps) for split, eps in metadata['splits'].items()}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:5173')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=300)
    p.add_argument('--seed-start', type=int, default=1000)
    p.add_argument('--garments', type=int, default=1)
    p.add_argument('--min-garments', type=int, help='balance counts from this minimum through --garments')
    p.add_argument('--max-steps', type=int, default=256)
    p.add_argument('--workers', type=int, default=4)
    asyncio.run(main(p.parse_args()))
