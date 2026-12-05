"""One-seed camera-only ViT DAgger, with retained failed-state labels and audited history."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from clean_room_env.actions import DISCRETE_ACTIONS
from clean_room_env.browser import BrowserSession, decode_data_url
from .collect import dump
from .config import experiment_gpus, runtime_root, selection_key
from .data import Episodes, PREPROCESS, MODEL, stitch, tile
from .train import make_model, validate
from .ppo import normalize, aggregate_episodes
from .ppo_env import Rooms, Room
from .task import garment_count, by_item_count

TEACHER = Path(__file__).with_name('dagger_teacher.js').read_text()


def setup():
    if not torch.cuda.is_available() or int(os.environ.get('WORLD_SIZE', 1)) != 1:
        raise RuntimeError('DAgger requires one training process on a visible CUDA device')
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    return torch.device('cuda:0')


def load_actor(checkpoint, device):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['preprocess'] != PREPROCESS or state['actions'] != DISCRETE_ACTIONS:
        raise ValueError('checkpoint contract changed')
    model = make_model().to(device)
    model.load_state_dict(state['model'])
    return model.eval(), state


def padded_history(values):
    return [values[0]]*(4-len(values)) + list(values)


class CachedCameraRoom(Room):
    """Cache only exact image decoding/stitching; actions and simulator steps are unchanged."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.reset_image_cache()

    def reset_image_cache(self):
        self.frame_cache={}
        self.grid_cache={}
        self.frame_keys=deque(maxlen=4)

    async def reset(self,seed=None):
        self.reset_image_cache()
        return await super().reset(seed)

    def image(self,data_url):
        if data_url not in self.frame_cache:
            rgb=decode_data_url(data_url)
            self.frame_cache[data_url]=(rgb,Image.fromarray(rgb))
        self.rgb,pil=self.frame_cache[data_url]
        self.history.frames.append(pil)
        self.frame_keys.append(data_url)
        key=tuple(padded_history(self.frame_keys))
        if key not in self.grid_cache:
            self.grid_cache[key]=np.asarray(stitch(list(self.history.frames))).transpose(2,0,1).copy()
        return self.grid_cache[key]


def hash_image(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


class FrameStore:
    def __init__(self, root):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.images = {}

    def add(self, image):
        image = tile(image)
        key = hash_image(image)
        path = self.root/f'{key}.png'
        if not path.exists():
            image.save(path)
        self.images[key] = image
        return key

    def get(self, key):
        if key not in self.images:
            with Image.open(self.root/f'{key}.png') as image:
                self.images[key] = image.convert('RGB').copy()
        return self.images[key]

    def composite(self, keys):
        image = stitch([self.get(key) for key in keys])
        return torch.from_numpy(np.asarray(image).transpose(2,0,1).copy())


class CollectionRoom:
    def __init__(self, args, index, frame_store, train_seeds):
        self.garments, self.min_garments = args.garments, args.min_garments
        self.max_steps = args.max_steps
        self.session = BrowserSession(args.url+'/?batch=1&collect=1')
        self.rng = random.Random(args.seed+1009*index)
        self.store, self.seeds = frame_store, train_seeds
        self.paths = deque(maxlen=4)
        self.index = index
        self.episode = 0
        self.steps = 0
        self.rejected = 0
        self.seed = None

    async def start(self):
        await self.session.start()
        installed = await self.session.evaluate(TEACHER)
        assert installed['installed'] and installed['camera'] == 'robot_camera'

    async def reset(self, seed=None):
        self.seed = self.rng.choice(self.seeds) if seed is None else seed
        self.paths.clear()
        self.steps = self.rejected = 0
        self.episode += 1
        await self.session.evaluate('''p => {
          window.sim.reset(p.seed,p.count);window.daggerTeacher.reset();
        }''',dict(seed=self.seed,count=garment_count(self.seed,self.garments,self.min_garments)))

    async def observe(self):
        sample = await self.session.evaluate('''() => ({
          frame: window.sim.captureRobotFrame(), teacher: window.daggerTeacher.label()
        })''')
        key = self.store.add(Image.fromarray(decode_data_url(sample['frame'])))
        self.paths.append(key)
        history = padded_history(self.paths)
        action = sample['teacher'].pop('action')
        if action not in DISCRETE_ACTIONS:
            raise RuntimeError(f'invalid teacher action: {action}')
        return history, DISCRETE_ACTIONS.index(action), sample['teacher']

    async def act(self, action, max_steps=None):
        max_steps = self.max_steps if max_steps is None else max_steps
        result = await self.session.evaluate('''a => {
          const outcome=window.sim.act(a);
          return {outcome,progress:window.sim.task()};
        }''',DISCRETE_ACTIONS[action])
        self.steps += 1
        self.rejected += result['outcome']['status']=='rejected'
        ended = result['progress']['complete'] or self.steps >= max_steps
        episode = None
        if ended:
            episode = dict(seed=self.seed, steps=self.steps, success=result['progress']['complete'],
                           rejected=self.rejected, correct=result['progress']['correct'],
                           total=result['progress']['total'])
            await self.reset()
        return result, episode

    async def close(self):
        await self.session.close()


async def teacher_smoke(args, store, seeds):
    rooms = [CollectionRoom(args,i,store,seeds) for i in range(args.envs)]
    await asyncio.gather(*(r.start() for r in rooms))
    episodes, reasons = [], Counter()
    try:
        # Fixed training-only scenes, expert execution throughout; check search and recovery interface.
        for offset in range(0,16,len(rooms)):
            batch = rooms[:min(len(rooms),16-offset)]
            await asyncio.gather(*(r.reset(seeds[offset+i]) for i,r in enumerate(batch)))
            active = list(batch)
            while active:
                samples = await asyncio.gather(*(r.observe() for r in active))
                for _,_,meta in samples:
                    reasons[meta['reason']] += 1
                results = await asyncio.gather(*(r.act(y) for r,(_,y,_) in zip(active,samples)))
                remaining=[]
                for room,(_,episode) in zip(active,results):
                    if episode:
                        episodes.append(episode)
                    else:
                        remaining.append(room)
                active=remaining
    finally:
        await asyncio.gather(*(r.close() for r in rooms))
    report=dict(episodes=episodes, successes=sum(e['success'] for e in episodes),
                reasons=dict(reasons), scenes=len(episodes), queries=sum(reasons.values()),
                by_item_count=by_item_count(episodes))
    dump(args.output/'teacher-smoke.json',report)
    print(json.dumps(dict(stage='teacher-smoke',successes=report['successes'],episodes=len(episodes))),flush=True)
    if report['successes'] < 8 or any(r['successes'] == 0 for r in report['by_item_count'].values()):
        raise RuntimeError('inspection expert failed to complete at least half of the 16 training smoke scenes')
    return report


@torch.inference_mode()
def infer(model, images, device):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return model(normalize(np.stack(images),device)).argmax(1).cpu().tolist()


async def collect(args, model, store, seeds, round_id, beta, device):
    model.eval()
    rooms=[CollectionRoom(args,i+round_id*97,store,seeds) for i in range(args.envs)]
    await asyncio.gather(*(r.start() for r in rooms))
    await asyncio.gather(*(r.reset() for r in rooms))
    rng=random.Random(args.seed+round_id*10007)
    rows, episodes, reasons=[],[],Counter()
    interventions=disagreements=0
    directory=args.output/f'round-{round_id:02d}'
    directory.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    try:
        with (directory/'labels.jsonl').open('w') as labels, (directory/'teacher-debug.jsonl').open('w') as debug:
            while len(rows)<args.queries:
                active=rooms[:min(len(rooms),args.queries-len(rows))]
                samples=await asyncio.gather(*(r.observe() for r in active))
                student=infer(model,[store.composite(h).numpy() for h,_,_ in samples],device)
                actions=[]
                for room,(history,label,meta),pred in zip(active,samples,student):
                    expert_exec=rng.random()<beta
                    executed=label if expert_exec else pred
                    row=dict(frames=history,action_id=label,round=round_id,
                             episode=f'r{round_id}-w{room.index}-e{room.episode}',seed=room.seed,step=room.steps,
                             student_action=pred,executed_action=executed,expert_executed=expert_exec)
                    rows.append(row)
                    labels.write(json.dumps(row)+'\n')
                    debug.write(json.dumps(dict(query=len(rows)-1,**meta))+'\n')
                    interventions+=expert_exec
                    disagreements+=pred!=label
                    reasons[meta['reason']]+=1
                    actions.append(executed)
                results=await asyncio.gather(*(r.act(a) for r,a in zip(active,actions)))
                for result,episode in results:
                    if episode:
                        episodes.append(episode)
                if len(rows)%1000==0:
                    print(json.dumps(dict(stage='collection',round=round_id,queries=len(rows),
                                          seconds=time.perf_counter()-start)),flush=True)
            # Partial episodes and all failure/rejection-state labels stay in the training set.
    finally:
        await asyncio.gather(*(r.close() for r in rooms))
    report=dict(round=round_id,beta=beta,queries=len(rows),executed_expert=interventions,
                disagreements=disagreements,reasons=dict(reasons),episodes=episodes,
                successes=sum(e['success'] for e in episodes),seconds=time.perf_counter()-start,
                unfinished_episodes=len(rooms), failed_episode_labels_retained=True)
    dump(directory/'collection.json',report)
    return rows


def group_labels(rows):
    groups=defaultdict(Counter)
    for row in rows:
        groups[tuple(row['frames'])][int(row['action_id'])]+=1
    return groups


def ambiguity(groups):
    return dict(unique_observations=len(groups), queries=sum(sum(c.values()) for c in groups.values()),
                conflicting_observations=sum(len(c)>1 for c in groups.values()),
                unavoidable_query_errors=sum(sum(c.values())-max(c.values()) for c in groups.values()),
                conflicting_examples=[dict(frames=list(k),counts=dict(v)) for k,v in groups.items() if len(v)>1][:50])


def build_bank(groups,store):
    keys=list(groups)
    pixels=torch.stack([store.composite(k) for k in keys])
    targets=torch.zeros(len(keys),13)
    for i,key in enumerate(keys):
        counts=groups[key]
        for action,count in counts.items():
            targets[i,action]=count/sum(counts.values())
    return pixels,targets


def retrain(args,model,optimizer,original_rows,aggregated,store,round_id,device):
    original=group_labels(original_rows)
    new=group_labels(aggregated)
    dump(args.output/f'round-{round_id:02d}'/'ambiguity.json',dict(
        original=ambiguity(original),new=ambiguity(new),combined=ambiguity(group_labels(original_rows+aggregated))))
    old_x,old_y=build_bank(original,store)
    new_x,new_y=build_bank(new,store)
    # Sampling unique observations prevents repeated rejected-state loops dominating the loss.
    # Conflicting labels are retained as their empirical distribution, not arbitrarily resolved.
    rng=np.random.default_rng(args.seed+round_id*313)
    model.train()
    losses=[]
    start=time.perf_counter()
    for step in range(args.updates):
        half=args.batch_size//2
        oi=rng.integers(len(old_x),size=half)
        ni=rng.integers(len(new_x),size=args.batch_size-half)
        images=torch.cat([old_x[oi],new_x[ni]]).to(device)
        targets=torch.cat([old_y[oi],new_y[ni]]).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(normalize(images,device))
            loss=-(targets*torch.nn.functional.log_softmax(logits.float(),dim=1)).sum(1).mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise RuntimeError('non-finite DAgger training loss or gradients')
        optimizer.step()
        losses.append(loss.item())
        if (step+1)%250==0:
            print(json.dumps(dict(stage='retraining',round=round_id,update=step+1,
                                  loss=float(np.mean(losses[-250:])))),flush=True)
    model.eval()
    return dict(updates=args.updates,mean_loss=float(np.mean(losses)),last_100_loss=float(np.mean(losses[-100:])),
                seconds=time.perf_counter()-start,original_groups=len(original),recovery_groups=len(new),
                peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)


def evaluation_command(args,checkpoint,output,seeds,gpu,videos=False):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),
             CLEAN_ROOM_EXPERIMENT_GPUS=','.join(experiment_gpus()))
    output.mkdir(parents=True,exist_ok=True)
    seed_file=output/'seeds.json'
    dump(seed_file,seeds)
    # Reuse the current interpreter, including its virtual environment.
    cmd=[sys.executable,'-m','clean_room_env.learning.dagger','eval',
         '--checkpoint',str(checkpoint.resolve()),'--output',str(output.resolve()),'--url',args.url,
         '--seeds-file',str(seed_file.resolve()),'--envs',str(args.envs),
         '--garments',str(args.garments),'--max-steps',str(args.max_steps)]
    if args.min_garments is not None: cmd += ['--min-garments',str(args.min_garments)]
    if videos: cmd+=['--videos']
    with (output/'run.log').open('w') as f:
        subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    return json.loads((output/'results.json').read_text())


async def eval_main(args,device):
    seeds=json.loads(args.seeds_file.read_text())
    model,checkpoint=load_actor(args.checkpoint,device)
    train_seeds={int(ep.rsplit('-',1)[1]) for ep in checkpoint['splits']['splits']['train']}
    if train_seeds.intersection(seeds): raise ValueError('evaluation overlaps training')
    rooms=Rooms(args.envs,args.url,args.max_steps,seeds,42,args.garments,args.min_garments)
    rooms.envs=[CachedCameraRoom(args.url,args.max_steps,seeds,42+i*997,args.garments,args.min_garments) for i in range(args.envs)]
    await rooms.start()
    episodes=[]
    latencies=[]
    policy_latencies=[]
    saved=set()
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        for offset in range(0,len(seeds),len(rooms.envs)):
            chunk=seeds[offset:offset+len(rooms.envs)]
            envs=rooms.envs[:len(chunk)]
            observations=await asyncio.gather(*(env.reset(seed) for env,seed in zip(envs,chunk)))
            active=list(range(len(chunk)))
            frames={i:[] for i in active}
            records={i:[] for i in active}
            while active:
                with torch.inference_mode():
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    x=normalize(np.stack([observations[i] for i in active]),device)
                    torch.cuda.synchronize()
                    forward=time.perf_counter()
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        actions=model(x).argmax(1).cpu().tolist()
                    torch.cuda.synchronize()
                    latencies.append(dict(ms=(time.perf_counter()-forward)*1000,batch=len(active)))
                    policy_latencies.append((time.perf_counter()-start)*1000)
                if args.videos:
                    for i in active: frames[i].append(envs[i].rgb.copy())
                results=await asyncio.gather(*(envs[i].step(action,autoreset=False) for i,action in zip(active,actions)))
                remaining=[]
                for i,action,result in zip(active,actions,results):
                    observations[i]=result['image']
                    records[i].append(dict(step=len(records[i]),action_id=action,outcome=result['outcome'],
                                           progress=result['progress'],stages=result['stages']))
                    episode=result['episode']
                    if episode is None:
                        remaining.append(i)
                    else:
                        mode='success' if episode['success'] else 'failure'
                        if args.videos and mode not in saved:
                            frames[i].append(envs[i].rgb.copy())
                            filename=f'{mode}-seed-{episode["seed"]}.mp4'
                            imageio.mimsave(args.output/filename,frames[i],fps=6,macro_block_size=1)
                            episode['video']=filename
                            saved.add(mode)
                        episodes.append(episode)
                        dump(args.output/f'seed-{episode["seed"]}.json',dict(**episode,actions=records[i]))
                        print(json.dumps(episode),flush=True)
                active=remaining
    finally:
        await rooms.close()
    report=dict(checkpoint=str(args.checkpoint.resolve()),seeds=seeds,results=episodes,
                epoch=checkpoint['epoch'],max_steps=args.max_steps,garments=args.garments,min_garments=args.min_garments,**aggregate_episodes(episodes),
                latency=dict(scope='batched forward includes argmax and transfer of actions; no browser capture',
                             mean_batch_ms=float(np.mean([r['ms'] for r in latencies])),calls=latencies),
                gpu=torch.cuda.get_device_name())
    dump(args.output/'results.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in {'results','latency'}}),flush=True)


def validation_shards(seeds,batch_size=8,workers=4):
    batches=[seeds[i:i+batch_size] for i in range(0,len(seeds),batch_size)]
    return [[seed for batch in batches[gpu::workers] for seed in batch] for gpu in range(workers)]


def distributed_validation(args):
    seeds=json.loads(args.seeds_file.read_text())
    gpus=experiment_gpus()
    shards=validation_shards(seeds,args.envs,len(gpus))
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        jobs=[pool.submit(evaluation_command,args,args.checkpoint,args.output/f'worker-{gpu}',
                          shard,gpus[gpu],args.videos) for gpu,shard in enumerate(shards) if shard]
        reports=[job.result() for job in jobs]
    by_seed={e['seed']:e for report in reports for e in report['results']}
    assert set(by_seed)==set(seeds) and sum(len(r['results']) for r in reports)==len(seeds)
    episodes=[by_seed[seed] for seed in seeds]
    report=dict(checkpoint=str(args.checkpoint.resolve()),seeds=seeds,results=episodes,
                epoch=reports[0]['epoch'],max_steps=args.max_steps,garments=args.garments,min_garments=args.min_garments,**aggregate_episodes(episodes),
                evaluation_parallelism=len(gpus),preserves_original_eight_scene_batches=True)
    dump(args.output/'results.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)


def paired_comparison(dagger,baseline):
    a={e['seed']:e for e in dagger}
    b={e['seed']:e for e in baseline}
    assert set(a)==set(b)
    differences=np.array([int(a[s]['success'])-int(b[s]['success']) for s in sorted(a)])
    rng=np.random.default_rng(42)
    samples=differences[rng.integers(len(a),size=(20000,len(a)))].mean(1)
    wins,losses=int((differences>0).sum()),int((differences<0).sum())
    n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return dict(difference=float(differences.mean()),bootstrap_95ci=np.quantile(samples,[.025,.975]).tolist(),
                dagger_only=wins,baseline_only=losses,mcnemar_p=p)


async def train_main(args,device):
    if (args.output/'config.json').exists() and not args.resume:
        raise ValueError('choose a new experiment directory or resume the same preflight')
    if args.resume and list(args.output.glob('round-*/policy.pt')):
        raise ValueError('preflight resume is permitted only before any training checkpoint exists')
    args.output.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    model,initial=load_actor(args.checkpoint,device)
    metadata=json.loads((args.data/'dataset.json').read_text())
    train_seeds=[int(ep.rsplit('-',1)[1]) for ep in metadata['splits']['train']]
    val_seeds=[int(ep.rsplit('-',1)[1]) for ep in metadata['splits']['val']]
    final_seeds=list(range(args.final_seed_start,args.final_seed_start+200))
    assert not(set(train_seeds)&set(val_seeds) or set(train_seeds+val_seeds)&set(final_seeds))
    config=dict(garments=args.garments,min_garments=args.min_garments,max_steps=args.max_steps,seed=args.seed,initial_checkpoint=str(args.checkpoint.resolve()),rounds=4,
                beta=[.8,.5,.2,0.],queries_per_round=args.queries,updates_per_round=args.updates,
                batch_size=args.batch_size,lr=args.lr,training_seeds=train_seeds,validation_seeds=val_seeds,
                final_seeds=final_seeds,physical_gpus=experiment_gpus(),architecture=MODEL,preprocess=PREPROCESS,
                actions=DISCRETE_ACTIONS,teacher='visibility-gated inspection expert v3',
                teacher_sha256=hashlib.sha256(TEACHER.encode()).hexdigest(),
                original_fraction=.5,new_sampling='uniform unique histories with empirical soft targets',
                original_sampling='uniform unique histories with empirical soft targets',
                failure_data_retained=True,ordinary_extra_data_control=False,training_seeds_count=1,
                torch=torch.__version__,parameters=sum(p.numel() for p in model.parameters()))
    if args.resume and (args.output/'config.json').exists():
        if json.loads((args.output/'config.json').read_text()) != config:
            raise ValueError('preflight configuration differs')
    else:
        dump(args.output/'config.json',config)
    def status(stage,**extra):
        value=dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
        dump(args.output/'status.json',value);print(json.dumps(value),flush=True)
    store=FrameStore(args.output/'frames')
    status('teacher-smoke')
    if not (args.resume and (args.output/'teacher-smoke.json').exists()):
        await teacher_smoke(args,store,train_seeds)
    if args.smoke_only:
        status('teacher-smoke-complete');return
    original_rows=[]
    original_frames={}
    if args.resume and (args.output/'original-rows.json').exists():
        original_rows=json.loads((args.output/'original-rows.json').read_text())
    else:
        status('preparing-original-data')
        for paths,label in Episodes(args.data,'train').examples:
            keys=[]
            for path in paths:
                if path not in original_frames:
                    with Image.open(path) as image: original_frames[path]=store.add(image)
                keys.append(original_frames[path])
            original_rows.append(dict(frames=keys,action_id=label))
        dump(args.output/'original-rows.json',original_rows)
    dump(args.output/'original-ambiguity.json',ambiguity(group_labels(original_rows)))
    # Fixed checkpoint and unmodified expert-labeled validation set remain separate from recovery training.
    val_loader=DataLoader(Episodes(args.data,'val'),batch_size=128,num_workers=0)
    initial_accuracy=validate(model,val_loader,device)
    status('baseline-validation')
    baseline_val=evaluation_command(args,args.checkpoint,args.output/'validation-initial',val_seeds,experiment_gpus()[-1])
    best=baseline_val
    candidates=[baseline_val]
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    aggregated=[]
    for round_id,beta in enumerate(config['beta'],1):
        status('collection',round=round_id,beta=beta)
        rows=await collect(args,model,store,train_seeds,round_id,beta,device)
        aggregated.extend(rows)
        status('retraining',round=round_id,labels=len(aggregated))
        metrics=retrain(args,model,optimizer,original_rows,aggregated,store,round_id,device)
        metrics['original_validation_actions']=validate(model,val_loader,device)
        checkpoint=args.output/f'round-{round_id:02d}'/'policy.pt'
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=40+round_id,
                        architecture=MODEL,preprocess=PREPROCESS,actions=DISCRETE_ACTIONS,
                        splits=metadata,metrics=metrics,dagger_round=round_id,config=config,
                        rng=dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())),checkpoint)
        dump(checkpoint.parent/'training.json',metrics)
        status('validation',round=round_id)
        report=evaluation_command(args,checkpoint,args.output/f'validation-round-{round_id:02d}',val_seeds,experiment_gpus()[-1])
        candidates.append(report)
        if selection_key(report)>selection_key(best): best=report
        dump(args.output/'selection.json',dict(checkpoint=best['checkpoint'],candidates=candidates,
             rule='completion, correct fraction, lower rejection, earlier checkpoint; includes frozen initial checkpoint'))
    selected=Path(best['checkpoint'])
    if args.skip_final_evaluation:
        status('training-complete',selected=str(selected))
        return
    # All validation candidates have now been fixed. Only now run the shared final scenes.
    status('final-evaluation',selected=str(selected))
    final_reports={}
    for label,checkpoint in [('dagger',selected),('imitation',args.checkpoint)]:
        gpus=experiment_gpus()
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures=[pool.submit(evaluation_command,args,checkpoint,args.output/'final'/label/f'shard-{i}',
                                 final_seeds[i*len(final_seeds)//len(gpus):(i+1)*len(final_seeds)//len(gpus)],gpu,True)
                     for i,gpu in enumerate(gpus) if (i+1)*len(final_seeds)//len(gpus)>i*len(final_seeds)//len(gpus)]
            reports=[future.result() for future in futures]
        episodes=sorted([e for r in reports for e in r['results']],key=lambda e:e['seed'])
        assert [e['seed'] for e in episodes]==final_seeds
        final_reports[label]=dict(checkpoint=str(checkpoint.resolve()),results=episodes,**aggregate_episodes(episodes))
        dump(args.output/'final'/label/'results.json',final_reports[label])
        status('final-model-complete',model=label,completion=final_reports[label]['completion_rate'])
    selected_state=torch.load(selected,map_location='cpu',weights_only=False)
    selected_accuracy=(initial_accuracy if selected.resolve()==args.checkpoint.resolve() else
                       selected_state['metrics']['original_validation_actions'])
    result=dict(config=config,selected_checkpoint=str(selected),selected_round=selected_state.get('dagger_round',0),
                validation=candidates,initial_action_validation=initial_accuracy,
                selected_action_validation=selected_accuracy,final=final_reports,
                paired=paired_comparison(final_reports['dagger']['results'],final_reports['imitation']['results']),
                label_audit=json.loads((args.output/'round-04'/'ambiguity.json').read_text()),
                total_training_queries=len(aggregated),smoke_queries=json.loads((args.output/'teacher-smoke.json').read_text())['queries'])
    dump(args.output/'results.json',result)
    status('complete',selected_round=result['selected_round'],dagger=final_reports['dagger']['completion_rate'],
           baseline=final_reports['imitation']['completion_rate'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','eval'])
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--url',default='http://127.0.0.1:5173')
    p.add_argument('--data',type=Path,default=runtime_root()/'data/expert-300')
    p.add_argument('--garments',type=int,default=1)
    p.add_argument('--min-garments',type=int)
    p.add_argument('--max-steps',type=int,default=256)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--queries',type=int,default=5000)
    p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--envs',type=int,default=8)
    p.add_argument('--final-seed-start',type=int,default=400000)
    p.add_argument('--seeds-file',type=Path)
    p.add_argument('--videos',action='store_true')
    p.add_argument('--skip-final-evaluation',action='store_true')
    p.add_argument('--smoke-only',action='store_true')
    p.add_argument('--resume',action='store_true',help='resume only a failed preflight before training starts')
    args=p.parse_args()
    if args.smoke_only:
        args.output.mkdir(parents=True,exist_ok=True)
        metadata=json.loads((args.data/'dataset.json').read_text())
        seeds=[int(ep.rsplit('-',1)[1]) for ep in metadata['splits']['train']]
        asyncio.run(teacher_smoke(args,FrameStore(args.output/'frames'),seeds))
    elif args.checkpoint is None:
        p.error('--checkpoint is required except for --smoke-only')
    elif (args.mode=='eval' and len(json.loads(args.seeds_file.read_text()))==60
            and len(experiment_gpus())>1):
        distributed_validation(args)
    else:
        device=setup()
        asyncio.run((train_main if args.mode=='train' else eval_main)(args,device))
