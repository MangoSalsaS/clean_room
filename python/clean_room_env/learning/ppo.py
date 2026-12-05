"""Single-node PPO fine tuning on the configured visible GPUs.

Images alone enter both actor and critic. Environment GT supplies rewards/stops.
Rollout storage is uint8 in RAM; checkpoints and episode metrics stay local.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.distributions import Categorical
from torch.nn.parallel import DistributedDataParallel as DDP

from clean_room_env.actions import DISCRETE_ACTIONS
from .collect import dump
from .metrics import completion_interval
from .data import MODEL, PREPROCESS
from .ppo_env import REWARDS, Rooms
from .ppo_progress import stage_metrics
from .ppo_resume import continuation_multiplier, restore_optimizer
from .train import make_model


class ActorCritic(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.critic = nn.Linear(actor.num_features, 1)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)

    def forward(self, images):
        features = self.actor.forward_head(self.actor.forward_features(images), pre_logits=True)
        return self.actor.head(features).float(), self.critic(features).squeeze(-1).float()


def normalize(images, device):
    x = torch.as_tensor(images, device=device).float().div_(255.)
    mean = x.new_tensor(PREPROCESS['mean'])[None, :, None, None]
    std = x.new_tensor(PREPROCESS['std'])[None, :, None, None]
    return (x-mean)/std


def compute_gae(rewards, values, next_values, terminated, truncated, gamma=0.99, lam=0.95):
    """Bootstrap timeouts from the final image, but never trace across a reset."""
    advantages = torch.zeros_like(values)
    last = torch.zeros_like(values[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (~terminated[t]).float() * next_values[t] - values[t]
        last = delta + gamma * lam * (~(terminated[t] | truncated[t])).float() * last
        advantages[t] = last
    return advantages, advantages + values


def validate_devices():
    selected = os.environ.get('CLEAN_ROOM_PPO_GPUS', os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    expected = subprocess.check_output(['nvidia-smi', '--id='+selected, '--query-gpu=uuid',
                                        '--format=csv,noheader'], text=True).strip().splitlines()
    actual = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if actual != expected:
        raise RuntimeError('launch PPO through tools/run-ppo.sh to bind the configured GPU UUIDs')
    if torch.cuda.device_count() != len(expected) or int(os.environ.get('GROUP_WORLD_SIZE', 1)) != 1:
        raise RuntimeError('PPO requires the configured GPUs on a single machine')
    return expected


def policy(raw, images, device):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return raw(normalize(images, device))


def aggregate_episodes(episodes):
    from .task import by_item_count
    n = len(episodes)
    steps = sum(e['steps'] for e in episodes)
    successes = [e for e in episodes if e['success']]
    rate = len(successes)/n if n else 0.
    return dict(by_item_count=by_item_count(episodes), episodes=n, successes=len(successes), completion_rate=rate,
                completion_95ci=completion_interval(len(successes), n),
                correct_fraction=sum(e['correct'] for e in episodes)/sum(e['total'] for e in episodes) if n else 0.,
                rejected_fraction=sum(e['rejected'] for e in episodes)/steps if steps else 0.,
                steps_per_success=float(np.mean([e['steps'] for e in successes])) if successes else None,
                mean_return=float(np.mean([e.get('episode_return', 0.) for e in episodes])) if n else None,
                **stage_metrics(episodes))


async def evaluate(raw, rooms, seeds, device, output, tag, videos=False):
    raw.eval()
    episodes = []
    saved_modes = set()
    for offset in range(0, len(seeds), len(rooms.envs)):
        chunk = seeds[offset:offset+len(rooms.envs)]
        envs = rooms.envs[:len(chunk)]
        observations = await asyncio.gather(*(env.reset(seed) for env, seed in zip(envs, chunk)))
        active = list(range(len(chunk)))
        frames = {i: [] for i in active}
        records = {i: [] for i in active}
        while active:
            with torch.inference_mode():
                logits, _ = policy(raw, np.stack([observations[i] for i in active]), device)
                actions = logits.argmax(1).cpu().tolist()
            if videos:
                for i in active:
                    frames[i].append(envs[i].rgb.copy())
            results = await asyncio.gather(*(envs[i].step(action, autoreset=False) for i, action in zip(active, actions)))
            remaining = []
            for i, action, result in zip(active, actions, results):
                observations[i] = result['image']
                records[i].append(dict(action_id=action, outcome=result['outcome'],
                                       gt_progress=result['progress'], gt_stages=result['stages']))
                if result['episode'] is None:
                    remaining.append(i)
                    continue
                episode = result['episode']
                mode = 'success' if episode['success'] else 'failure'
                if videos and mode not in saved_modes:
                    frames[i].append(envs[i].rgb.copy())
                    name = f"{tag}-{mode}-seed-{episode['seed']}.mp4"
                    imageio.mimsave(output/name, frames[i], fps=6, macro_block_size=1)
                    episode['video'] = name
                    saved_modes.add(mode)
                episodes.append(episode)
                dump(output/f"{tag}-seed-{episode['seed']}.json", dict(**episode, actions=records[i]))
            active = remaining
    return episodes


def gather_objects(value, world):
    if world == 1:
        return [value]
    gathered = [None]*world
    dist.all_gather_object(gathered, value)
    return gathered


def save_checkpoint(path, raw, optimizer, step, update, dataset, args, metrics):
    temporary = path.with_suffix('.partial')
    torch.save(dict(model=raw.actor.state_dict(), actor_critic=raw.state_dict(),
                    optimizer=optimizer.state_dict(), algorithm='PPO', epoch=update, transitions=step,
                    architecture=MODEL, preprocess=PREPROCESS, actions=DISCRETE_ACTIONS, rewards=REWARDS,
                    splits=dataset, metrics=metrics,
                    config={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}), temporary)
    temporary.replace(path)


async def run(args):
    uuids = validate_devices()
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    if world != len(uuids):
        raise RuntimeError('launch one torchrun process per configured GPU')
    if rank == 0 and args.output.exists() and any(args.output.iterdir()):
        raise ValueError('choose a new output directory to preserve previous runs')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    dist.init_process_group('nccl', device_id=device)
    dist.barrier()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    initial = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    resume = torch.load(args.resume, map_location='cpu', weights_only=False) if args.resume else None
    start_step = int(resume['transitions']) if resume else 0
    start_update = int(resume['epoch']) if resume else 0
    if resume:
        if resume.get('algorithm') != 'PPO' or 'actor_critic' not in resume:
            raise ValueError('resume requires a complete PPO actor/critic/optimizer checkpoint')
        if resume['actions'] != DISCRETE_ACTIONS or resume['preprocess'] != PREPROCESS:
            raise ValueError('resume checkpoint action/preprocessing contract differs')
        for key in ['max_steps', 'gamma', 'gae_lambda', 'clip', 'value_clip', 'value_coef',
                    'entropy_coef', 'target_kl', 'max_grad_norm', 'seed', 'garments', 'min_garments']:
            if resume['config'].get(key, 1 if key == 'garments' else None) != getattr(args, key):
                raise ValueError(f'controlled continuation must preserve {key}')
        previous_config = json.loads((args.resume.parent/'config.json').read_text())
        if previous_config['rewards'] != REWARDS:
            raise ValueError('controlled continuation must preserve rewards')
    if initial['actions'] != DISCRETE_ACTIONS or initial['preprocess'] != PREPROCESS:
        raise ValueError('BC checkpoint action/preprocessing contract differs')
    dataset = json.loads(args.data.read_text())
    train_seeds = [int(e.rsplit('-', 1)[1]) for e in dataset['splits']['train']]
    val_seeds = [int(e.rsplit('-', 1)[1]) for e in dataset['splits']['val']][:args.val_episodes]
    final_seeds = list(range(args.final_seed_start, args.final_seed_start+args.final_episodes))
    if set(train_seeds) & (set(val_seeds) | set(final_seeds)) or set(val_seeds) & set(final_seeds):
        raise ValueError('training, validation, final evaluation seeds must be disjoint')
    actor = make_model()
    actor.load_state_dict(initial['model'])
    raw = ActorCritic(actor).to(device).eval()
    if resume:
        raw.load_state_dict(resume['actor_critic'])
    model = DDP(raw, device_ids=[local])
    torch.manual_seed(args.seed+rank*10007)
    # Use separate rates so the initially untrained critic does not demand large actor updates.
    head_parameters = list(raw.actor.head.parameters())
    head_ids = {id(p) for p in head_parameters}
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in raw.actor.parameters() if id(p) not in head_ids], lr=args.lr),
        dict(params=head_parameters, lr=args.head_lr),
        dict(params=raw.critic.parameters(), lr=args.value_lr),
    ], eps=1e-5, weight_decay=0.)
    base_lrs = [g['lr'] for g in optimizer.param_groups]
    resume_verification = restore_optimizer(optimizer, resume) if resume else None
    if resume:
        if not all(torch.equal(value.detach().cpu(), resume['actor_critic'][key])
                   for key, value in raw.state_dict().items()):
            raise ValueError('actor/critic changed during resume or distributed initialization')
        resume_verification.update(actor_critic_verified=True, source_transitions=start_step,
                                   source_update=start_update)
    restored_multipliers = [g['lr']/base for g, base in zip(optimizer.param_groups, base_lrs)]
    additional_steps = args.total_steps-start_step
    batch = args.rollout_steps*args.envs*world
    if additional_steps <= 0 or additional_steps % batch or args.eval_every % batch:
        raise ValueError('total_steps and eval_every must be multiples of the global rollout batch')
    if resume:
        continuation_multiplier(0, additional_steps, restored_multipliers[0], args.warmup_steps,
                                args.peak_lr_multiplier, args.end_lr_multiplier)
    config = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config.update(algorithm='PPO-Clip', physical_gpus=[int(g) if g.isdigit() else g for g in os.environ.get('CLEAN_ROOM_PPO_GPUS', '0').split(',')], gpu_uuids=uuids,
                  world_size=world, global_envs=args.envs*world, global_rollout_batch=batch,
                  rewards=REWARDS, preprocess=PREPROCESS, actions=DISCRETE_ACTIONS,
                  actor_parameters=sum(p.numel() for p in raw.actor.parameters()),
                  critic_parameters=sum(p.numel() for p in raw.critic.parameters()),
                  train_seeds=train_seeds, val_seeds=val_seeds, final_seeds=final_seeds,
                  torch=torch.__version__, initial_checkpoint=str(args.checkpoint.resolve()),
                  start_transitions=start_step, additional_training_transitions=additional_steps,
                  restored_multipliers=restored_multipliers if resume else None,
                  rollout_environments_reset_on_resume=bool(resume), rng_restarted_on_resume=bool(resume),
                  schedule='resume warmup then linear decay' if resume else 'original linear decay')
    if rank == 0:
        dump(args.output/'config.json', config)
        if resume_verification:
            dump(args.output/'resume-verification.json', resume_verification)
    train_rooms = Rooms(args.envs, args.url, args.max_steps, train_seeds, args.seed+rank*100000, args.garments, args.min_garments)
    eval_rooms = Rooms(args.eval_envs or args.envs, args.url, args.eval_max_steps, val_seeds, args.seed+rank*100000+50000, args.garments, args.min_garments)
    completed = []
    start = time.perf_counter()
    selected = None
    best_score = None
    train_obs = None
    episode_file = (args.output/f'episodes-rank-{rank}.jsonl').open('w')
    try:
        await train_rooms.start()
        await eval_rooms.start()
        train_obs = await train_rooms.reset()
        # Evaluate the starting policy on the complete validation list before updates.
        baseline_local = await evaluate(raw, eval_rooms, val_seeds[rank::world], device, args.output, 'baseline-val')
        baseline_episodes = [e for part in gather_objects(baseline_local, world) for e in part]
        if rank == 0:
            summary = dict(transitions=start_step, validation=aggregate_episodes(baseline_episodes), results=baseline_episodes)
            dump(args.output/'baseline-validation.json', summary)
            print(json.dumps(dict(event='baseline_validation', **summary)), flush=True)
        if resume:
            baseline_summary = aggregate_episodes(baseline_episodes)
            best_score = (baseline_summary['completion_rate'], baseline_summary['correct_fraction'],
                          -baseline_summary['rejected_fraction'])
            if rank == 0:
                save_checkpoint(args.output/'best.pt', raw, optimizer, start_step, start_update, dataset, args, summary)
                dump(args.output/'selection.json', dict(transitions=start_step, score=best_score,
                     rule='validation completion, correct fraction, lower rejection fraction; earliest tie',
                     results=baseline_episodes))
            dist.barrier()
        obs_shape = (args.rollout_steps, args.envs, 3, 256, 256)
        buffer = np.empty(obs_shape, dtype=np.uint8)
        updates = additional_steps//batch
        for iteration in range(1, updates+1):
            update = start_update+iteration
            raw.eval()  # Keep likelihoods consistent: eval mode disables dropout, not gradients.
            rewards = torch.zeros(args.rollout_steps, args.envs, device=device)
            values = torch.zeros_like(rewards)
            actions = torch.zeros_like(rewards, dtype=torch.long)
            logprobs = torch.zeros_like(rewards)
            terminated = torch.zeros_like(rewards, dtype=torch.bool)
            truncated = torch.zeros_like(rewards, dtype=torch.bool)
            timeout_values = torch.zeros_like(rewards)
            recent = []
            rejected_count = 0
            rollout_start = time.perf_counter()
            for t in range(args.rollout_steps):
                buffer[t] = train_obs
                with torch.inference_mode():
                    logits, value = policy(raw, train_obs, device)
                    distribution = Categorical(logits=logits)
                    action = distribution.sample()
                    actions[t], logprobs[t], values[t] = action, distribution.log_prob(action), value
                results = await train_rooms.step(action.cpu().tolist())
                train_obs = np.stack([r['image'] for r in results])
                rewards[t] = torch.tensor([r['reward'] for r in results], device=device)
                terminated[t] = torch.tensor([r['terminated'] for r in results], device=device)
                truncated[t] = torch.tensor([r['truncated'] for r in results], device=device)
                timeout_ids = [i for i,r in enumerate(results) if r['truncated']]
                if timeout_ids:
                    with torch.inference_mode():
                        _, timeout_v = policy(raw, np.stack([results[i]['terminal_image'] for i in timeout_ids]), device)
                    timeout_values[t, timeout_ids] = timeout_v
                rejected_count += sum(r['outcome']['status']=='rejected' for r in results)
                for r in results:
                    if r['episode'] is not None:
                        episode = dict(**r['episode'], rank=rank, update=update)
                        recent.append(episode)
                        episode_file.write(json.dumps(episode)+'\n')
            episode_file.flush()
            with torch.inference_mode():
                _, last_value = policy(raw, train_obs, device)
            next_values = torch.cat([values[1:], last_value.unsqueeze(0)], dim=0)
            next_values = torch.where(truncated, timeout_values, next_values)
            advantages, returns = compute_gae(rewards, values, next_values, terminated, truncated, args.gamma, args.gae_lambda)
            # Normalize over the entire distributed rollout, not rank-specific reward scales.
            moments = torch.stack([advantages.sum(), (advantages**2).sum(), advantages.new_tensor(advantages.numel())])
            dist.all_reduce(moments)
            adv_mean = moments[0]/moments[2]
            adv_std = ((moments[1]/moments[2]-adv_mean**2).clamp_min(1e-8)).sqrt()
            advantages = (advantages-adv_mean)/adv_std
            flat_obs = buffer.reshape(-1, 3, 256, 256)
            flat_actions, old_logprobs = actions.flatten(), logprobs.flatten()
            old_values, flat_returns, flat_adv = values.flatten(), returns.flatten(), advantages.flatten()
            for i, (group, base_lr) in enumerate(zip(optimizer.param_groups, base_lrs)):
                multiplier = continuation_multiplier((iteration-1)*batch, additional_steps, restored_multipliers[i],
                    args.warmup_steps, args.peak_lr_multiplier, args.end_lr_multiplier) if resume else (1.-0.9*(iteration-1)/updates)
                group['lr'] = base_lr*multiplier
            used_lrs = [g['lr'] for g in optimizer.param_groups]
            stats = []
            stopped_early = False
            for epoch in range(args.update_epochs):
                order = np.random.permutation(len(flat_obs))
                for offset in range(0, len(order), args.minibatch):
                    ids = order[offset:offset+args.minibatch]
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits, new_values = model(normalize(flat_obs[ids], device))
                    distribution = Categorical(logits=logits.float())
                    new_logprob = distribution.log_prob(flat_actions[ids])
                    log_ratio = new_logprob-old_logprobs[ids]
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio-1)-log_ratio).mean()
                        global_kl = approx_kl.clone()
                        dist.all_reduce(global_kl)
                        global_kl /= world
                    if global_kl > args.target_kl:
                        # Finish DDP's reduction without changing the parameters.
                        optimizer.zero_grad(set_to_none=True)
                        (logits.sum()*0. + new_values.sum()*0.).backward()
                        stopped_early = True
                        break
                    policy_loss = torch.maximum(-flat_adv[ids]*ratio,
                        -flat_adv[ids]*ratio.clamp(1-args.clip, 1+args.clip)).mean()
                    clipped_values = old_values[ids] + (new_values-old_values[ids]).clamp(-args.value_clip, args.value_clip)
                    value_loss = .5*torch.maximum((new_values-flat_returns[ids])**2,
                                                 (clipped_values-flat_returns[ids])**2).mean()
                    entropy = distribution.entropy().mean()
                    loss = policy_loss + args.value_coef*value_loss-args.entropy_coef*entropy
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite PPO loss')
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    stats.append(torch.stack([policy_loss.detach(), value_loss.detach(), entropy.detach(), approx_kl,
                                              ((ratio-1).abs()>args.clip).float().mean().detach(), gradient_norm.detach()]))
                if stopped_early:
                    break
            if not stats:
                raise RuntimeError('PPO stopped before any optimizer step; likelihood consistency is broken')
            averages = torch.stack(stats).mean(0)
            dist.all_reduce(averages)
            averages /= world
            episode_parts = gather_objects(recent, world)
            all_recent = [e for part in episode_parts for e in part]
            total_rejected = torch.tensor(rejected_count, device=device)
            dist.all_reduce(total_rejected)
            transitions = start_step+iteration*batch
            metric = dict(update=update, transitions=transitions, elapsed_seconds=time.perf_counter()-start,
                          rollout_seconds=time.perf_counter()-rollout_start,
                          train=aggregate_episodes(all_recent), rejected_fraction=total_rejected.item()/batch,
                          policy_loss=averages[0].item(), value_loss=averages[1].item(), entropy=averages[2].item(),
                          approx_kl=averages[3].item(), clip_fraction=averages[4].item(), gradient_norm=averages[5].item(),
                          optimizer_steps=len(stats), kl_early_stop=stopped_early,
                          learning_rates=used_lrs, additional_transitions=iteration*batch)
            if transitions % args.eval_every == 0 or iteration == updates:
                local_eval = await evaluate(raw, eval_rooms, val_seeds[rank::world], device, args.output,
                                            f'val-{transitions:06d}')
                episodes = [e for part in gather_objects(local_eval, world) for e in part]
                summary = aggregate_episodes(episodes)
                metric['validation'] = summary
                score = (summary['completion_rate'], summary['correct_fraction'], -summary['rejected_fraction'])
                if best_score is None or score > best_score:
                    best_score = score
                    selected = transitions
                    if rank == 0:
                        save_checkpoint(args.output/'best.pt', raw, optimizer, transitions, update, dataset, args, metric)
                        dump(args.output/'selection.json', dict(transitions=transitions, score=score,
                             rule='validation completion, correct fraction, lower rejection fraction; earliest tie', results=episodes))
                if rank == 0:
                    save_checkpoint(args.output/f'step-{transitions:06d}.pt', raw, optimizer, transitions, update, dataset, args, metric)
                    dump(args.output/f'validation-{transitions:06d}.json', dict(**summary, results=episodes))
                dist.barrier()
            if rank == 0:
                with (args.output/'metrics.jsonl').open('a') as handle:
                    handle.write(json.dumps(metric)+'\n')
                dump(args.output/'status.json', dict(status='training', **metric))
                print(json.dumps(metric), flush=True)
        if args.skip_final_evaluation:
            if rank == 0:
                dump(args.output/'status.json', dict(status='training-complete',checkpoint=str(args.output/'best.pt')))
            return
        # Select using validation only. Compare PPO and frozen BC on identical fresh seeds.
        dist.barrier()
        chosen = torch.load(args.output/'best.pt', map_location='cpu', weights_only=False)
        raw.load_state_dict(chosen['actor_critic'])
        ppo_local = await evaluate(raw, eval_rooms, final_seeds[rank::world], device, args.output, 'final-ppo', videos=True)
        ppo_episodes = [e for part in gather_objects(ppo_local, world) for e in part]
        previous_ppo_episodes = None
        if resume:
            raw.load_state_dict(resume['actor_critic'])
            previous_local = await evaluate(raw, eval_rooms, final_seeds[rank::world], device, args.output, 'final-ppo100k')
            previous_ppo_episodes = [e for part in gather_objects(previous_local, world) for e in part]
        raw.actor.load_state_dict(initial['model'])
        bc_local = await evaluate(raw, eval_rooms, final_seeds[rank::world], device, args.output, 'final-bc')
        bc_episodes = [e for part in gather_objects(bc_local, world) for e in part]
        if rank == 0:
            result = dict(status='complete', training_transitions=args.total_steps, selected_transitions=chosen['transitions'],
                          start_transitions=start_step, additional_training_transitions=additional_steps,
                          physical_gpus=[int(g) if g.isdigit() else g for g in os.environ.get('CLEAN_ROOM_PPO_GPUS', '0').split(',')], gpu_uuids=uuids, train_max_steps=args.max_steps,
                          evaluation_max_steps=args.eval_max_steps, final_seeds=final_seeds,
                          baseline=aggregate_episodes(bc_episodes), ppo=aggregate_episodes(ppo_episodes),
                          baseline_results=bc_episodes, ppo_results=ppo_episodes,
                          previous_ppo=aggregate_episodes(previous_ppo_episodes) if previous_ppo_episodes else None,
                          previous_ppo_results=previous_ppo_episodes,
                          wall_seconds=time.perf_counter()-start)
            dump(args.output/'results.json', result)
            dump(args.output/'status.json', result)
            print(json.dumps(dict(event='finished', **result)), flush=True)
    finally:
        episode_file.close()
        await train_rooms.close()
        await eval_rooms.close()
        dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--skip-final-evaluation', action='store_true')
    p.add_argument('--resume', type=Path, help='restore full PPO actor, critic, and Adam optimizer state')
    p.add_argument('--data', type=Path, required=True, help='dataset.json containing fixed train/val episode seeds')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--url', default='http://127.0.0.1:5173')
    p.add_argument('--total-steps', type=int, default=100000)
    p.add_argument('--rollout-steps', type=int, default=125)
    p.add_argument('--envs', type=int, default=4, help='training browser environments per GPU')
    p.add_argument('--eval-envs', type=int, default=0, help='evaluation environments per GPU; 0 uses --envs')
    p.add_argument('--warmup-steps', type=int, default=5000)
    p.add_argument('--peak-lr-multiplier', type=float, default=0.3)
    p.add_argument('--end-lr-multiplier', type=float, default=0.1)
    p.add_argument('--garments', type=int, default=1)
    p.add_argument('--min-garments', type=int)
    p.add_argument('--max-steps', type=int, default=128)
    p.add_argument('--eval-max-steps', type=int, default=256)
    p.add_argument('--eval-every', type=int, default=10000)
    p.add_argument('--val-episodes', type=int, default=12)
    p.add_argument('--final-episodes', type=int, default=30)
    p.add_argument('--final-seed-start', type=int, default=300000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--head-lr', type=float, default=3e-5)
    p.add_argument('--value-lr', type=float, default=1e-4)
    p.add_argument('--update-epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=64)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--value-clip', type=float, default=0.2)
    p.add_argument('--value-coef', type=float, default=0.5)
    p.add_argument('--entropy-coef', type=float, default=0.01)
    p.add_argument('--target-kl', type=float, default=0.02)
    p.add_argument('--max-grad-norm', type=float, default=0.5)
    asyncio.run(run(p.parse_args()))
