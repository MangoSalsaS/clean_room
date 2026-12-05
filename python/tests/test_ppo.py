import numpy as np
import pytest
import torch
from PIL import Image

from clean_room_env.learning.data import PREPROCESS, composite, stitch
from clean_room_env.learning.ppo import ActorCritic, compute_gae, normalize
from clean_room_env.learning.ppo_env import reward_and_end
from clean_room_env.learning.train import make_model


def test_success_wins_at_step_limit_and_invalid_actions_cost_more():
    accepted = dict(status='accepted')
    rejected = dict(status='rejected')
    assert reward_and_end(dict(complete=True), accepted, 128, 128) == (0.999, True, False)
    reward, terminal, truncated = reward_and_end(dict(complete=False), rejected, 128, 128)
    assert reward == pytest.approx(-0.011)
    assert not terminal and truncated
    assert reward_and_end(dict(complete=False), accepted, 127, 128) == (-0.001, False, False)


def test_gae_bootstraps_timeouts_but_stops_trace_at_resets():
    # Episode A times out with final value 10. The following episode's reward
    # must not leak backwards, even though A's final value must be bootstrapped.
    rewards = torch.tensor([[1.], [100.]])
    values = torch.tensor([[2.], [3.]])
    next_values = torch.tensor([[10.], [99.]])
    terminal = torch.tensor([[False], [True]])
    timeout = torch.tensor([[True], [False]])
    advantages, returns = compute_gae(rewards, values, next_values, terminal, timeout, gamma=.9, lam=.95)
    assert advantages[:, 0].tolist() == pytest.approx([8., 97.])
    assert returns[:, 0].tolist() == pytest.approx([10., 100.])


def test_gae_continues_within_episode_and_bootstraps_rollout_boundary():
    rewards = torch.tensor([[0.], [1.]])
    values = torch.tensor([[2.], [3.]])
    next_values = torch.tensor([[3.], [4.]])
    flags = torch.zeros(2, 1, dtype=torch.bool)
    advantages, returns = compute_gae(rewards, values, next_values, flags, flags, gamma=.9, lam=1.)
    assert returns[:, 0].tolist() == pytest.approx([4.14, 4.6])
    assert advantages[:, 0].tolist() == pytest.approx([2.14, 1.6])


def test_uint8_rollout_preprocessing_matches_bc_exactly():
    rng = np.random.default_rng(42)
    frames = [Image.fromarray(rng.integers(0,256,(72,128,3),dtype=np.uint8)) for _ in range(4)]
    grid = np.asarray(stitch(frames)).transpose(2,0,1).copy()
    actual = normalize(grid[None], 'cpu')[0]
    assert torch.equal(actual, composite(frames))


def test_value_head_preserves_actor_and_uses_only_image_features():
    torch.set_num_threads(2)
    actor = make_model().eval()
    policy = ActorCritic(actor).eval()
    image = torch.zeros(1,3,256,256)
    with torch.inference_mode():
        logits, value = policy(image)
        expected = actor(image)
    torch.testing.assert_close(logits, expected)
    assert logits.shape == (1,13) and value.shape == (1,)
    assert value.item() == 0.


def test_resume_preserves_adam_moments_and_step_counters():
    from clean_room_env.learning.ppo_resume import optimizer_signature, restore_optimizer
    parameter = torch.nn.Parameter(torch.tensor([1.,2.]))
    old = torch.optim.AdamW([parameter],lr=.001)
    for _ in range(3):
        old.zero_grad()
        parameter.square().sum().backward()
        old.step()
    saved = old.state_dict()
    fresh_parameter = torch.nn.Parameter(parameter.detach().clone())
    fresh = torch.optim.AdamW([fresh_parameter],lr=.5)
    verification = restore_optimizer(fresh, dict(optimizer=saved))
    assert verification['verified']
    assert verification['restored']['min_step'] == 3
    assert verification['restored_learning_rates'] == [.001]
    assert optimizer_signature(fresh.state_dict()) == optimizer_signature(saved)
    fresh.zero_grad()
    fresh_parameter.square().sum().backward()
    fresh.step()
    assert optimizer_signature(fresh.state_dict())['min_step'] == 4


def test_continuation_lr_has_explicit_restored_start_peak_and_floor():
    from clean_room_env.learning.ppo_resume import continuation_multiplier
    assert continuation_multiplier(0,200000,.118) == pytest.approx(.118)
    assert continuation_multiplier(2500,200000,.118) == pytest.approx(.209)
    assert continuation_multiplier(5000,200000,.118) == pytest.approx(.3)
    assert continuation_multiplier(200000,200000,.118) == pytest.approx(.1)
    assert continuation_multiplier(300000,200000,.118) == pytest.approx(.1)


def test_progress_stages_and_empty_drawers_are_diagnostics_only():
    from clean_room_env.learning.ppo_progress import StageTracker, stage_metrics
    tracker = StageTracker()
    ok = dict(status='accepted')
    empty = dict(held_before=False, held_after=False, drawers_closed=True)
    loose = dict(correct=0,total=1,complete=False)
    tracker.observe(dict(type='open_drawer'),ok,loose,empty,1)
    tracker.observe(dict(type='close_drawer'),ok,loose,empty,2)
    assert not tracker.ever_picked_up
    tracker.observe(dict(type='pickup'),ok,loose,dict(held_before=False,held_after=True,drawers_closed=True),3)
    tracker.observe(dict(type='drop'),ok,dict(correct=1,total=1,complete=False),
                    dict(held_before=True,held_after=False,drawers_closed=False),4)
    tracker.observe(dict(type='close_drawer'),ok,dict(correct=1,total=1,complete=True),empty,5)
    assert tracker.ever_picked_up and tracker.ever_correctly_stored and tracker.closed_after_storage
    assert tracker.empty_handed_drawer_attempts == 3
    assert tracker.empty_handed_before_storage_attempts == 2
    summary = stage_metrics([dict(success=True,correct=1,total=1,**tracker.summary())])
    assert summary['pickup_rate'] == summary['ever_correctly_stored_rate'] == summary['closed_after_storage_rate'] == 1.
    assert tracker.first_pickup_step == 3 and tracker.first_storage_step == 4
    # A new episode must not inherit a previous episode's achievements.
    assert not StageTracker().ever_picked_up
    assert reward_and_end(loose,ok,4,128)[0] == -.001


def test_failure_stage_classification_distinguishes_storage_regressions():
    from clean_room_env.learning.ppo_progress import StageTracker, stage_metrics
    rows=[]
    for picked, stored, correct in [(False,False,0),(True,False,0),(True,True,0),(True,True,1)]:
        flags=StageTracker().summary()
        flags.update(ever_picked_up=picked,ever_correctly_stored=stored)
        rows.append(dict(success=False,correct=correct,total=1,**flags))
    assert stage_metrics(rows)['failure_stages'] == dict(never_picked_up=1,picked_up_no_correct_storage=1,
                                                       storage_regressed=1,stored_not_closed=1)
