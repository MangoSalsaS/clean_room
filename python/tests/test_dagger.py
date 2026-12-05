import numpy as np
import torch
import base64
import io
from PIL import Image

from clean_room_env.learning.dagger import FrameStore, CachedCameraRoom, ambiguity, build_bank, group_labels, padded_history, paired_comparison, validation_shards
from clean_room_env.learning.data import composite
from clean_room_env.learning.ppo_env import Room


def test_rejected_and_failed_states_are_retained_with_conflicting_labels():
    rows=[dict(frames=['a']*4,action_id=6,success=False,rejected=True),
          dict(frames=['a']*4,action_id=6,success=False,rejected=True),
          dict(frames=['a']*4,action_id=4,success=False,rejected=True)]
    grouped=group_labels(rows)
    audit=ambiguity(grouped)
    assert audit['queries']==3 and audit['unique_observations']==1
    assert audit['conflicting_observations']==1 and audit['unavoidable_query_errors']==1
    assert grouped[tuple(['a']*4)]=={6:2,4:1}


def test_cached_history_is_exactly_the_original_policy_input(tmp_path):
    store=FrameStore(tmp_path)
    frames=[Image.new('RGB',(256,256),color) for color in ['red','green','blue','white']]
    keys=[store.add(frame) for frame in frames]
    groups=group_labels([dict(frames=keys,action_id=6),dict(frames=keys,action_id=4)])
    pixels,targets=build_bank(groups,store)
    actual=pixels[0].float()/255
    actual=(actual-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    torch.testing.assert_close(actual,composite(frames),rtol=0,atol=0)
    assert targets[0,6]==.5 and targets[0,4]==.5 and targets.sum()==1
    assert padded_history(keys[:1])==[keys[0]]*4
    assert padded_history(keys[1:])==[keys[1],keys[1],keys[2],keys[3]]


def test_paired_results_match_by_seed_and_not_episode_order():
    a=[dict(seed=2,success=True),dict(seed=1,success=False)]
    b=[dict(seed=1,success=True),dict(seed=2,success=False)]
    report=paired_comparison(a,b)
    assert report['difference']==0
    assert report['dagger_only']==1 and report['baseline_only']==1


def test_cached_camera_preprocessing_matches_uncached_inputs_and_resets():
    normal=Room('http://unused',256,[1],42)
    cached=CachedCameraRoom('http://unused',256,[1],42)
    urls=[]
    for color in ['red','green','blue','white']:
        stream=io.BytesIO()
        Image.new('RGB',(256,256),color).save(stream,format='JPEG')
        urls.append('data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode())
    for url in [urls[0]]*5+urls+[urls[3]]*8:
        np.testing.assert_array_equal(cached.image(url),normal.image(url))
    cached.reset_image_cache();cached.history.reset();normal.history.reset()
    np.testing.assert_array_equal(cached.image(urls[2]),normal.image(urls[2]))


def test_parallel_validation_preserves_original_batches_and_covers_every_seed_once():
    seeds=list(range(60))
    shards=validation_shards(seeds)
    assert sorted(seed for shard in shards for seed in shard)==seeds
    original=[seeds[i:i+8] for i in range(0,60,8)]
    actual=[shard[i:i+8] for shard in shards for i in range(0,len(shard),8)]
    assert sorted(actual)==sorted(original)
