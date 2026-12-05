import json

import numpy as np
import torch
from PIL import Image

from clean_room_env.actions import DISCRETE_ACTIONS
from clean_room_env.learning.data import Episodes, FrameHistory, PREPROCESS, composite


def test_grid_order_padding_and_reset():
    colors = [(255,0,0),(0,255,0),(0,0,255),(255,255,255)]
    frames = [Image.new('RGB', (128,128), c) for c in colors]
    x = composite(frames)
    mean = torch.tensor(PREPROCESS['mean'])[:,None,None]
    std = torch.tensor(PREPROCESS['std'])[:,None,None]
    rgb = ((x*std+mean)*255).round().to(torch.uint8)
    for (y,z), color in zip([(64,64),(64,192),(192,64),(192,192)],colors):
        assert rgb[:,y,z].tolist() == list(color)
    history = FrameHistory()
    history.add(frames[0])
    history.reset()
    assert torch.equal(history.add(frames[2]), composite([frames[2]]*4))
    padded = composite([Image.new('RGB',(128,64),(255,255,255))])
    assert padded[0,0,0] != padded[0,64,64]


def test_episode_boundaries_and_failed_episode_filter(tmp_path):
    splits = {'train':['episodes/a','episodes/b','episodes/fail'], 'val':[]}
    (tmp_path/'dataset.json').write_text(json.dumps(dict(actions=DISCRETE_ACTIONS, preprocess=PREPROCESS, splits=splits)))
    for episode,color,success in [('a','red',True),('b','blue',True),('fail','green',False)]:
        directory = tmp_path/'episodes'/episode
        directory.mkdir(parents=True)
        Image.new('RGB',(128,128),color).save(directory/'0.png')
        (directory/'summary.json').write_text(json.dumps(dict(success=success,rejected=0)))
        (directory/'manifest.jsonl').write_text(json.dumps(dict(frame=f'episodes/{episode}/0.png', action_id=6))+'\n')
    dataset = Episodes(tmp_path,'train')
    assert len(dataset)==2
    assert torch.equal(dataset[1][0],composite([Image.new('RGB',(128,128),'blue')]*4))
    assert dataset[1][1]==6
