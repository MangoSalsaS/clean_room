import asyncio
import json
from collections import Counter
from argparse import Namespace

import pytest

from clean_room_env.learning.coverage import audit
from clean_room_env.learning.dagger import CollectionRoom
from clean_room_env.learning.ppo_env import Room
from clean_room_env.learning.task import garment_count, stratified_splits, by_item_count


def test_balanced_disjoint_episode_splits_and_evaluation_prefixes():
    splits = stratified_splits(list(range(510000, 511500)), 5, 1)
    assert len(splits['train']) == 1200 and len(splits['val']) == 300
    assert not set(splits['train']) & set(splits['val'])
    for split, seeds in splits.items():
        assert len(set(seeds)) == len(seeds)
        assert Counter(garment_count(s, 5, 1) for s in seeds) == {c: len(seeds)//5 for c in range(1,6)}
        assert set(garment_count(s, 5, 1) for s in seeds[:5]) == set(range(1,6))
    assert [garment_count(s, 5, 1) for s in range(900000,900005)] == [1,2,3,4,5]
    assert garment_count(1234, 3) == 3
    with pytest.raises(ValueError):
        garment_count(1, 5, 6)


def test_coverage_excludes_failed_and_rejected_demonstrations(tmp_path):
    metadata = dict(catalog=dict(variants=dict(tops=['a','b']), colors=['red']),
                    garments=1, min_garments=1, splits=dict(train=['one','two'],val=['val']))
    (tmp_path/'dataset.json').write_text(json.dumps(metadata))
    for name, variant, rejected in [('one','a',0),('two','b',1),('val','b',0)]:
        (tmp_path/name).mkdir()
        (tmp_path/name/'summary.json').write_text(json.dumps(dict(success=True,rejected=rejected,
            item_count=1,garments=[dict(category='tops',variant=variant,color='red',location='floor')])))
    result = audit(tmp_path)
    assert not result['passed']
    assert result['splits']['train']['missing_catalog_appearances'] == ['b:red']
    assert result['validation_appearances_missing_from_training'] == ['b:red']


def test_partial_multi_item_completion_is_not_full_room_success():
    rows = [dict(total=5,correct=4,success=False,steps=512,rejected=2),
            dict(total=5,correct=5,success=True,steps=100,rejected=0)]
    result = by_item_count(rows)['5']
    assert result['completion_rate'] == .5
    assert result['correct_fraction'] == .9
    assert result['steps_per_success'] == 100


def test_live_room_reset_uses_same_count_as_collection():
    room = Room('http://unused',512,[900004],42,5,1)
    class Session:
        async def evaluate(self, expression, arg):
            assert arg == dict(seed=900004,count=5)
            return 'frame'
    room.session = Session()
    room.image = lambda frame: frame
    assert asyncio.run(room.reset(900004)) == 'frame'
    recovery = CollectionRoom(Namespace(url='http://unused',max_steps=512,
        garments=5,min_garments=1,seed=42),0,None,[900004])
    recovery.session = Session()
    asyncio.run(recovery.reset(900004))
