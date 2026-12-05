"""Check multimodal target boundaries and generation constraints with the pinned processor."""
import json

import pytest
pytest.importorskip('transformers')
pytest.importorskip('peft')
import torch
from types import SimpleNamespace

from clean_room_env.learning.smolvlm import ActionCodec, NAMES, processor, BASE, REVISION
from clean_room_env.learning.smolvlm import RawEpisodes
from clean_room_env.learning.data import PREPROCESS
from clean_room_env.actions import DISCRETE_ACTIONS
from PIL import Image


@pytest.fixture(scope='module')
def codec():
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(BASE, 'processor_config.json', revision=REVISION), str):
        pytest.skip('requires the pinned SmolVLM processor in the local HF cache')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('HF_HUB_OFFLINE', '1')
        patch.setenv('TRANSFORMERS_OFFLINE', '1')
        yield ActionCodec(processor())


def test_action_targets_and_image_tokens(codec):
    for i, labels in enumerate(codec.labels):
        assert (labels[:len(codec.prefix)] == -100).all()
        assert codec.p.tokenizer.decode(labels[labels != -100]).strip() == NAMES[i] + '<end_of_utterance>'
    assert int((codec.prefix == codec.p.image_token_id).sum()) == 256


def test_loss_predicts_first_action_token_and_masks_padding(codec):
    # Unequal response lengths exercise both the first target and right padding.
    inputs, labels = codec.batch([6, 8], torch.zeros(8, 64, 576), 'cpu')
    n = labels.shape[1]
    vocab = codec.p.tokenizer.vocab_size + len(codec.p.tokenizer.get_added_vocab())
    torch.manual_seed(1)
    logits = torch.randn(2, n, vocab)
    class FakeModel:
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=logits[:, -kwargs['logits_to_keep']:])
    actual = codec.loss(FakeModel(), inputs, labels)
    expected = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100)
    torch.testing.assert_close(actual, expected)


def test_every_constraint_path_is_a_complete_action(codec):
    for tokens in codec.suffixes:
        assert tokens[-1] == codec.eos
        for i, token in enumerate(tokens):
            assert token in codec.trie[tuple(tokens[:i])]
        assert tuple(tokens) in codec.by_tokens
    assert len(codec.by_tokens) == 13


def test_raw_history_preserves_resolution_order_and_episode_boundaries(tmp_path):
    metadata = dict(actions=DISCRETE_ACTIONS, preprocess=PREPROCESS,
                    splits={'train': ['episodes/a', 'episodes/b']})
    (tmp_path/'dataset.json').write_text(json.dumps(metadata))
    for name, colors in [('a', ['red', 'green', 'blue', 'white', 'black']), ('b', ['yellow'])]:
        folder = tmp_path/'episodes'/name
        folder.mkdir(parents=True)
        (folder/'summary.json').write_text(json.dumps(dict(success=True, rejected=0)))
        rows = []
        for step,color in enumerate(colors):
            Image.new('RGB', (256,256), color).save(folder/f'{step}.png')
            rows.append(dict(frame=f'episodes/{name}/{step}.png', action_id=step,
                             debug_state={'hidden_heading': 'south'}))
        (folder/'manifest.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
    dataset = RawEpisodes(tmp_path, 'train')
    first,_ = dataset[0]
    assert all(frame.size == (256,256) and frame.getpixel((0,0)) == (255,0,0) for frame in first)
    history,action = dataset[4]
    assert action == 4
    assert [frame.getpixel((0,0)) for frame in history] == [(0,128,0), (0,0,255), (255,255,255), (0,0,0)]
    reset,_ = dataset[5]
    assert all(frame.getpixel((0,0)) == (255,255,0) for frame in reset)
