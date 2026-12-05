"""Camera-only SmolVLM policy, shared by offline SFT and simulator rollouts."""
from __future__ import annotations

import json
import time
import hashlib
from collections import deque
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig, PeftModel, get_peft_model

from clean_room_env.actions import DISCRETE_ACTIONS
from .data import Episodes

BASE = 'HuggingFaceTB/SmolVLM-256M-Instruct'
REVISION = '7e3e67edbbed1bf9888184d9df282b700a323964'
NAMES = ['MOVE_NORTH', 'MOVE_EAST', 'MOVE_SOUTH', 'MOVE_WEST', 'TURN_LEFT',
         'TURN_RIGHT', 'PICKUP', 'DROP', 'OPEN_TOP_LEFT', 'OPEN_TOP_RIGHT',
         'OPEN_MIDDLE', 'OPEN_BOTTOM', 'CLOSE_DRAWER']
PROMPT = '''Sort every garment into its designated drawer, then close all drawers.
Headwear goes in the top-left drawer; innerwear in top-right; tops in middle; bottoms in bottom.
You see only the last four robot-camera frames, oldest to newest.
MOVE_NORTH, MOVE_EAST, MOVE_SOUTH, MOVE_WEST move one world-cardinal grid cell without changing heading.
TURN_LEFT and TURN_RIGHT rotate heading by 90 degrees without moving.
PICKUP takes a garment immediately ahead, including a surface garment from its access cell while facing it; at the dresser while facing it, it can take the last item from an open drawer. You can carry only one garment.
OPEN_TOP_LEFT, OPEN_TOP_RIGHT, OPEN_MIDDLE, OPEN_BOTTOM open the named drawer from a dresser interaction cell; only one drawer can be open.
DROP puts the carried garment into the open drawer when at a dresser interaction cell; otherwise it puts it on the current floor cell if unoccupied.
CLOSE_DRAWER closes the open drawer from a dresser interaction cell.
Return exactly one allowed action string, without explanation.'''


def processor(path=None):
    p = AutoProcessor.from_pretrained(path or BASE, revision=None if path else REVISION,
                                     local_files_only=True)
    # Four 512x512 images, 64 visual tokens per image. No high-resolution splitting.
    p.image_processor.size = {'longest_edge': 512}
    p.image_processor.do_image_splitting = False
    p.tokenizer.padding_side = 'right'
    return p


def messages(action=None):
    content = [{'type': 'text', 'text': PROMPT}]
    for i in range(4):
        content += [{'type': 'text', 'text': f'Frame {i+1} ({"current" if i == 3 else "oldest" if i == 0 else "history"}):'},
                    {'type': 'image'}]
    result = [{'role': 'user', 'content': content}]
    if action is not None:
        result.append({'role': 'assistant', 'content': [{'type': 'text', 'text': NAMES[action]}]})
    return result


def base_model(device):
    return AutoModelForImageTextToText.from_pretrained(
        BASE, revision=REVISION, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').to(device)


def lora_model(device):
    model = base_model(device)
    targets = [name for name, module in model.named_modules()
               if 'text_model' in name and isinstance(module, torch.nn.Linear)
               and name.rsplit('.', 1)[-1] in {'q_proj', 'k_proj', 'v_proj', 'o_proj',
                                              'gate_proj', 'up_proj', 'down_proj'}]
    if not targets:
        raise RuntimeError('language decoder LoRA targets missing')
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.,
                                          target_modules=targets, task_type='CAUSAL_LM'))
    assert all('text_model' in name for name, p in model.named_parameters() if p.requires_grad)
    return model, targets


class RawEpisodes(Episodes):
    def __getitem__(self, index):
        paths, action = self.examples[index]
        frames = []
        for path in paths:
            if path not in self.images:
                with Image.open(path) as image:
                    self.images[path] = image.convert('RGB').copy()
            frames.append(self.images[path])
        return frames, action


class ActionCodec:
    def __init__(self, p):
        self.p = p
        dummy = Image.new('RGB', (256, 256))
        text = p.apply_chat_template(messages(), add_generation_prompt=True)
        self.prefix = p(text=text, images=[dummy]*4, return_tensors='pt')['input_ids'][0]
        self.full, self.labels, self.suffixes = [], [], []
        for i in range(13):
            text = p.apply_chat_template(messages(i), add_generation_prompt=False)
            ids = p(text=text, images=[dummy]*4, return_tensors='pt')['input_ids'][0]
            assert torch.equal(ids[:len(self.prefix)], self.prefix), 'chat prefix mismatch'
            suffix = ids[len(self.prefix):]
            decoded = p.tokenizer.decode(suffix, skip_special_tokens=False)
            assert decoded.lstrip().startswith(NAMES[i]) and '<end_of_utterance>' in decoded, repr(decoded)
            # Stop the action at the assistant end token, excluding template trailing whitespace.
            eos = p.tokenizer.convert_tokens_to_ids('<end_of_utterance>')
            end = suffix.tolist().index(eos) + 1
            ids = ids[:len(self.prefix)+end]
            labels = ids.clone()
            labels[:len(self.prefix)] = -100
            self.full.append(ids)
            self.labels.append(labels)
            self.suffixes.append(suffix[:end].tolist())
        self.eos = eos
        self.keep = max(len(ids) for ids in self.full) - len(self.prefix) + 1
        self.max_new = max(map(len, self.suffixes))
        self.by_tokens = {tuple(s): i for i, s in enumerate(self.suffixes)}
        self.trie = {}
        for seq in self.suffixes:
            for j, token in enumerate(seq):
                self.trie.setdefault(tuple(seq[:j]), set()).add(token)
        assert int((self.prefix == p.image_token_id).sum()) == 4 * p.image_seq_len

    def batch(self, actions, features, device):
        width = max(len(self.full[a]) for a in actions)
        ids = torch.full((len(actions), width), self.p.tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        for i, a in enumerate(actions):
            n = len(self.full[a])
            ids[i, :n], labels[i, :n], mask[i, :n] = self.full[a], self.labels[a], 1
        return dict(input_ids=ids.to(device), attention_mask=mask.to(device),
                    image_hidden_states=features.to(device)), labels.to(device)

    def loss(self, model, inputs, labels):
        logits = model(**inputs, use_cache=False, logits_to_keep=self.keep).logits
        target = labels[:, -self.keep+1:]
        return torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                                 target.reshape(-1), ignore_index=-100)

    @torch.inference_mode()
    def predict(self, model, features, device):
        n = features.shape[0] // 4
        ids = self.prefix.unsqueeze(0).expand(n, -1).to(device)
        prefix_len = ids.shape[1]
        def allowed(batch_id, tokens):
            return sorted(self.trie.get(tuple(tokens[prefix_len:].tolist()), {self.eos}))
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                image_hidden_states=features.to(device), max_new_tokens=self.max_new,
                                do_sample=False, prefix_allowed_tokens_fn=allowed,
                                eos_token_id=self.eos, pad_token_id=self.p.tokenizer.pad_token_id,
                                use_cache=True)
        result = []
        for row in output[:, prefix_len:].tolist():
            seq = row[:row.index(self.eos)+1]
            result.append(self.by_tokens[tuple(seq)])
        return result


class SmolPolicy:
    def __init__(self, checkpoint, device='cuda:0'):
        checkpoint = Path(checkpoint)
        self.config = json.loads((checkpoint/'run.json').read_text())
        assert self.config['actions'] == DISCRETE_ACTIONS and self.config['prompt'] == PROMPT
        self.device = torch.device(device)
        self.p = processor(checkpoint)
        self.codec = ActionCodec(self.p)
        self.model = PeftModel.from_pretrained(base_model(self.device), checkpoint).merge_and_unload().eval()
        self.history = deque(maxlen=4)
        self.feature_cache = {}

    def reset(self):
        self.history.clear()
        self.feature_cache.clear()

    @torch.inference_mode()
    def act(self, image, cached_action=None):
        key = hashlib.sha256(image.tobytes()).hexdigest()
        pixels = None
        if key not in self.feature_cache:
            pixels = self.p.image_processor(images=[image], return_tensors='pt').to(self.device, torch.bfloat16)
        torch.cuda.synchronize()
        start = time.perf_counter()
        if pixels is not None:
            self.feature_cache[key] = self.model.get_image_features(**pixels)
        features = self.feature_cache[key]
        self.history.append(features)
        if cached_action is not None:
            return cached_action
        history = [self.history[0]] * (4-len(self.history)) + list(self.history)
        action = self.codec.predict(self.model, torch.cat(history), self.device)[0]
        torch.cuda.synchronize()
        self.inference_ms = (time.perf_counter()-start)*1000
        return action
