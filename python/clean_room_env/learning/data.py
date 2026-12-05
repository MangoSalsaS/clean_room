from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from clean_room_env.actions import DISCRETE_ACTIONS

MODEL = 'vit_tiny_patch16_224.augreg_in21k_ft_in1k'
PREPROCESS = dict(tile_size=128, history=4, order=['t-3', 't-2', 't-1', 't'],
                  padding='black', mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def tile(image: Image.Image, size: int = 128) -> Image.Image:
    return ImageOps.pad(image.convert('RGB'), (size, size), method=Image.Resampling.BICUBIC, color='black')


def stitch(frames: list[Image.Image], size: int = 128) -> Image.Image:
    if not 1 <= len(frames) <= 4:
        raise ValueError('expected one to four frames from one episode')
    frames = [frames[0]] * (4 - len(frames)) + frames
    result = Image.new('RGB', (2 * size, 2 * size))
    for i, frame in enumerate(frames):
        result.paste(tile(frame, size), ((i % 2) * size, (i // 2) * size))
    return result


def composite(frames: list[Image.Image], size: int = 128) -> torch.Tensor:
    result = stitch(frames, size)
    tensor = torch.from_numpy(np.asarray(result).copy()).permute(2, 0, 1).float().div_(255)
    return (tensor - torch.tensor(PREPROCESS['mean'])[:, None, None]) / torch.tensor(PREPROCESS['std'])[:, None, None]


class FrameHistory:
    def __init__(self):
        self.frames = deque(maxlen=4)

    def reset(self):
        self.frames.clear()

    def add(self, image: Image.Image) -> torch.Tensor:
        self.frames.append(image)
        return composite(list(self.frames))


class Episodes(Dataset):
    """Only manifest frame paths and action IDs are read as features/labels."""
    def __init__(self, root: str | Path, split: str, limit: int = 0):
        self.root = Path(root)
        metadata = json.loads((self.root / 'dataset.json').read_text())
        if metadata['actions'] != DISCRETE_ACTIONS or metadata['preprocess'] != PREPROCESS:
            raise ValueError('dataset action mapping or preprocessing mismatch')
        self.examples = []
        self.images = {}
        for ep in metadata['splits'][split]:
            summary = json.loads((self.root / ep / 'summary.json').read_text())
            if not summary['success'] or summary['rejected']:
                continue  # Failed/rejected episodes remain on disk for inspection.
            rows = [json.loads(line) for line in (self.root / ep / 'manifest.jsonl').read_text().splitlines()]
            for i, row in enumerate(rows):
                paths = [self.root / rows[max(0, j)]['frame'] for j in range(i - 3, i + 1)]
                self.examples.append((paths, row['action_id']))
        if limit:
            # Spread an overfit subset across the data, rather than only early navigation actions.
            indices = np.linspace(0, len(self.examples) - 1, min(limit, len(self.examples)), dtype=int)
            self.examples = [self.examples[i] for i in indices]
        if not self.examples:
            raise ValueError(f'no accepted successful episodes in {split}')

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        paths, action = self.examples[index]
        frames = []
        for path in paths:
            if path not in self.images:
                with Image.open(path) as image:
                    self.images[path] = tile(image).copy()
            frames.append(self.images[path])
        return composite(frames), action
