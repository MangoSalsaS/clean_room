"""Explicit continuation schedule and auditable restoration of Adam state."""
import hashlib

import torch


def optimizer_signature(state):
    digest = hashlib.sha256()
    steps = []
    tensors = 0
    for parameter_id, values in sorted(state['state'].items()):
        digest.update(str(parameter_id).encode())
        for key, value in sorted(values.items()):
            digest.update(key.encode())
            if isinstance(value, torch.Tensor):
                tensor = value.detach().cpu().contiguous()
                digest.update(str(tensor.dtype).encode())
                digest.update(str(tuple(tensor.shape)).encode())
                digest.update(tensor.numpy().tobytes())
                tensors += 1
                if key == 'step':
                    steps.append(float(tensor.item()))
            else:
                digest.update(repr(value).encode())
    return dict(sha256=digest.hexdigest(), tensors=tensors, parameters=len(state['state']),
                min_step=min(steps) if steps else None, max_step=max(steps) if steps else None)


def restore_optimizer(optimizer, checkpoint):
    expected = optimizer_signature(checkpoint['optimizer'])
    if not expected['parameters']:
        raise ValueError('resume checkpoint has no populated optimizer state')
    optimizer.load_state_dict(checkpoint['optimizer'])
    restored = optimizer_signature(optimizer.state_dict())
    if restored != expected:
        raise ValueError('optimizer moments or step counters changed during restoration')
    return dict(verified=True, expected=expected, restored=restored,
                restored_learning_rates=[group['lr'] for group in optimizer.param_groups])


def continuation_multiplier(elapsed, additional_steps, initial, warmup_steps=5000, peak=0.3, floor=0.1):
    if not 0 < warmup_steps < additional_steps:
        raise ValueError('warmup must be positive and smaller than the continuation budget')
    elapsed = max(0, min(elapsed, additional_steps))
    if elapsed <= warmup_steps:
        return initial+(peak-initial)*elapsed/warmup_steps
    return peak+(floor-peak)*(elapsed-warmup_steps)/(additional_steps-warmup_steps)
