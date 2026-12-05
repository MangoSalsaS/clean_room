"""Reproducible task difficulty shared by collection and every controller."""
from .metrics import completion_interval


def garment_count(seed, maximum=1, minimum=None):
    minimum = maximum if minimum is None else minimum
    if not 1 <= minimum <= maximum <= 8:
        raise ValueError('expected 1 <= min_garments <= garments <= 8')
    return minimum + int(seed) % (maximum - minimum + 1)


def stratified_splits(seeds, maximum=1, minimum=None):
    import random
    groups = {}
    for seed in seeds:
        groups.setdefault(garment_count(seed, maximum, minimum), []).append(seed)
    result = dict(train=[], val=[])
    rng = random.Random(42)
    for count, group in sorted(groups.items()):
        if len(group) < 2:
            raise ValueError(f'need at least two episodes for item count {count}')
        rng.shuffle(group)
        nval = max(1, round(len(group) * .2))
        result['val'].extend(group[:nval])
        result['train'].extend(group[nval:])
    # Interleave difficulties so validation prefixes are also balanced.
    for split, values in result.items():
        buckets = {c: [s for s in values if garment_count(s, maximum, minimum) == c] for c in groups}
        result[split] = [buckets[c][i] for i in range(max(map(len, buckets.values())))
                         for c in sorted(buckets) if i < len(buckets[c])]
    return result


def by_item_count(episodes):
    reports = {}
    for count in sorted({e['total'] for e in episodes}):
        rows = [e for e in episodes if e['total'] == count]
        successes = [e for e in rows if e['success']]
        steps = sum(e['steps'] for e in rows)
        reports[str(count)] = dict(episodes=len(rows), successes=len(successes),
            completion_rate=len(successes)/len(rows),
            completion_95ci=completion_interval(len(successes), len(rows)),
            correct_fraction=sum(e['correct'] for e in rows)/(count*len(rows)),
            rejected_fraction=sum(e['rejected'] for e in rows)/steps if steps else 0.,
            steps_per_success=sum(e['steps'] for e in successes)/len(successes) if successes else None)
    return reports
