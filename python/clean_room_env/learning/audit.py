"""Count action balance and exact four-frame observation/label contradictions."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--data', type=Path, required=True)
a = p.parse_args()
metadata = json.loads((a.data/'dataset.json').read_text())
result = {}
for split, episodes in metadata['splits'].items():
    groups = defaultdict(Counter)
    counts = Counter()
    lengths = []
    for ep in episodes:
        rows = [json.loads(line) for line in (a.data/ep/'manifest.jsonl').read_text().splitlines()]
        lengths.append(len(rows))
        hashes = [hashlib.sha256((a.data/row['frame']).read_bytes()).hexdigest() for row in rows]
        for i, row in enumerate(rows):
            groups[tuple(hashes[max(0,j)] for j in range(i-3,i+1))][row['action_id']] += 1
            counts[row['action_id']] += 1
    result[split] = dict(episodes=len(episodes), frames=sum(lengths), min_steps=min(lengths), max_steps=max(lengths),
                         action_counts=dict(sorted(counts.items())),
                         exact_composite_label_conflict_groups=sum(len(c)>1 for c in groups.values()),
                         unavoidable_exact_conflict_errors=sum(sum(c.values())-max(c.values()) for c in groups.values()))
(a.data/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
