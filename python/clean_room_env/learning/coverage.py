"""Audit only demonstrations the training loader actually accepts."""
import argparse
import json
from collections import Counter
from pathlib import Path


def audit(root):
    root = Path(root)
    metadata = json.loads((root/'dataset.json').read_text())
    catalog = metadata['catalog']
    expected = {f'{v}:{c}' for vs in catalog['variants'].values() for v in vs for c in catalog['colors']}
    reports, pairs = {}, {}
    for split, paths in metadata['splits'].items():
        counts, variants, colors, categories, appearances, locations = (Counter() for _ in range(6))
        excluded = []
        for path in paths:
            summary = json.loads((root/path/'summary.json').read_text())
            if not summary['success'] or summary['rejected']:
                excluded.append(path)
                continue
            counts[summary['item_count']] += 1
            for g in summary['garments']:
                categories[g['category']] += 1
                variants[g['variant']] += 1
                colors[g['color']] += 1
                appearances[f"{g['variant']}:{g['color']}"] += 1
                locations[g['location']] += 1
        pairs[split] = set(appearances)
        reports[split] = dict(accepted_by_item_count=dict(counts), excluded=excluded,
            categories=dict(categories), variants=dict(variants), colors=dict(colors),
            appearances=dict(appearances), locations=dict(locations),
            missing_catalog_appearances=sorted(expected-set(appearances)))
    low = metadata.get('min_garments') or metadata['garments']
    required_counts = {str(c) for c in range(low, metadata['garments']+1)}
    passed = (not (expected-pairs['train']) and all(
        required_counts == {str(c) for c in r['accepted_by_item_count']} for r in reports.values()))
    return dict(passed=passed, expected_appearances=len(expected), splits=reports,
        validation_appearances_missing_from_training=sorted(pairs['val']-pairs['train']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.data)
    (args.data/'coverage.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'], expected_appearances=report['expected_appearances'])))
    if not report['passed']:
        raise SystemExit('training coverage incomplete; inspect coverage.json before training')
