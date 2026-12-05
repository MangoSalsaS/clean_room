"""Select a checkpoint using validation environment rollouts, never final seeds."""
import argparse
import json
from pathlib import Path
from .config import selection_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in args.results]
    if any(report['seeds'] != reports[0]['seeds'] for report in reports):
        raise ValueError('candidate checkpoints must use identical validation seeds')
    chosen = max(reports, key=selection_key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(checkpoint=chosen['checkpoint'],
        selection='validation completion, correct fraction, rejection fraction; earliest epoch breaks ties',
        candidates=reports), indent=2)+'\n')
    print(chosen['checkpoint'])


if __name__ == '__main__':
    main()
