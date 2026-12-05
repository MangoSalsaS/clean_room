"""Shared defaults and Markdown link rebasing for experiment tools."""
import argparse
import os
import re
from pathlib import Path
from urllib.parse import quote

REPO = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get('CLEAN_ROOM_RUNTIME', REPO / 'runtime')).expanduser().resolve()


def report_args(description, run_name, filename):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--runtime', type=Path, default=RUNTIME)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path, default=REPO / 'docs/results' / filename)
    args = parser.parse_args()
    args.runtime = args.runtime.resolve()
    args.run = (args.run or args.runtime / 'runs' / run_name).resolve()
    return args


def write_report(output, lines, runtime):
    """Resolve report links against the configured runtime and repository."""
    def rebase(match):
        target = match[1]
        if target.startswith('runtime/'):
            path = runtime / target.removeprefix('runtime/')
        elif target.startswith('docs/exp/'):
            path = REPO / target
        elif Path(target).is_absolute():
            path = Path(target)
        else:
            return match[0]
        return '](' + quote(Path(os.path.relpath(path, output.parent)).as_posix(), safe='/') + ')'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(re.sub(r'\]\(([^)]+)\)', rebase, '\n'.join(lines)) + '\n')
