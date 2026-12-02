"""Redraw all supplied paper figures from saved experiment results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/reproduced')
    parser.add_argument('--font-dir', type=Path, help='directory containing Arial regular and bold fonts')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'results/paper/manifest.json').read_text())
    for section in manifest['sections']:
        command = [sys.executable, str(ROOT / 'experiment' / section / 'plot.py'),
                   '--output-dir', str(args.output_dir.expanduser().resolve() / section)]
        if args.font_dir:
            command += ['--font-dir', str(args.font_dir.expanduser().resolve())]
        print(f'Reproducing {section}', flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    print(f'Finished: {args.output_dir.resolve()} (9 figures in PDF, SVG, and PNG)', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
