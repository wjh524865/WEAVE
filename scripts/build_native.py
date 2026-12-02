"""Build the packaged C++ tools with a C++11 compiler; CMake is not required."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


def main() -> int:
    package = Path(__file__).resolve().parents[1] / 'src/weave'
    targets = json.loads((package / 'native_targets.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', action='append', choices=tuple(targets))
    parser.add_argument('--cxx', default=os.environ.get('CXX', 'c++'))
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    compiler = shutil.which(args.cxx)
    if not compiler:
        parser.error('C++ compiler not found: ' + args.cxx)
    flags = ['-std=c++11', '-O0' if args.debug else '-O3', '-Wall', '-Wextra', '-pthread']
    if args.debug:
        flags += ['-g']
    for directory in ('', 'features/cpp', 'trace/cpp', 'foundation/cpp', 'simulator/cpp/src'):
        flags += ['-I', str(package / directory)]
    for name in args.target or targets:
        target = targets[name]
        output = package / target['output']
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + '.building')
        command = [compiler, *flags, *[str(package / x) for x in target['sources']], '-o', str(temporary)]
        print('Building ' + name, flush=True)
        try:
            subprocess.run(command, check=True)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        print('Built ' + str(output.relative_to(package.parent.parent)), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
