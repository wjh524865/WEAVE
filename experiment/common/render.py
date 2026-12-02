"""Render supplied paper results while preserving data and accepted styling."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform


ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / 'results/paper'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_fonts(font_dir: Path | None) -> dict:
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
    Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)
    from matplotlib import font_manager

    if font_dir is not None:
        directory = font_dir.expanduser().resolve()
        if not directory.is_dir():
            raise ValueError(f'Font directory not found: {directory}')
        for path in sorted(directory.rglob('*')):
            if path.suffix.lower() in ('.ttf', '.otf'):
                font_manager.fontManager.addfont(str(path))
    fonts = {}
    for weight in ('normal', 'bold'):
        try:
            name = font_manager.findfont(
                font_manager.FontProperties(family='Arial', weight=weight),
                fallback_to_default=False,
            )
        except ValueError as exc:
            raise ValueError('Arial regular and bold are required; install them or pass --font-dir') from exc
        path = Path(name)
        fonts[weight] = {'file': path.name, 'sha256': digest(path)}
    if fonts['normal']['sha256'] == fonts['bold']['sha256']:
        raise ValueError('Separate Arial regular and bold font files are required')
    return fonts


def render(section: str, *, data_dir: Path | None, output_dir: Path | None, font_dir: Path | None) -> dict:
    config = json.loads((ROOT / 'experiment' / section / 'config.json').read_text())
    data = (data_dir or ROOT / config['data_dir']).expanduser().resolve()
    output = (output_dir or ROOT / config['output_dir']).expanduser().resolve()
    if not data.is_dir():
        raise ValueError(f'Data directory not found: {data}')
    if output.is_relative_to(PAPER.resolve()) or data.is_relative_to(output):
        raise ValueError('Output must not overwrite saved paper results or contain the input directory')
    before = {p.name: digest(p) for p in sorted(data.glob('*.csv'))}
    if not before:
        raise ValueError(f'No CSV results found in {data}')
    manifest = json.loads((PAPER / 'manifest.json').read_text())
    expected = {Path(e['path']).name: e['sha256'] for e in manifest['files']
                if e['kind'] == 'data' and e['path'].startswith(section + '/')}
    changed = sorted(name for name in set(before) | set(expected) if before.get(name) != expected.get(name))
    if changed:
        print('Using modified result tables: ' + ', '.join(changed), flush=True)
    fonts = configure_fonts(font_dir)
    import matplotlib
    import numpy as np
    import PIL
    from . import make_layout_figures as layout

    layout.ASSETS, layout.QA = output / 'figures', output / 'qa'
    layout.ASSETS.mkdir(parents=True, exist_ok=True)
    layout.QA.mkdir(parents=True, exist_ok=True)
    details = {}
    if section == '01_overall':
        layout.S52.SOURCE = data / 'physical-write-by-epoch.csv'
        raw, aligned = layout.S52.load_rows()
        layout.overall(raw, aligned)
        details = {'figure1c_reference': 'No migration',
                   'figure1c_saved_tib': float(layout.S52.cumulative_points(aligned, 'weave')[-1][2])}
    elif section == '02_mechanisms':
        layout.S53.HERE = data
        values = layout.S53.load_data()
        layout.role_dictionary(values)
        layout.role_waf(values)
        layout.role_composition(values)
        layout.stability(values)
    elif section == '03_tradeoffs':
        layout.SOURCE = data
        layout.tradeoffs()
    elif section == '04_sensitivity':
        from . import make_sensitivity_figure as sensitivity
        sensitivity.SOURCE = data
        sensitivity.build_figure()
    else:
        raise ValueError(f'Unknown experiment section: {section}')

    after = {p.name: digest(p) for p in sorted(data.glob('*.csv'))}
    if before != after:
        raise RuntimeError('Input CSVs changed during rendering')
    outputs = {}
    for figure in config['figures']:
        for extension in ('pdf', 'svg', 'png'):
            path = layout.ASSETS / (figure['stem'] + '.' + extension)
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f'Missing figure output: {path}')
            outputs[path.relative_to(output).as_posix()] = digest(path)
    report = {'section': section, 'paper_section': config['paper_section'],
              'data_unchanged': True, 'matches_supplied_csvs': not changed,
              'data_sha256': before, 'outputs': outputs, 'fonts': fonts,
              'versions': {'python': platform.python_version(), 'matplotlib': matplotlib.__version__,
                           'numpy': np.__version__, 'Pillow': PIL.__version__}, **details}
    (output / 'run-report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Rendered {len(config["figures"])} figure(s): {output}', flush=True)
    return report


def main(section: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, help='saved CSV results; defaults to results/paper/<section>/data')
    parser.add_argument('--output-dir', type=Path, help='defaults to results/reproduced/<section>')
    parser.add_argument('--font-dir', type=Path, help='directory containing Arial regular and bold fonts')
    args = parser.parse_args()
    try:
        render(section, data_dir=args.data_dir, output_dir=args.output_dir, font_dir=args.font_dir)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    return 0
