"""Redraw this paper experiment from its saved CSV results."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiment'))
from common.render import main

if __name__ == '__main__':
    raise SystemExit(main('04_sensitivity'))
