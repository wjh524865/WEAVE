# Saved Experiment Data

The four experiment directories contain 14 aggregate CSVs for §§5.2–5.5.

| Directory | Paper section | Plot numbers |
| --- | --- | --- |
| `01_overall/data/` | Overall results, §5.2 | 1 |
| `02_mechanisms/data/` | Mechanism validation, §5.3 | 2–6 |
| `03_tradeoffs/data/` | Migration tradeoffs, §5.4 | 7–8 |
| `04_sensitivity/data/` | Sensitivity, §5.5 | 9 |

Run `python experiment/reproduce_all.py` to generate figures under
`results/reproduced/`. See [the figure index](../../experiment/README.md)
for scripts, inputs, and output names. Generated figures are not checked into
the repository. Production request traces are not included.
