# Saved Paper Results

The four experiment directories contain the supplied aggregate CSVs and
accepted reference figures for §§5.2–5.5. CSVs and supplied PDFs are preserved
byte for byte from `Weave-Plotting-20261202.zip`.

| Directory | Paper section | Bundle figures |
| --- | --- | --- |
| `01_overall/` | Overall results, §5.2 | 1 |
| `02_mechanisms/` | Mechanism validation, §5.3 | 2–6 |
| `03_tradeoffs/` | Migration tradeoffs, §5.4 | 7–8 |
| `04_sensitivity/` | Sensitivity, §5.5 | 9 |

Each directory separates `data/` from `figures/`. `manifest.json` records the
source archive identity and file hashes; `provenance/` retains the original
accounting notes and package verification. Reference PNG/SVG companions are
generated with the preserved renderers after checking against the supplied PDFs.

Run `python experiment/reproduce_all.py` to write a separate set of figures
under `results/reproduced/`. See [the figure index](../../experiment/README.md)
for scripts, inputs, and output names. These are saved experimental results;
production request traces are not part of this artifact.
