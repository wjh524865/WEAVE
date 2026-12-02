# Paper Figures

The plotting modules read the supplied experiment-result CSVs under
`results/paper/` and redraw the nine accepted experimental figures.
They preserve the original numerical calculations, font, colors, and layout.
This command redraws saved results; it does not rerun the trace simulations.

## Setup and Run

```bash
python -m pip install -e ".[plot]"
python experiment/reproduce_all.py
```

Outputs are written to `results/reproduced/<module>/figures/` as vector PDF,
editable SVG, and 600-dpi PNG. Each module also writes a `run-report.json` with
versions, font hashes, input hashes, and output hashes, plus layout checks in
`qa/`. Input CSVs and checked-in reference figures are never overwritten.

Arial regular and bold must be installed. Font files are not distributed.
For a custom font directory or output location:

```bash
python experiment/reproduce_all.py --font-dir /path/to/arial --output-dir /path/to/output
```

## Figure Index

Numbers below follow the supplied plotting package; manuscript numbering can
change when earlier figures are added or removed.

| Bundle figure | Experiment | Content | Output stem |
| --- | --- | --- | --- |
| 1 | [01_overall](01_overall/README.md), §5.2 | Overall extra writes, per-cycle costs, cumulative savings | `fig01-overall` |
| 2 | [02_mechanisms](02_mechanisms/README.md), §5.3 | Role dictionaries and SSD allocations | `fig02-role-dictionary` |
| 3 | §5.3 | Per-role WAF and Balance-only reference | `fig03-role-waf` |
| 4 | §5.3 | Global, before, and after composition with role completion | `fig04-role-composition` |
| 5 | §5.3 | Cluster lifespan composition over windows | `fig05-cluster-stability` |
| 6 | §5.3 | Role completion over subsequent windows | `fig06-role-stability` |
| 7 | [03_tradeoffs](03_tradeoffs/README.md), §5.4 | Retention parameter and layout-lifetime cost | `fig07-eta-tradeoff` |
| 8 | §5.4 | Copy occupancy, migration writes, and batch transmission time | `fig08-alpha-tradeoff` |
| 9 | [04_sensitivity](04_sensitivity/README.md), §5.5 | OP, internal mechanisms, and role-generation threshold | `fig09-sensitivity` |

Each module has a `plot.py` entry point and a `config.json` recording its
inputs, reference figures, and output names. To redraw one module:

```bash
python experiment/01_overall/plot.py
```

Module entry points accept `--data-dir`, `--output-dir`, and `--font-dir`.
Custom result tables retain the same schemas; changes from the supplied CSVs
are reported. Shared renderers and accounting helpers live in `common/`.

The source archive, hashes, and original accounting notes are recorded under
`results/paper/manifest.json` and `results/paper/provenance/`. Historical paths
in provenance records are source identifiers, not runtime dependencies.
