# Section 5.5 sensitivity figures

The three figures read only the two supplied CSVs in this directory.
The source values are unchanged; WAF means user-phase WAF and excludes
migration writes. No fitted points or uncertainty intervals are added.

| Figure | Content |
|---|---|
| `fig55a-op-sensitivity` | Weave and balance-only WAF at OP ratios of 10%, 15%, and 20% |
| `fig55b-internal-mechanism` | Weave and balance-only WAF with SepGC, SepBIT, and MINOS |
| `fig55c-q-sensitivity` | Weave WAF (left axis) and R0/R1/R2 formation percentages (right axis) at q = 0.60, 0.70, and 0.80 |

Each figure is exported separately as PDF, SVG, and 600-dpi PNG, using the
same page size and Arial typography. The q parameter controls role generation;
it does not impose an additional per-SSD migration gate.

Reproduce from the repository root:

```sh
python3 paper/figures/make_section55_figures.py
```

Source hashes, aggregation scope, and existing WAF-correction provenance are
recorded in `../5.5.provenance.json`. The OP series uses the common available
SSD subset; it must not be described as a measured 64-SSD cluster aggregate.
