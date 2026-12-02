# Overall Results (§5.2)

```bash
python experiment/01_overall/plot.py
```

Input: `results/paper/01_overall/data/`.
Output: `results/reproduced/01_overall/figures/fig01-overall.{pdf,svg,png}`.

`physical-write-by-epoch.csv` is the direct input. The supplied
`extra-write-by-cycle.csv`, `extra-write-summary.csv`, and
`cumulative-extra-write-savings.csv` are retained derived tables.

Accounting aligns user epoch `e` with migration costs recorded at the end of
epoch `e-1`; total copied data is conserved. The main interval is `[6,16)` and
the continued-operation interval is `[8,16)`. Extra writes include user-phase
GC, direct migration copies, and migration-phase GC.

Panels (a) and (b) compare reductions with Balance-only. Panel (c) measures
cumulative savings against No migration, retaining initial negative savings
and the accepted `+456.6 TiB` final annotation. All four supplied schemes are
retained: No migration, Balance-only, Curve-cluster, and Weave.
