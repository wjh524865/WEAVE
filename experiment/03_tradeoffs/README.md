# Migration Tradeoffs (§5.4)

```bash
python experiment/03_tradeoffs/plot.py
```

Input: `results/paper/03_tradeoffs/data/`.
Output: `fig07-eta-tradeoff` and `fig08-alpha-tradeoff`, each in PDF, SVG, and
PNG under `results/reproduced/03_tradeoffs/figures/`.

`eta-layout-lifetime.csv` supplies retention-parameter costs. The layout-lifetime
panel uses the provided `total_extra_write_*` columns divided by window count,
preserving the accepted calculation even where rounded component totals differ.

`alpha-migration-cost.csv` supplies copy-occupancy costs and normalized
transmission times. Its historical `waves` field is displayed as batches.
Both parameter grids are drawn at evenly spaced discrete positions.
