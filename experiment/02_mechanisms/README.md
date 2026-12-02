# Mechanism Validation (§5.3)

```bash
python experiment/02_mechanisms/plot.py
```

Input: `results/paper/02_mechanisms/data/`.
Output: five figures under `results/reproduced/02_mechanisms/figures/`.

| Figure | Direct inputs |
| --- | --- |
| Role dictionaries | `role-dictionary.csv` |
| Role WAF | `role-waf-vs-balance.csv` |
| Role composition | `role-dictionary.csv`, `role-formation-and-lifetime.csv`, `cluster-lifetime-composition-by-window.csv` |
| Cluster stability | `cluster-lifetime-composition-by-window.csv` |
| Role stability | `role-formation-by-window.csv` |

The shared loader cross-checks the complete input group, so retain all five
direct input tables. `role-composition-plot-data.csv` is a supplied derived
table preserved for inspection. The original component shares are used without
normalizing them to 100%, interpolation, or smoothing. The WAF reference line
uses the supplied Balance-only cluster mean.
