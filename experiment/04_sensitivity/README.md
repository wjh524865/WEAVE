# Sensitivity (§5.5)

```bash
python experiment/04_sensitivity/plot.py
```

Input: `results/paper/04_sensitivity/data/`.
Output: `results/reproduced/04_sensitivity/figures/fig09-sensitivity.{pdf,svg,png}`.

`sensitivity-business-waf.csv` supplies the OP and internal-mechanism panels
and the WAF curve for the role-generation threshold. `q-role-formation.csv`
supplies the three role-completion curves.

These WAF aggregates cover user-phase writes and exclude migration costs.
The OP comparison uses the common available SSD subset described in the
supplied provenance, not a whole-cluster aggregate. The accepted single-column
three-panel layout and shared legend row are preserved.
