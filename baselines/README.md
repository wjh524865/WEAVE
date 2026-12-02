# Baselines

This directory contains the Segment-placement comparison policies:

| Policy | Implementation |
| --- | --- |
| No migration | `no_migration.py` |
| Balance-only | `balance.py` |
| Curve-cluster | `curve_cluster.py` |

`curve/` contains shared curve grouping, allocation, and direct-migration
helpers. `capacity.py` and `resources.py` implement shared resource constraints.

Policies are exported from the `baselines` package and use the cluster replay
interfaces in `weave.cluster`.
