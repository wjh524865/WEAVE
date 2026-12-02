# Weave Artifact

This repository contains the Weave source code and saved experiment results
for lifespan-aware Segment placement in cloud block storage. It includes the
online Segment profiler, role manager, two-stage migrator, SSD simulator,
comparison policies, and paper-figure plotting scripts.

## Setup

Use Python 3.11 or newer and a C++11 compiler.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[plot]"
python scripts/build_native.py
```

The build command compiles all six native tools. Set `CXX` or pass `--cxx` to
choose a compiler; `--target` selects an individual tool.

## Reproduce Outputs

```bash
python experiment/reproduce_all.py
```

This redraws all nine supplied experimental figures from the saved CSVs.
Generated PDF, SVG, and PNG files are written under
`results/reproduced/<experiment>/figures/`. It does not rerun the simulations.

Arial regular and bold are required. Use `--font-dir /path/to/arial` when the
font files are not installed system-wide. See [experiment/README.md](experiment/README.md)
for individual plotting commands, data-to-figure mappings, and accounting notes.

## Weave Source

| Module | Responsibility |
| --- | --- |
| `src/weave/profiler/` | Online Segment profiles and stability detection |
| `src/weave/roles/` | Workload components, SSD role generation, and catalog activation |
| `src/weave/migrator/` | Role deployment, two-stage migration planning, and safe copy batches |
| `src/weave/cluster/` | Admission, trace replay, physical migration, and write accounting |
| `src/weave/simulator/` | SSD state, garbage collection, and checkpoint recovery |
| `src/weave/ssd_policy/` | SepBIT, SepGC, and MINOS implementations |
| `src/weave/features/` | Lifespan collection and distribution representations |
| `src/weave/trace/` | Trace preparation and Segment addressing |
| `src/weave/placement/` | Shared Segment, device, and resource models |

The main interfaces are `weave.TurnoverProfileSource`,
`weave.ComponentRoleGenerator`, `weave.WeaveMigrationPolicy`, and
`weave.OnlineClusterSimulator`. The replay engine accepts caller-supplied
traces, profiling inputs, SSD geometry, and scheduling parameters.

Comparison policies are provided separately in [baselines/](baselines/README.md):
No migration, Balance-only, and Curve-cluster.

## Input Data

The paper uses production I/O traces from Tencent Cloud Block Storage. These
traces are not included in this repository. Place caller-supplied workloads
under `data/raw/`; see [data/README.md](data/README.md) for input fields, units,
and profiling inputs.

The aggregate CSVs used by the supplied experimental figures are available
under [results/paper/](results/paper/README.md), together with reference figures
and source provenance.

## Verification

After building the native tools:

```bash
python -m unittest discover -s tests -v
```

## Layout

| Directory | Contents |
| --- | --- |
| `src/weave/` | Weave core source and native SSD implementation |
| `baselines/` | Segment-placement comparison policies |
| `experiment/` | Paper-figure modules and a unified reproduction entry point |
| `data/raw/` | Caller-supplied I/O traces |
| `results/paper/` | Saved experiment data and reference figures |
| `results/reproduced/` | Regenerated outputs |
| `scripts/` | Native build entry point |
| `tests/` | Algorithm, resource, replay, and recovery checks |
