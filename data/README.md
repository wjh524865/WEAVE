# Input Data

The paper uses production I/O traces from Tencent Cloud Block Storage.
These traces are not included in this repository. Place caller-supplied
workloads under `data/raw/`.

The saved aggregate results used for plotting are provided separately under
`results/paper/<experiment>/data/`. See [experiment/README.md](../experiment/README.md)
for their plotting entry points and measurement definitions.

## Raw Trace Format

Provide a `volume_describe.csv` catalog and one `<volume_id>.csv` per VD.

| Catalog column | Meaning |
| --- | --- |
| `volume_id` | Unique VD identifier matching the trace filename |
| `DiskSize(GB)` | Positive integer VD capacity; the historical column name is interpreted as GiB |

| Request column | Meaning |
| --- | --- |
| `timestamp` | ISO date/time without a timezone suffix, using a common time basis across VDs |
| `disk` | VD identifier matching the catalog |
| `lba` | Nonnegative starting offset in 512-byte sectors |
| `length` | Positive request length in 512-byte sectors |
| `primitive` | Only rows normalized to `1/write` are retained |

Write timestamps within each file must be nondecreasing. Each request must fit
within a single 1 MiB chunk and the declared VD capacity. Replay counts all
4 KiB pages touched by each request. Use `build_global_trace` from
`weave.trace.global_trace` to merge per-VD CSVs chronologically.

## Segment and Profile Inputs

A VD has `ceil(disk_size_gb / segment_size_gb)` placement Segments. The trace
router stripes 1 MiB chunks across them using
`(lba // 2048) % segment_count`; these are not contiguous capacity ranges.
Segment IDs use `<volume_id>/seg_<index padded to at least three digits>`.

The replay engine consumes the merged trace and its manifest. Weave's
`TurnoverProfileSource` additionally consumes a cohort timeline containing
`catalog.tsv`, `cohorts.bin`, `slots.tsv`, `native_stats.json`, and a hashed
`manifest.json`, read by `TurnoverInvalidationTimeline`.

The native `turnover_invalidation_timeline` target collects version births and
invalidations on a cluster user-write clock. The fixed reference working set
is measured in 4 KiB pages. GC and migration copies do not advance this clock.
Closed-window profiling uses evidence available by each decision boundary and
obtains live-data sizes from SSD checkpoints.
