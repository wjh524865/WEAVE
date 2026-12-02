"""Space-bounded parallel advancement of independent single-SSD states."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from collections import deque
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import shutil
import struct
from typing import Callable, Mapping, Sequence

from weave.placement.model import SSDDeviceSpec
from weave.simulator import LivePageCount, LivePageExtent, SimulatorConfig, SSDCapacityContract, StatefulSimulationResult, extract_checkpoint_live_segments, inspect_checkpoint, iter_live_page_counts, iter_live_page_extents, run_event_file, run_event_files, resolve_capacity_contract, write_live_count_layout, write_live_segment_selection


class SSDPoolError(RuntimeError):
    """Raised when a multi-SSD barrier cannot be committed."""


EventBackend = Callable[..., StatefulSimulationResult]


@dataclass(frozen=True)
class _WorkerMemoryEstimate:
    bytes: int
    source: str


_CHECKPOINT_MAGICS = frozenset({
    b"wasp-ssd-checkpoint-v2",
    b"wasp-ssd-checkpoint-v3",
})
_WORKER_ESTIMATE_NUMERATOR = 108
_WORKER_ESTIMATE_DENOMINATOR = 100
_WORKER_ESTIMATE_SLACK_BYTES = 512 * 1024 * 1024


def available_memory_bytes() -> int:
    """Return memory currently available without reclaiming process state."""

    try:
        with Path("/proc/meminfo").open("r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    fields = line.split()
                    if len(fields) >= 2:
                        return int(fields[1]) * 1024
    except (OSError, ValueError):
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, TypeError, ValueError):
        try:
            return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, TypeError, ValueError):
            return 0


def worker_memory_upper_bound(
    *,
    physical_capacity_blocks: int,
    initial_worker_memory_bytes: int | None,
) -> int:
    """Return the pool's conservative first-barrier memory bound for one SSD."""

    if physical_capacity_blocks <= 0:
        raise ValueError("physical_capacity_blocks must be positive")
    if initial_worker_memory_bytes is not None and initial_worker_memory_bytes <= 0:
        raise ValueError("initial_worker_memory_bytes must be positive")
    base = (
        physical_capacity_blocks * 8
        if initial_worker_memory_bytes is None
        else initial_worker_memory_bytes
    )
    return (
        (
            base * _WORKER_ESTIMATE_NUMERATOR
            + _WORKER_ESTIMATE_DENOMINATOR - 1
        )
        // _WORKER_ESTIMATE_DENOMINATOR
        + _WORKER_ESTIMATE_SLACK_BYTES
    )


def next_state_bytes_upper_bound(
    *,
    physical_capacity_blocks: int,
    segment_size_blocks: int,
    internal_placement: str,
    include_live_index: bool,
    live_count_layout: Mapping[int, int] | None = None,
) -> int:
    """Return the same per-SSD output reservation used by the pool scheduler."""

    if physical_capacity_blocks <= 0 or segment_size_blocks <= 0:
        raise ValueError("capacity and segment size must be positive")
    placement = internal_placement.replace("-", "_")
    metadata_record_bytes = (
        56 if placement == "minos" else 24 if placement == "sepbit" else 16
    )
    live_extent_record_bytes = 16 if include_live_index else 0
    live_count_bytes = 0
    if live_count_layout is not None:
        total_layout_segments = sum(live_count_layout.values())
        maximum_volume_id = max(live_count_layout, default=0)
        maximum_segment_index = max(live_count_layout.values(), default=1) - 1
        maximum_rows = min(physical_capacity_blocks, total_layout_segments)
        row_bytes = (
            len(str(maximum_volume_id))
            + len(str(max(0, maximum_segment_index)))
            + len(str(physical_capacity_blocks))
            + 3
        )
        live_count_bytes = maximum_rows * row_bytes + 128
    segment_count = physical_capacity_blocks // segment_size_blocks
    segment_record_bytes = 50 if placement in {"minos"} else 42
    checkpoint_geometry_bytes = segment_count * (segment_record_bytes + 4 * 4) + 4096
    adaptive_policy_bytes = 0
    if placement == "minos":
        # Paper parameters keep the 16 quantile estimators, ID-Vector slots,
        # virtual-to-physical map and their serialized state below this bound.
        adaptive_policy_bytes = 1024 * 1024
    fixed_slack_bytes = 64 * 1024 * 1024
    return (
        physical_capacity_blocks
        * (metadata_record_bytes + live_extent_record_bytes)
        + checkpoint_geometry_bytes
        + adaptive_policy_bytes
        + live_count_bytes
        + fixed_slack_bytes
    )


class CheckpointedSSDPool:
    """Advance SSD states atomically one device at a time; fail closed as a pool."""

    _BARRIER_MARKER = ".barrier-in-progress.json"
    _SNAPSHOT_MARKER = ".snapshot-complete.json"
    _FAILURE_MARKER = ".barrier-failure.json"

    def __init__(
        self,
        *,
        devices: Sequence[SSDDeviceSpec],
        base_config: SimulatorConfig,
        state_dir: Path | str,
        max_workers: int | None = None,
        min_free_bytes: int = 0,
        host_memory_reserve_bytes: int = 0,
        initial_worker_memory_bytes: int | None = None,
        resource_admission: object | None = None,
        live_count_layout: Mapping[int, int] | None = None,
        backend: EventBackend = run_event_file,
    ) -> None:
        self.devices = tuple(devices)
        if not self.devices:
            raise ValueError("SSD pool requires at least one device")
        if any(
            device.physical_capacity_blocks is None
            and base_config.physical_capacity_blocks is None
            for device in self.devices
        ):
            raise ValueError("stateful SSD pool requires fixed device geometry")
        self.base_config = base_config
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if any((self.state_dir / name).exists() for name in (
            self._BARRIER_MARKER, self._FAILURE_MARKER, self._BARRIER_MARKER + ".writing",
        )):
            raise ValueError(
                "SSD state directory contains an incomplete barrier; resume "
                "is not implemented"
            )
        existing_state = list(self.state_dir.glob("ssd-*"))
        if existing_state:
            raise ValueError(
                "SSD state directory is not empty; resume is not implemented"
            )
        self.max_workers = max_workers or len(self.devices)
        if self.max_workers <= 0:
            raise ValueError("max_workers must be positive")
        if min_free_bytes < 0:
            raise ValueError("min_free_bytes must be non-negative")
        self.min_free_bytes = min_free_bytes
        if host_memory_reserve_bytes < 0:
            raise ValueError("host_memory_reserve_bytes must be non-negative")
        if initial_worker_memory_bytes is not None and initial_worker_memory_bytes <= 0:
            raise ValueError("initial_worker_memory_bytes must be positive")
        self.host_memory_reserve_bytes = host_memory_reserve_bytes
        self.initial_worker_memory_bytes = initial_worker_memory_bytes
        # An optional caller-owned coordinator can share one resource budget
        # across independent pools and routing work. It owns admission only;
        # checkpoint publication and fail-closed semantics remain in this pool.
        self.resource_admission = resource_admission
        self.live_count_layout = (
            {int(volume_id): int(count) for volume_id, count in live_count_layout.items()}
            if live_count_layout is not None
            else None
        )
        self.live_count_layout_path = self.state_dir / ".live-count-layout.tsv"
        if self.live_count_layout is not None:
            write_live_count_layout(
                self.live_count_layout_path,
                self.live_count_layout,
            )
        self.backend = backend
        self._failed = False
        self._expected_live_pages_by_ssd: dict[int, int] = {}
        self.last_timing_by_ssd: dict[
            int, dict[str, int | float | str]
        ] = {}
        self.last_scheduler_diagnostics: dict[str, int | float | str] = {}
        self.last_checkpoint_selection_by_ssd: dict[
            int, dict[str, int | str]
        ] = {}
        self.last_mechanism_by_ssd: dict[int, dict[str, object]] = {}
        self.last_adaptive_by_ssd: dict[int, dict[str, object]] = {}
        self.last_policy_by_ssd: dict[int, dict[str, object]] = {}

    def checkpoint_path(self, ssd_id: int) -> Path:
        return self.state_dir / f"ssd-{ssd_id:04d}.checkpoint"

    def live_pages_path(self, ssd_id: int) -> Path:
        return self.state_dir / f"ssd-{ssd_id:04d}.live-pages.bin"

    def live_counts_path(self, ssd_id: int) -> Path:
        return self.state_dir / f"ssd-{ssd_id:04d}.live-counts.tsv"

    def _device(self, ssd_id: int) -> SSDDeviceSpec:
        for device in self.devices:
            if device.ssd_id == ssd_id:
                return device
        raise SSDPoolError(f"unknown SSD id {ssd_id}")

    @property
    def barrier_marker_path(self) -> Path:
        return self.state_dir / self._BARRIER_MARKER

    def _require_valid(self) -> None:
        if self._failed or self.barrier_marker_path.exists() or (self.state_dir / self._FAILURE_MARKER).exists():
            raise SSDPoolError("SSD pool is invalid after an incomplete barrier")

    def _record_failure(self, *, stage: str, ssd_ids: Sequence[int],
                        failed_ssd: int, failure: BaseException, committed: int = 0,
                        cleanup_errors: Sequence[str] = ()) -> None:
        self._failed = True
        payload = {
            "schema": "wasp-ssd-pool-barrier-v3", "status": "failed",
            "state_valid": False, "resumable": False,
            "checkpoint_commit": "rolling_per_ssd_fail_closed_v1",
            "stage": stage, "ssd_ids": sorted(ssd_ids), "failed_ssd": failed_ssd,
            "error": str(failure), "completed_workers_before_failure": committed,
            "cleanup_errors": list(cleanup_errors),
        }
        for path in (self.state_dir / self._FAILURE_MARKER, self.barrier_marker_path):
            try:
                self._atomic_json(path, payload)
            except OSError:
                # The in-progress marker also declares the state non-resumable;
                # preserve the original failure when the filesystem is unwritable.
                pass

    def _atomic_json(self, path: Path, payload: object) -> None:
        staging = path.with_suffix(path.suffix + ".writing")
        staging.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging.replace(path)

    def _device_capacity_blocks(self, ssd_id: int) -> int:
        device = self._device(ssd_id)
        capacity = (
            device.physical_capacity_blocks
            if device.physical_capacity_blocks is not None
            else self.base_config.physical_capacity_blocks
        )
        if capacity is None:
            raise SSDPoolError("SSD physical capacity is unavailable")
        return capacity

    def capacity_contracts(
        self,
        planned_live_data_capacity_blocks: int | Mapping[int, int] | None = None,
    ) -> dict[int, SSDCapacityContract]:
        """Resolve actual device geometry and independent nominal quotas."""

        result = {}
        for device in self.devices:
            planned = (planned_live_data_capacity_blocks.get(device.ssd_id)
                       if isinstance(planned_live_data_capacity_blocks, Mapping)
                       else planned_live_data_capacity_blocks)
            if isinstance(planned_live_data_capacity_blocks, Mapping) and planned is None:
                raise SSDPoolError(f"missing planned capacity for SSD {device.ssd_id}")
            result[device.ssd_id] = resolve_capacity_contract(
                self.base_config,
                physical_capacity_blocks=self._device_capacity_blocks(device.ssd_id),
                planned_live_data_capacity_blocks=planned,
                nominal_allocation_capacity_blocks=device.user_capacity_blocks,
            )
        return result

    def _worst_next_state_bytes(
        self,
        ssd_id: int,
        *,
        include_live_index: bool = True,
        include_live_counts: bool | None = None,
    ) -> int:
        """Conservative allocated-size bound for one worker's output files."""

        if include_live_counts is None:
            include_live_counts = self.live_count_layout is not None
        if include_live_counts and self.live_count_layout is None:
            raise SSDPoolError("live-count bound requires a Segment layout")
        return next_state_bytes_upper_bound(
            physical_capacity_blocks=self._device_capacity_blocks(ssd_id),
            segment_size_blocks=self.base_config.segment_size_blocks,
            internal_placement=self.base_config.internal_placement,
            include_live_index=include_live_index,
            live_count_layout=self.live_count_layout if include_live_counts else None,
        )

    @staticmethod
    def _checkpoint_structural_peak_bytes(checkpoint: Path) -> int | None:
        """Read a supported checkpoint's trailing structural peak scalar."""

        try:
            with checkpoint.open("rb") as handle:
                raw_size = handle.read(4)
                if len(raw_size) != 4:
                    return None
                (magic_size,) = struct.unpack("=I", raw_size)
                if magic_size <= 0 or magic_size > max(map(len, _CHECKPOINT_MAGICS)):
                    return None
                if handle.read(magic_size) not in _CHECKPOINT_MAGICS:
                    return None
                handle.seek(-8, os.SEEK_END)
                raw_peak = handle.read(8)
        except (OSError, ValueError):
            return None
        if len(raw_peak) != 8:
            return None
        (peak_bytes,) = struct.unpack("=Q", raw_peak)
        return peak_bytes if peak_bytes > 0 else None

    @staticmethod
    def _with_worker_memory_margin(base_bytes: int) -> int:
        return worker_memory_upper_bound(
            physical_capacity_blocks=1,
            initial_worker_memory_bytes=base_bytes,
        )

    def _estimated_worker_memory(self, ssd_id: int) -> _WorkerMemoryEstimate:
        """Estimate peak RSS without reducing the configured first-run floor."""

        checkpoint = self.checkpoint_path(ssd_id)
        if not checkpoint.is_file():
            initial = self.initial_worker_memory_bytes
            if initial is None:
                initial = self._device_capacity_blocks(ssd_id) * 8
            return _WorkerMemoryEstimate(
                self._with_worker_memory_margin(initial),
                "initial",
            )
        structural_peak = self._checkpoint_structural_peak_bytes(checkpoint)
        if structural_peak is not None:
            # File length is serialized state, not simultaneous resident
            # memory. A valid checkpoint high-water mark is authoritative.
            base = structural_peak
            source = "checkpoint_structural_peak"
        else:
            fixed_ftl_bytes = self._device_capacity_blocks(ssd_id) * 8
            checkpoint_bytes = checkpoint.stat().st_size
            base = (
                fixed_ftl_bytes
                + 2 * checkpoint_bytes
                + _WORKER_ESTIMATE_SLACK_BYTES
            )
            source = "checkpoint_size_fallback"
        initial_floor = self.initial_worker_memory_bytes
        if initial_floor is None:
            initial_floor = self._device_capacity_blocks(ssd_id) * 8
        if initial_floor > base:
            # A checkpoint records structural containers, not complete process
            # RSS.  It may raise a validated first-run budget as state grows,
            # but must not make later barriers less conservative.
            base = initial_floor
            source = "initial_floor"
        return _WorkerMemoryEstimate(
            self._with_worker_memory_margin(base),
            source,
        )

    def _memory_budget_at_barrier_start(self) -> tuple[int, int]:
        available = available_memory_bytes()
        if available <= 0:
            raise SSDPoolError(
                "host available memory is unavailable; cannot schedule SSD workers safely"
            )
        return available, max(0, available - self.host_memory_reserve_bytes)

    @staticmethod
    def _nearest_rank(values: Sequence[int], percentile: float) -> int:
        if not values:
            return 0
        ordered = sorted(values)
        index = max(0, math.ceil(percentile * len(ordered)) - 1)
        return ordered[index]

    def max_next_generation_bytes_upper_bound(
        self,
        *,
        include_live_index: bool = True,
        include_live_counts: bool | None = None,
    ) -> int:
        """Return the conservative maximum bytes held by concurrent `.next`."""

        per_device = sorted(
            (
                self._worst_next_state_bytes(
                    device.ssd_id,
                    include_live_index=include_live_index,
                    include_live_counts=include_live_counts,
                )
                for device in self.devices
            ),
            reverse=True,
        )
        return sum(per_device[:self.max_workers])

    @staticmethod
    def _allocated_bytes(paths: Sequence[Path]) -> int:
        total = 0
        for path in paths:
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            # Sparse logical length is not allocated storage. Platforms lacking
            # st_blocks conservatively keep the complete output reservation.
            total += max(0, getattr(stat, "st_blocks", 0)) * 512
        return total

    @classmethod
    def load_snapshot_metadata(cls, source_dir: Path | str) -> dict[str, object]:
        source = Path(source_dir)
        if any((source / name).exists() for name in (
            cls._BARRIER_MARKER, cls._FAILURE_MARKER, cls._BARRIER_MARKER + ".writing",
        )):
            raise SSDPoolError("cannot load an SSD snapshot marked invalid or incomplete")
        path = source / cls._SNAPSHOT_MARKER
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SSDPoolError(f"invalid/incomplete SSD state snapshot: {path}") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("schema") not in {
                "wasp-ssd-pool-snapshot-v1",
                "wasp-ssd-pool-snapshot-v2",
            }
            or payload.get("status") != "complete"
            or payload.get("state_valid") is False
        ):
            raise SSDPoolError(f"invalid/incomplete SSD state snapshot: {path}")
        return payload

    @classmethod
    def validate_snapshot(
        cls,
        source_dir: Path | str,
        *,
        expected_identity: str,
        expected_ssd_ids: Sequence[int],
    ) -> dict[str, object]:
        """Validate immutable snapshot identity and file completeness read-only."""

        source = Path(source_dir)
        metadata = cls.load_snapshot_metadata(source)
        if metadata.get("identity") != expected_identity:
            raise SSDPoolError("SSD state snapshot identity does not match replay")
        expected_ids = [int(ssd_id) for ssd_id in expected_ssd_ids]
        if metadata.get("ssd_ids") != expected_ids:
            raise SSDPoolError("SSD state snapshot device set does not match replay")
        schema = metadata.get("schema")
        for ssd_id in expected_ids:
            required = [source / f"ssd-{ssd_id:04d}.checkpoint"]
            required.append(
                source
                / (
                    f"ssd-{ssd_id:04d}.live-counts.tsv"
                    if schema == "wasp-ssd-pool-snapshot-v2"
                    else f"ssd-{ssd_id:04d}.live-pages.bin"
                )
            )
            missing = [path.name for path in required if not path.is_file()]
            if missing:
                raise SSDPoolError(
                    "SSD state snapshot is incomplete for "
                    f"SSD {ssd_id}: missing {', '.join(missing)}"
                )
        return metadata

    def stage_snapshot(self, destination: Path | str) -> None:
        """Hard-link the current immutable generation before it advances."""

        self._require_valid()
        target = Path(destination)
        if target.exists():
            raise SSDPoolError(f"SSD snapshot destination already exists: {target}")
        target.mkdir(parents=True)
        try:
            for device in self.devices:
                checkpoint = self.checkpoint_path(device.ssd_id)
                if not checkpoint.is_file():
                    raise SSDPoolError(
                        f"cannot snapshot missing SSD state: {checkpoint}"
                    )
                sources = [checkpoint]
                count_path = self.live_counts_path(device.ssd_id)
                live_path = self.live_pages_path(device.ssd_id)
                if self.live_count_layout is not None:
                    if not count_path.is_file():
                        raise SSDPoolError(
                            f"cannot snapshot missing SSD live counts: {count_path}"
                        )
                    sources.append(count_path)
                    if live_path.is_file():
                        sources.append(live_path)
                else:
                    if not live_path.is_file():
                        raise SSDPoolError(
                            f"cannot snapshot missing SSD state: {live_path}"
                        )
                    sources.append(live_path)
                for source in sources:
                    os.link(source, target / source.name)
        except BaseException:
            shutil.rmtree(target, ignore_errors=True)
            raise

    def complete_snapshot(
        self,
        destination: Path | str,
        *,
        metadata: Mapping[str, object],
    ) -> None:
        self._require_valid()
        target = Path(destination)
        if (target / self._SNAPSHOT_MARKER).exists():
            raise SSDPoolError("cannot overwrite a completed immutable SSD snapshot")
        checkpoint_bytes = 0
        live_index_bytes = 0
        live_count_bytes = 0
        for device in self.devices:
            checkpoint = target / self.checkpoint_path(device.ssd_id).name
            live_index = target / self.live_pages_path(device.ssd_id).name
            live_counts = target / self.live_counts_path(device.ssd_id).name
            if not checkpoint.is_file():
                raise SSDPoolError("SSD snapshot is missing a checkpoint")
            checkpoint_bytes += checkpoint.stat().st_size
            if self.live_count_layout is not None:
                if not live_counts.is_file():
                    raise SSDPoolError("SSD snapshot is missing live-page counts")
                live_count_bytes += live_counts.stat().st_size
                if live_index.is_file():
                    live_index_bytes += live_index.stat().st_size
            else:
                if not live_index.is_file():
                    raise SSDPoolError("SSD snapshot is missing a live-page index")
                live_index_bytes += live_index.stat().st_size
        schema = (
            "wasp-ssd-pool-snapshot-v2"
            if self.live_count_layout is not None
            else "wasp-ssd-pool-snapshot-v1"
        )
        expected_live_pages_by_ssd: dict[str, int] | None = None
        if self.live_count_layout is not None:
            missing_totals = [
                device.ssd_id
                for device in self.devices
                if device.ssd_id not in self._expected_live_pages_by_ssd
            ]
            if missing_totals:
                raise SSDPoolError(
                    "SSD snapshot is missing authoritative live-page totals for "
                    f"SSDs {missing_totals}"
                )
            expected_live_pages_by_ssd = {
                str(device.ssd_id): self._expected_live_pages_by_ssd[device.ssd_id]
                for device in self.devices
            }
        self._atomic_json(
            target / self._SNAPSHOT_MARKER,
            {
                **dict(metadata),
                "schema": schema,
                "status": "complete",
                "state_valid": True,
                "ssd_ids": [device.ssd_id for device in self.devices],
                "checkpoint_bytes": checkpoint_bytes,
                "live_index_bytes": live_index_bytes,
                "live_count_bytes": live_count_bytes,
                "state_bytes": (
                    checkpoint_bytes + live_index_bytes + live_count_bytes
                ),
                **(
                    {
                        "expected_live_pages_by_ssd": (
                            expected_live_pages_by_ssd
                        )
                    }
                    if expected_live_pages_by_ssd is not None
                    else {}
                ),
            },
        )

    @staticmethod
    def _snapshot_live_page_totals(
        metadata: Mapping[str, object],
        expected_ssd_ids: Sequence[int],
    ) -> dict[int, int] | None:
        """Recover exact per-SSD totals without reopening large checkpoints.

        New snapshots persist the totals directly.  Existing EXP-0030 prefix
        snapshots already retain the same authoritative simulator counters in
        the final prefix epoch, so they can be reused without a format rewrite.
        Other legacy snapshots keep the old lazy checkpoint-inspection path.
        """

        raw = metadata.get("expected_live_pages_by_ssd")
        source = "snapshot metadata"
        if raw is None:
            prefix_epochs = metadata.get("prefix_epochs")
            snapshot_timestamp = metadata.get("snapshot_timestamp_us")
            final_epoch = None
            if isinstance(prefix_epochs, list):
                matching = [
                    row
                    for row in prefix_epochs
                    if isinstance(row, dict)
                    and row.get("end_timestamp_us") == snapshot_timestamp
                ]
                if matching:
                    final_epoch = matching[-1]
            phase = (
                final_epoch.get("host_phase_by_ssd")
                if isinstance(final_epoch, dict)
                else None
            )
            if isinstance(phase, dict):
                raw = {
                    str(ssd_id): metrics.get("live_pages_after")
                    for ssd_id, metrics in phase.items()
                    if isinstance(metrics, dict)
                }
                source = "final prefix epoch"
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise SSDPoolError(f"invalid live-page totals in {source}")
        totals: dict[int, int] = {}
        for raw_ssd_id, value in raw.items():
            try:
                ssd_id = int(raw_ssd_id)
            except (TypeError, ValueError) as exc:
                raise SSDPoolError(
                    f"invalid SSD id in live-page totals from {source}"
                ) from exc
            if type(value) is not int or value < 0:
                raise SSDPoolError(
                    f"invalid SSD {ssd_id} live-page total in {source}"
                )
            totals[ssd_id] = value
        if set(totals) != set(expected_ssd_ids):
            raise SSDPoolError(
                f"live-page totals from {source} do not cover the snapshot SSD set"
            )
        return totals

    def restore_snapshot(
        self,
        source_dir: Path | str,
        *,
        expected_identity: str,
    ) -> dict[str, object]:
        """Attach one immutable snapshot to an otherwise empty pool."""

        self._require_valid()
        if any(self.state_dir.glob("ssd-*")):
            raise SSDPoolError("SSD pool must be empty before snapshot restore")
        source = Path(source_dir)
        expected_ids = [device.ssd_id for device in self.devices]
        metadata = self.validate_snapshot(
            source,
            expected_identity=expected_identity,
            expected_ssd_ids=expected_ids,
        )
        expected_live_pages = self._snapshot_live_page_totals(
            metadata,
            expected_ids,
        )
        linked: list[Path] = []
        try:
            schema = metadata.get("schema")
            for device in self.devices:
                destinations = [self.checkpoint_path(device.ssd_id)]
                if schema == "wasp-ssd-pool-snapshot-v2":
                    if self.live_count_layout is None:
                        raise SSDPoolError(
                            "v2 SSD snapshot requires a live-count layout"
                        )
                    destinations.append(self.live_counts_path(device.ssd_id))
                    snapshot_live = source / self.live_pages_path(
                        device.ssd_id
                    ).name
                    if snapshot_live.is_file():
                        destinations.append(self.live_pages_path(device.ssd_id))
                else:
                    destinations.append(self.live_pages_path(device.ssd_id))
                for destination in destinations:
                    origin = source / destination.name
                    if not origin.is_file():
                        raise SSDPoolError(
                            f"SSD state snapshot is missing {origin.name}"
                        )
                    os.link(origin, destination)
                    linked.append(destination)
        except BaseException:
            for path in linked:
                path.unlink(missing_ok=True)
            raise
        if expected_live_pages is not None:
            self._expected_live_pages_by_ssd.update(expected_live_pages)
        return metadata

    def advance(
        self,
        event_paths: Mapping[int, Path | Sequence[Path]],
        *,
        prefill_event_paths: Mapping[int, Path | Sequence[Path]] | None = None,
        measurement_start_host_pages: Mapping[int, int] | None = None,
        emit_live_pages: bool = True,
        emit_live_counts: bool | None = None,
        stage: str = "unspecified",
        barrier_validator: Callable[
            [Mapping[int, Mapping[str, int | bool]]], None
        ] | None = None,
        gc_mechanism_labels: Path | str | None = None,
        gc_mechanism_output_dir: Path | str | None = None,
        adaptive_mechanism_output_dir: Path | str | None = None,
    ) -> dict[int, dict[str, int | bool]]:
        """Commit each successful SSD's files, publishing results only after validation.

        Replacing a current inode releases unshared old storage immediately.
        Independent snapshot hard links remain immutable. A partial failure
        invalidates the pool; the files are diagnostic state, not a rollback.
        """
        self._require_valid()
        if emit_live_counts is None:
            emit_live_counts = self.live_count_layout is not None
        if emit_live_counts and self.live_count_layout is None:
            raise SSDPoolError("live-count output requires a Segment layout")
        mechanism_labels = (
            Path(gc_mechanism_labels)
            if gc_mechanism_labels is not None else None
        )
        mechanism_dir = (
            Path(gc_mechanism_output_dir)
            if gc_mechanism_output_dir is not None else None
        )
        if (mechanism_labels is None) != (mechanism_dir is None):
            raise SSDPoolError(
                "GC mechanism labels and output directory must be supplied together"
            )
        if mechanism_dir is not None:
            if any(self.checkpoint_path(ssd).exists() for ssd in event_paths):
                raise SSDPoolError(
                    "GC mechanism diagnostics require a single empty-start stage"
                )
            mechanism_dir.mkdir(parents=True, exist_ok=True)
        adaptive_dir = (
            Path(adaptive_mechanism_output_dir)
            if adaptive_mechanism_output_dir is not None else None
        )
        if adaptive_dir is not None:
            if any(self.checkpoint_path(ssd).exists() for ssd in event_paths):
                raise SSDPoolError(
                    "adaptive mechanism diagnostics require a single empty-start stage"
                )
            adaptive_dir.mkdir(parents=True, exist_ok=True)
        if not event_paths:
            self.last_timing_by_ssd = {}
            self.last_mechanism_by_ssd = {}
            self.last_adaptive_by_ssd = {}
            self.last_policy_by_ssd = {}
            self.last_scheduler_diagnostics = {}
            return {}
        if (prefill_event_paths is None) != (measurement_start_host_pages is None):
            raise SSDPoolError(
                "prefill event paths and measurement boundaries must be supplied together"
            )
        if prefill_event_paths is not None:
            if set(prefill_event_paths) != set(event_paths) or set(measurement_start_host_pages) != set(event_paths):
                raise SSDPoolError("prefill inputs must cover exactly the replay SSD set")
            if any(self.checkpoint_path(ssd).exists() for ssd in event_paths):
                raise SSDPoolError("prefill requires a fresh SSD state")
            if any(int(value) < 0 for value in measurement_start_host_pages.values()):
                raise SSDPoolError("measurement boundaries must be non-negative")
        unknown = sorted(set(event_paths) - {device.ssd_id for device in self.devices})
        if unknown:
            raise SSDPoolError(f"events reference unknown SSDs: {unknown}")
        next_paths = {
            ssd: (self.checkpoint_path(ssd).with_suffix(".checkpoint.next"),
                  self.live_pages_path(ssd).with_suffix(".bin.next"),
                  self.live_counts_path(ssd).with_suffix(".tsv.next"))
            for ssd in event_paths
        }
        mechanism_paths = {
            ssd: (
                mechanism_dir / f"ssd-{ssd:04d}.json",
                mechanism_dir / f"ssd-{ssd:04d}.json.next",
            )
            for ssd in event_paths
        } if mechanism_dir is not None else {}
        adaptive_paths = {
            ssd: (
                adaptive_dir / f"ssd-{ssd:04d}.json",
                adaptive_dir / f"ssd-{ssd:04d}.json.next",
            )
            for ssd in event_paths
        } if adaptive_dir is not None else {}
        output_bounds = {ssd: self._worst_next_state_bytes(
            ssd,
            include_live_index=emit_live_pages,
            include_live_counts=emit_live_counts,
        )
                         for ssd in event_paths}
        results: dict[int, StatefulSimulationResult] = {}

        def estimated_work_bytes(
            item: tuple[int, Path | Sequence[Path]],
        ) -> int:
            """Use existing input bytes as a zero-scan LPT work proxy."""

            ssd_id, event_path = item
            ordered_paths = (
                (event_path,)
                if isinstance(event_path, Path)
                else tuple(event_path)
            )
            checkpoint = self.checkpoint_path(ssd_id)
            checkpoint_bytes = (
                checkpoint.stat().st_size if checkpoint.is_file() else 0
            )
            event_bytes = 0
            for path in ordered_paths:
                try:
                    event_bytes += path.stat().st_size
                except FileNotFoundError:
                    # Preserve the backend as the authority for missing-input
                    # errors; the scheduling hint must not change validation.
                    pass
            if prefill_event_paths is not None:
                prefill = prefill_event_paths[ssd_id]
                prefill_paths = (prefill,) if isinstance(prefill, Path) else tuple(prefill)
                for path in prefill_paths:
                    try:
                        event_bytes += path.stat().st_size
                    except FileNotFoundError:
                        pass
            return checkpoint_bytes + event_bytes

        estimated_work_by_ssd = {
            ssd_id: estimated_work_bytes((ssd_id, event_path))
            for ssd_id, event_path in event_paths.items()
        }
        memory_available_at_start, effective_memory_budget = (
            self._memory_budget_at_barrier_start()
            if self.resource_admission is None else (0, 0)
        )
        memory_estimates = {
            ssd_id: self._estimated_worker_memory(ssd_id)
            for ssd_id in event_paths
        }
        estimate_values = [estimate.bytes for estimate in memory_estimates.values()]
        estimate_source_counts = {
            source: sum(
                estimate.source == source for estimate in memory_estimates.values()
            )
            for source in (
                "initial",
                "initial_floor",
                "checkpoint_structural_peak",
                "checkpoint_size_fallback",
            )
        }
        work = deque(sorted(
            event_paths.items(),
            key=lambda item: (-estimated_work_by_ssd[item[0]], item[0]),
        ))
        pending: dict[Future[StatefulSimulationResult], tuple[int, int]] = {}
        resource_leases: dict[Future[StatefulSimulationResult], object] = {}
        peak_workers = peak_estimated_memory = 0
        disk_limited_rounds = memory_limited_rounds = capacity_waits = 0
        committed = 0
        failed_ssd = -1

        def run_one(
            ssd_id: int,
            event_path: Path | Sequence[Path],
        ) -> StatefulSimulationResult:
            checkpoint = self.checkpoint_path(ssd_id)
            checkpoint_out, live_out, count_out = next_paths[ssd_id]
            config = replace(
                self.base_config,
                physical_capacity_blocks=self._device_capacity_blocks(ssd_id),
            )
            arguments = {
                "config": config, "checkpoint_in": checkpoint if checkpoint.exists() else None,
                "checkpoint_out": checkpoint_out, "live_pages_out": live_out if emit_live_pages else None,
            }
            if emit_live_counts:
                arguments.update(live_counts_layout=self.live_count_layout_path, live_counts_out=count_out)
            if mechanism_dir is not None and mechanism_labels is not None:
                _final, mechanism_next = mechanism_paths[ssd_id]
                arguments.update(
                    gc_mechanism_labels=mechanism_labels,
                    gc_mechanism_out=mechanism_next,
                )
            if adaptive_dir is not None:
                arguments.update(adaptive_mechanism_out=adaptive_paths[ssd_id][1])
            if prefill_event_paths is not None and measurement_start_host_pages is not None:
                prefill = prefill_event_paths[ssd_id]
                arguments.update(
                    prefill_event_paths=(prefill,) if isinstance(prefill, Path) else tuple(prefill),
                    measurement_start_host_pages=int(
                        measurement_start_host_pages[ssd_id]
                    ),
                )
            ordered_paths = (
                (event_path,)
                if isinstance(event_path, Path)
                else tuple(event_path)
            )
            if not ordered_paths:
                raise SSDPoolError(
                    f"SSD {ssd_id} has no event files for stage {stage}"
                )
            if len(ordered_paths) == 1:
                return self.backend(ordered_paths[0], **arguments)
            if self.backend is run_event_file:
                return run_event_files(ordered_paths, **arguments)
            return self.backend(ordered_paths, **arguments)

        def submit_ready(executor: ThreadPoolExecutor) -> None:
            nonlocal peak_workers, peak_estimated_memory
            nonlocal disk_limited_rounds, memory_limited_rounds, capacity_waits
            slots = self.max_workers - len(pending)
            if not work or slots <= 0:
                return
            if self.resource_admission is not None:
                deferred = deque()
                for _ in range(len(work)):
                    if len(pending) >= self.max_workers:
                        break
                    ssd, event = work.popleft()
                    memory = memory_estimates[ssd].bytes
                    lease = self.resource_admission.try_acquire(
                        memory_bytes=memory,
                        disk_bytes=output_bounds[ssd],
                        output_paths=next_paths[ssd],
                    )
                    if lease is None:
                        deferred.append((ssd, event))
                        capacity_waits += 1
                        continue
                    try:
                        future = executor.submit(run_one, ssd, event)
                    except BaseException:
                        self.resource_admission.release(lease)
                        raise
                    pending[future] = (ssd, memory)
                    resource_leases[future] = lease
                work.extendleft(reversed(deferred))
                peak_workers = max(peak_workers, len(pending))
                peak_estimated_memory = max(
                    peak_estimated_memory,
                    sum(memory for _ssd, memory in pending.values()),
                )
                return
            # Sample allocated outputs BEFORE free space: writes occurring between
            # these observations only make the remaining reservation conservative.
            unwritten = sum(max(0, output_bounds[ssd] - self._allocated_bytes(next_paths[ssd]))
                            for ssd, _memory in pending.values())
            free = shutil.disk_usage(self.state_dir).free
            disk_available = free - self.min_free_bytes - unwritten
            memory_used = sum(memory for _ssd, memory in pending.values())
            selected = []
            deferred = deque()
            disk_limited = False
            memory_limited = False
            memory_fits = []
            while work and len(selected) < slots:
                ssd, event = work.popleft()
                memory = memory_estimates[ssd].bytes
                if memory <= effective_memory_budget:
                    memory_fits.append(ssd)
                if memory_used + memory > effective_memory_budget:
                    memory_limited = True
                    deferred.append((ssd, event))
                    continue
                if output_bounds[ssd] > disk_available:
                    disk_limited = True
                    deferred.append((ssd, event))
                    continue
                selected.append((ssd, event, memory))
                disk_available -= output_bounds[ssd]
                memory_used += memory
            work.extendleft(reversed(deferred))
            if disk_limited:
                disk_limited_rounds += 1
            if memory_limited:
                memory_limited_rounds += 1
            if not selected:
                if pending:
                    capacity_waits += 1
                    return
                if memory_fits:
                    smallest = min(output_bounds[ssd] for ssd in memory_fits)
                    raise SSDPoolError(
                        "insufficient free space for one SSD output: "
                        f"available={free} required={self.min_free_bytes + smallest} "
                        f"reserve={self.min_free_bytes}"
                    )
                smallest = min(memory_estimates[ssd].bytes for ssd, _event in work)
                raise SSDPoolError(
                    "no SSD worker fits available host memory: "
                    f"mem_available={memory_available_at_start} "
                    f"reserve={self.host_memory_reserve_bytes} "
                    f"worker_budget={effective_memory_budget} "
                    f"smallest_worker_estimate={smallest}"
                )
            for ssd, event, memory in selected:
                pending[executor.submit(run_one, ssd, event)] = (ssd, memory)
            peak_workers = max(peak_workers, len(pending))
            peak_estimated_memory = max(peak_estimated_memory, sum(memory for _ssd, memory in pending.values()))

        try:
            self._atomic_json(self.barrier_marker_path, {
                "schema": "wasp-ssd-pool-barrier-v3", "status": "in_progress",
                "state_valid": False, "resumable": False,
                "checkpoint_commit": "rolling_per_ssd_fail_closed_v1",
                "stage": stage, "ssd_ids": sorted(event_paths),
            })
            for paths in next_paths.values():
                for path in paths:
                    path.unlink(missing_ok=True)
            for final, staging in (*mechanism_paths.values(), *adaptive_paths.values()):
                final.unlink(missing_ok=True)
                staging.unlink(missing_ok=True)
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                try:
                    while work or pending:
                        failed_ssd = -1
                        submit_ready(executor)
                        if not pending:
                            # Another pool or prepare task may own all leases;
                            # it is not evidence that this pool cannot fit.
                            self.resource_admission.wait_for_change(timeout=1.0)
                            continue
                        done, _ = wait(
                            pending, return_when=FIRST_COMPLETED,
                            timeout=1.0 if self.resource_admission is not None else None,
                        )
                        for future in sorted(done, key=lambda item: pending[item][0]):
                            failed_ssd, _memory = pending.pop(future)
                            lease = resource_leases.pop(future, None)
                            try:
                                result = future.result()
                            finally:
                                if lease is not None:
                                    self.resource_admission.release(lease)
                            result.require_success()
                            checkpoint_out, live_out, count_out = next_paths[failed_ssd]
                            if not checkpoint_out.is_file() or (emit_live_pages and not live_out.is_file()) or (
                                emit_live_counts and not count_out.is_file()
                            ):
                                raise SSDPoolError(f"SSD {failed_ssd} did not publish checkpoint/live-page output")
                            if mechanism_dir is not None:
                                _final, mechanism_next = mechanism_paths[failed_ssd]
                                if (
                                    not mechanism_next.is_file()
                                    or result.mechanism_metrics is None
                                ):
                                    raise SSDPoolError(
                                        f"SSD {failed_ssd} did not publish GC mechanism diagnostics"
                                    )
                            if adaptive_dir is not None and (
                                not adaptive_paths[failed_ssd][1].is_file()
                                or getattr(result, "adaptive_metrics", None) is None
                            ):
                                raise SSDPoolError(
                                    f"SSD {failed_ssd} did not publish adaptive mechanism diagnostics"
                                )
                            if emit_live_counts:
                                self._validated_live_counts(
                                    count_out, ssd_id=failed_ssd, expected=result.event_metrics.get("live_pages_after"),
                                )
                            checkpoint_out.replace(self.checkpoint_path(failed_ssd))
                            if emit_live_pages:
                                live_out.replace(self.live_pages_path(failed_ssd))
                            else:
                                self.live_pages_path(failed_ssd).unlink(missing_ok=True)
                            if emit_live_counts:
                                count_out.replace(self.live_counts_path(failed_ssd))
                            else:
                                self.live_counts_path(failed_ssd).unlink(missing_ok=True)
                            results[failed_ssd] = result
                            committed += 1
                except BaseException:
                    for future in pending:
                        future.cancel()
                    raise
            failed_ssd = -1
            metrics = {ssd: dict(result.event_metrics) for ssd, result in sorted(results.items())}
            if barrier_validator is not None:
                barrier_validator(metrics)
            for ssd, (final, staging) in sorted((*mechanism_paths.items(), *adaptive_paths.items())):
                staging.replace(final)
            for ssd, result in results.items():
                total = result.event_metrics.get("live_pages_after")
                if type(total) is int and total >= 0:
                    self._expected_live_pages_by_ssd[ssd] = total
                else:
                    self._expected_live_pages_by_ssd.pop(ssd, None)
            self.last_timing_by_ssd = {
                ssd: dict(getattr(result, "timing_metrics", {})) for ssd, result in sorted(results.items())
            }
            self.last_mechanism_by_ssd = {
                ssd: dict(getattr(result, "mechanism_metrics", None) or {})
                for ssd, result in sorted(results.items())
            }
            self.last_adaptive_by_ssd = {
                ssd: dict(getattr(result, "adaptive_metrics", None) or {})
                for ssd, result in sorted(results.items())
            }
            self.last_policy_by_ssd = {}
            for ssd, result in sorted(results.items()):
                simulation = getattr(result, "simulation", None)
                diagnostics = getattr(simulation, "policy_diagnostics", None)
                if diagnostics:
                    self.last_policy_by_ssd[ssd] = dict(diagnostics)
            self.last_scheduler_diagnostics = {
                "configured_max_workers": self.max_workers,
                "shared_resource_admission": int(self.resource_admission is not None),
                "mem_available_bytes_at_barrier_start": memory_available_at_start,
                "host_memory_reserve_bytes": self.host_memory_reserve_bytes,
                "effective_worker_memory_budget_bytes": effective_memory_budget,
                "min_free_bytes": self.min_free_bytes, "peak_active_workers": peak_workers,
                "peak_estimated_worker_memory_bytes": peak_estimated_memory,
                "worker_memory_estimate_min_bytes": min(estimate_values, default=0),
                "worker_memory_estimate_p50_bytes": self._nearest_rank(estimate_values, 0.50),
                "worker_memory_estimate_p95_bytes": self._nearest_rank(estimate_values, 0.95),
                "worker_memory_estimate_max_bytes": max(estimate_values, default=0),
                "worker_estimate_initial_count": estimate_source_counts["initial"],
                "worker_estimate_initial_floor_count": estimate_source_counts[
                    "initial_floor"
                ],
                "worker_estimate_checkpoint_structural_count": estimate_source_counts[
                    "checkpoint_structural_peak"
                ],
                "worker_estimate_checkpoint_size_fallback_count": estimate_source_counts[
                    "checkpoint_size_fallback"
                ],
                "disk_limited_submission_rounds": disk_limited_rounds,
                "memory_limited_submission_rounds": memory_limited_rounds,
                "pending_waits_for_capacity": capacity_waits,
                "largest_estimated_work_bytes": max(
                    estimated_work_by_ssd.values(), default=0
                ),
            }
            self.barrier_marker_path.unlink()
            return metrics
        except BaseException as exc:
            # ThreadPoolExecutor has already joined running backends here.
            # Failed, cancelled and unconsumed completed futures release their
            # leases only once no native process can still use the reservation.
            for lease in resource_leases.values():
                self.resource_admission.release(lease)
            resource_leases.clear()
            self._failed = True
            cleanup_errors = []
            for paths in next_paths.values():
                for path in paths:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError as cleanup_error:
                        cleanup_errors.append(str(cleanup_error))
            for _final, staging in (*mechanism_paths.values(), *adaptive_paths.values()):
                try:
                    staging.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    cleanup_errors.append(str(cleanup_error))
            self._record_failure(stage=stage, ssd_ids=tuple(event_paths),
                failed_ssd=failed_ssd, failure=exc, committed=committed, cleanup_errors=cleanup_errors)
            label = f"SSD {failed_ssd}" if failed_ssd >= 0 else "SSD pool"
            raise SSDPoolError(f"{label} failed during bounded cluster barrier (stage={stage}, state_valid=False): {exc}") from exc

    def live_extents(
        self,
        ssd_ids: Sequence[int] | None = None,
    ) -> dict[int, tuple[LivePageExtent, ...]]:
        selected = self.devices if ssd_ids is None else tuple(
            self._device(ssd_id) for ssd_id in ssd_ids
        )
        self._ensure_derived_state(
            tuple(device.ssd_id for device in selected),
            live_pages=True,
            live_counts=False,
        )
        result = {}
        for device in selected:
            path = self.live_pages_path(device.ssd_id)
            if not path.is_file():
                raise SSDPoolError(f"missing live-page index for SSD {device.ssd_id}")
            result[device.ssd_id] = tuple(iter_live_page_extents(path))
        return result

    def live_extent_paths(self, ssd_ids: Sequence[int]) -> dict[int, Path]:
        """Return lazily exported indexes without materializing Python tuples."""

        selected = tuple(self._device(ssd_id) for ssd_id in ssd_ids)
        self._ensure_derived_state(
            tuple(device.ssd_id for device in selected),
            live_pages=True,
            live_counts=False,
        )
        return {
            device.ssd_id: self.live_pages_path(device.ssd_id)
            for device in selected
        }

    def extract_selected_live_extents(
        self,
        selections_by_ssd: Mapping[
            int, Sequence[tuple[int, int, int, int]]
        ],
        *,
        output_directory: Path,
    ) -> dict[int, Path]:
        """Scan only checkpoint metadata and export current-plan live extents."""

        self._require_valid()
        unknown = sorted(
            set(selections_by_ssd) - {device.ssd_id for device in self.devices}
        )
        if unknown:
            raise SSDPoolError(
                f"live Segment selections reference unknown SSDs: {unknown}"
            )
        output_directory.mkdir(parents=True, exist_ok=True)

        def extract_one(
            ssd_id: int,
            rows: Sequence[tuple[int, int, int, int]],
        ) -> tuple[int, Path, dict[str, int | str]]:
            checkpoint = self.checkpoint_path(ssd_id)
            if not checkpoint.is_file():
                raise SSDPoolError(f"missing checkpoint for SSD {ssd_id}")
            selection_path = (
                output_directory / f"ssd-{ssd_id:04d}.selection.tsv"
            )
            output_path = (
                output_directory / f"ssd-{ssd_id:04d}.selected-live.bin"
            )
            write_live_segment_selection(selection_path, rows)
            device = self._device(ssd_id)
            config = replace(
                self.base_config,
                physical_capacity_blocks=(
                    device.physical_capacity_blocks
                    if device.physical_capacity_blocks is not None
                    else self.base_config.physical_capacity_blocks
                ),
            )
            metrics = extract_checkpoint_live_segments(
                checkpoint,
                config=config,
                selection_path=selection_path,
                output_path=output_path,
            )
            metrics = dict(metrics)
            metrics["selection_input_bytes"] = selection_path.stat().st_size
            selection_path.unlink(missing_ok=True)
            return ssd_id, output_path, metrics

        outputs: dict[int, Path] = {}
        diagnostics: dict[int, dict[str, int | str]] = {}
        workers = min(self.max_workers, len(selections_by_ssd))
        if workers == 0:
            self.last_checkpoint_selection_by_ssd = {}
            return {}
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(extract_one, ssd_id, tuple(rows)): ssd_id
                    for ssd_id, rows in sorted(selections_by_ssd.items())
                }
                for future in futures:
                    ssd_id, path, metrics = future.result()
                    outputs[ssd_id] = path
                    diagnostics[ssd_id] = metrics
        except BaseException as exc:
            for path in output_directory.glob("*.selected-live.bin"):
                path.unlink(missing_ok=True)
            for path in output_directory.glob("*.selection.tsv"):
                path.unlink(missing_ok=True)
            raise SSDPoolError(
                f"selective checkpoint extraction failed: {exc}"
            ) from exc
        self.last_checkpoint_selection_by_ssd = dict(sorted(diagnostics.items()))
        return dict(sorted(outputs.items()))

    def live_counts(self) -> dict[int, tuple[LivePageCount, ...]]:
        """Return exact native per-Segment counts without expanding extents."""

        self._require_valid()
        if self.live_count_layout is None:
            raise SSDPoolError("SSD pool has no live-count layout")
        ssd_ids = tuple(device.ssd_id for device in self.devices)
        try:
            self._ensure_derived_state(
                ssd_ids,
                live_pages=False,
                live_counts=True,
            )
            return {
                ssd_id: self._validated_live_counts(
                    self.live_counts_path(ssd_id), ssd_id=ssd_id,
                    expected=self._expected_live_pages_by_ssd.get(ssd_id),
                )
                for ssd_id in ssd_ids
            }
        except BaseException as exc:
            self._record_failure(stage="live_count_validation", ssd_ids=ssd_ids, failed_ssd=-1, failure=exc)
            raise

    @staticmethod
    def _validated_live_counts(
        path: Path, *, ssd_id: int, expected: object,
    ) -> tuple[LivePageCount, ...]:
        if type(expected) is not int or expected < 0:
            raise SSDPoolError(f"SSD {ssd_id} is missing an exact live_pages_after total")
        rows = tuple(iter_live_page_counts(path))
        total = sum(row.live_pages for row in rows)
        if total != expected:
            raise SSDPoolError(
                f"SSD {ssd_id} live-count total mismatch: sidecar={total}, checkpoint={expected}"
            )
        return rows

    def _ensure_derived_state(
        self,
        ssd_ids: Sequence[int],
        *,
        live_pages: bool,
        live_counts: bool,
    ) -> None:
        """Lazily derive migration-only state from immutable checkpoints."""

        self._require_valid()
        if live_counts and self.live_count_layout is None:
            raise SSDPoolError("SSD pool has no live-count layout")
        missing = [
            ssd_id
            for ssd_id in ssd_ids
            if (
                live_pages and not self.live_pages_path(ssd_id).is_file()
            ) or (
                live_counts and (
                    not self.live_counts_path(ssd_id).is_file()
                    or ssd_id not in self._expected_live_pages_by_ssd
                )
            )
        ]
        if not missing:
            return

        def inspect_one(ssd_id: int) -> None:
            checkpoint = self.checkpoint_path(ssd_id)
            if not checkpoint.is_file():
                raise SSDPoolError(f"missing checkpoint for SSD {ssd_id}")
            device = self._device(ssd_id)
            config = replace(
                self.base_config,
                physical_capacity_blocks=(
                    device.physical_capacity_blocks
                    if device.physical_capacity_blocks is not None
                    else self.base_config.physical_capacity_blocks
                ),
            )
            page_output = (
                self.live_pages_path(ssd_id).with_suffix(".bin.inspecting")
                if live_pages and not self.live_pages_path(ssd_id).is_file()
                else None
            )
            count_output = (
                self.live_counts_path(ssd_id).with_suffix(".tsv.inspecting")
                if live_counts and (
                    not self.live_counts_path(ssd_id).is_file()
                    or ssd_id not in self._expected_live_pages_by_ssd
                )
                else None
            )
            try:
                inspection = inspect_checkpoint(
                    checkpoint,
                    config=config,
                    live_pages_out=page_output,
                    live_counts_layout=(
                        self.live_count_layout_path
                        if count_output is not None
                        else None
                    ),
                    live_counts_out=count_output,
                )
                expected = inspection.get("live_pages")
                if live_counts:
                    self._validated_live_counts(
                        count_output or self.live_counts_path(ssd_id),
                        ssd_id=ssd_id, expected=expected,
                    )
                    if count_output is not None and self.live_counts_path(ssd_id).is_file():
                        self._validated_live_counts(
                            self.live_counts_path(ssd_id), ssd_id=ssd_id, expected=expected,
                        )
                if page_output is not None:
                    page_output.replace(self.live_pages_path(ssd_id))
                if count_output is not None:
                    count_output.replace(self.live_counts_path(ssd_id))
                if type(expected) is int and expected >= 0:
                    self._expected_live_pages_by_ssd[ssd_id] = expected
            except BaseException:
                if page_output is not None:
                    page_output.unlink(missing_ok=True)
                if count_output is not None:
                    count_output.unlink(missing_ok=True)
                raise

        inspection_workers = min(self.max_workers, len(missing))
        available, memory_budget = self._memory_budget_at_barrier_start()
        largest_estimate = max(
            self._estimated_worker_memory(ssd_id).bytes
            for ssd_id in missing
        )
        if largest_estimate > memory_budget:
            raise SSDPoolError(
                "checkpoint inspection estimate exceeds available host memory: "
                f"mem_available={available} "
                f"reserve={self.host_memory_reserve_bytes} "
                f"worker_budget={memory_budget} "
                f"largest_worker_estimate={largest_estimate}"
            )
        inspection_workers = min(
            inspection_workers,
            max(1, memory_budget // largest_estimate),
        )
        with ThreadPoolExecutor(max_workers=inspection_workers) as executor:
            futures = {executor.submit(inspect_one, ssd_id): ssd_id for ssd_id in missing}
            for future in futures:
                try:
                    future.result()
                except BaseException as exc:
                    self._record_failure(stage="checkpoint_inspection", ssd_ids=ssd_ids,
                                         failed_ssd=futures[future], failure=exc)
                    raise SSDPoolError(
                        f"SSD {futures[future]} checkpoint inspection failed: {exc}"
                    ) from exc


__all__ = [
    "CheckpointedSSDPool",
    "SSDPoolError",
    "available_memory_bytes",
    "next_state_bytes_upper_bound",
    "worker_memory_upper_bound",
]
