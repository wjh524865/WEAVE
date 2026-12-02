"""Python control plane for the C++ file-replay simulator."""
from __future__ import annotations

import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import MutableMapping

from weave.simulator.config import LOGICAL_BLOCK_SIZE_BYTES, SimulatorConfig, internal_policy_arguments
from weave.simulator.prefill import TraceWssPrefillPlan
from weave.simulator.result import SimulationResult, parse_simulator_output


REPLAY_MANIFEST_SCHEMA = "wasp-replay-v1"


def _hex_text(value: str | Path) -> str:
    return str(value).encode("utf-8").hex()


def _normalized_timestamp(value: str) -> str:
    return datetime.fromisoformat(value).isoformat(
        sep=" ",
        timespec="microseconds",
    )


def write_replay_manifest(
    path: Path,
    plan: TraceWssPrefillPlan,
    *,
    time_start: str,
    time_end: str,
    window_seconds: int,
    bit_quantiles: int,
    emit_features: bool,
) -> None:
    """Write the compact manifest consumed directly by C++."""

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if bit_quantiles <= 0:
        raise ValueError("bit_quantiles must be positive")
    if not plan.members:
        raise ValueError("replay requires at least one source")

    lines = [
        REPLAY_MANIFEST_SCHEMA,
        f"time_start\t{_hex_text(_normalized_timestamp(time_start))}",
        f"time_end\t{_hex_text(_normalized_timestamp(time_end))}",
        f"window_seconds\t{window_seconds}",
        f"bit_quantiles\t{bit_quantiles}",
        f"expected_wss\t{plan.total_unique_vbas}",
        f"emit_features\t{int(emit_features)}",
        f"source_count\t{len(plan.members)}",
    ]
    for source_index, member in enumerate(plan.members):
        numeric_disk_id = (
            "-" if member.numeric_disk_id is None
            else str(member.numeric_disk_id)
        )
        lines.append("\t".join((
            "source",
            str(source_index),
            numeric_disk_id,
            str(member.unique_vbas),
            str(member.extent_count),
            _hex_text(member.disk_id or ""),
            _hex_text(member.temp_path),
            _hex_text(member.index_path),
            "4k",
        )))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_replay(
    plan: TraceWssPrefillPlan,
    *,
    config: SimulatorConfig,
    time_start: str,
    time_end: str,
    window_seconds: int = 3600,
    bit_quantiles: int = 500,
    emit_features: bool = False,
    timing: MutableMapping[str, object] | None = None,
) -> SimulationResult:
    """Run one workload; request records never cross Python stdin."""

    config.validate()
    if config.physical_capacity_blocks is None:
        raise ValueError("physical_capacity_blocks must be resolved first")
    if (
        config.vba_estimate is not None
        and config.vba_estimate != plan.total_unique_vbas
    ):
        raise ValueError(
            "profile WSS does not match simulator vba_estimate: "
            f"{plan.total_unique_vbas} != {config.vba_estimate}"
        )

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="wasp-replay-") as temp_dir:
        manifest_path = Path(temp_dir) / "replay.manifest"
        manifest_started = time.perf_counter()
        write_replay_manifest(
            manifest_path,
            plan,
            time_start=time_start,
            time_end=time_end,
            window_seconds=window_seconds,
            bit_quantiles=bit_quantiles,
            emit_features=emit_features,
        )
        manifest_write_seconds = time.perf_counter() - manifest_started

        command = [
            str(config.binary),
            "--replay-manifest",
            str(manifest_path),
            "--internal-placement",
            config.internal_placement.replace("-", "_"),
            "--gc-policy",
            config.gc_policy.replace("-", "_"),
            "--segment-size-blocks",
            str(config.segment_size_blocks),
            "--physical-capacity-blocks",
            str(config.physical_capacity_blocks),
            "--logical-block-size-bytes",
            str(LOGICAL_BLOCK_SIZE_BYTES),
        ]
        command.extend(internal_policy_arguments(config))
        if config.gc_trigger_free_segments is not None:
            command.extend([
                "--gc-trigger-free-segments",
                str(config.gc_trigger_free_segments),
            ])
        if config.vba_estimate is not None:
            command.extend(["--vba-estimate", str(config.vba_estimate)])
        if config.debug:
            command.append("--debug")

        child_started = time.perf_counter()
        process = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        child_wall_seconds = time.perf_counter() - child_started

    output = process.stdout
    if process.stderr:
        if output and not output.endswith("\n"):
            output += "\n"
        output += process.stderr
    if timing is not None:
        timing.update({
            "schema": "simulator-runner-v1",
            "total_seconds": time.perf_counter() - started,
            "manifest_write_seconds": manifest_write_seconds,
            "child_wall_seconds": child_wall_seconds,
            "source_count": len(plan.members),
            "expected_wss": plan.total_unique_vbas,
            "emit_features": emit_features,
            "returncode": process.returncode,
        })
    return parse_simulator_output(process.returncode, output)
