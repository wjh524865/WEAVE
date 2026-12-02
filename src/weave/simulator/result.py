"""Structured parsing for SSD simulator output."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any


_WAF_RE = re.compile(r"Write amplification factor:\s*([0-9]+(?:\.[0-9]+)?)")
_HOST_WRITES_RE = re.compile(r"User write blocks:\s*(\d+)")
_MIGRATION_WRITES_RE = re.compile(r"Migration write blocks:\s*(\d+)")
_GC_WRITES_RE = re.compile(r"GC write blocks:\s*(\d+)")
_TIMING_RE = re.compile(r"^timing_json:\s*(\{.*\})$", re.MULTILINE)
_FEATURE_RE = re.compile(
    r"^mixed_features_json:\s*(\{.*\})$",
    re.MULTILINE,
)
_MINOS_STATE_RE = re.compile(r"^minos_policy_state:\s*(.+)$", re.MULTILINE)
_MINOS_SOURCE_RE = re.compile(r"^minos_source_sha256:\s*(\S+)$", re.MULTILINE)
_MINOS_FRONTIERS_RE = re.compile(r"^minos_active_frontiers:\s*(\d+)$", re.MULTILINE)
_ERROR_LINE_RE = re.compile(r"^Error:\s*.*$", re.MULTILINE)


@dataclass(frozen=True)
class SimulationResult:
    returncode: int
    waf: float | None
    host_write_blocks: int | None
    gc_write_blocks: int | None
    output: str = ""
    migration_write_blocks: int = 0
    timing: dict[str, Any] = field(default_factory=dict)
    mixed_features: dict[str, Any] = field(default_factory=dict)
    policy_diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def physical_write_blocks(self) -> int | None:
        if self.host_write_blocks is None or self.gc_write_blocks is None:
            return None
        return self.host_write_blocks + self.migration_write_blocks + self.gc_write_blocks

    @property
    def succeeded(self) -> bool:
        return (
            self.returncode == 0
            and self.waf is not None
            and math.isfinite(self.waf)
            and self.host_write_blocks is not None
            and self.gc_write_blocks is not None
        )

    def require_success(self) -> "SimulationResult":
        if not self.succeeded:
            errors = _ERROR_LINE_RE.findall(self.output)
            detail = errors[-1].strip() if errors else self.output[-2400:].replace(
                "\n", " | "
            )
            raise RuntimeError(
                f"SSD simulation failed (returncode={self.returncode}): "
                f"{detail or 'no parseable output'}"
            )
        return self


def _json_match(pattern: re.Pattern[str], output: str) -> dict[str, Any]:
    match = pattern.search(output)
    if match is None:
        return {}
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def parse_simulator_output(returncode: int, output: str) -> SimulationResult:
    waf_match = _WAF_RE.search(output)
    host_match = _HOST_WRITES_RE.search(output)
    gc_match = _GC_WRITES_RE.search(output)
    migration_match = _MIGRATION_WRITES_RE.search(output)
    policy_diagnostics: dict[str, Any] = {}
    minos_state = _MINOS_STATE_RE.search(output)
    if minos_state is not None:
        source = _MINOS_SOURCE_RE.search(output)
        frontiers = _MINOS_FRONTIERS_RE.search(output)
        policy_diagnostics = {
            "name": "minos",
            "state": minos_state.group(1),
        }
        if source is not None:
            policy_diagnostics["source_sha256"] = source.group(1)
        if frontiers is not None:
            policy_diagnostics["active_frontiers"] = int(
                frontiers.group(1)
            )
    return SimulationResult(
        returncode=returncode,
        waf=float(waf_match.group(1)) if waf_match else None,
        host_write_blocks=int(host_match.group(1)) if host_match else None,
        gc_write_blocks=int(gc_match.group(1)) if gc_match else None,
        migration_write_blocks=int(migration_match.group(1)) if migration_match else 0,
        output=output,
        timing=_json_match(_TIMING_RE, output),
        mixed_features=_json_match(_FEATURE_RE, output),
        policy_diagnostics=policy_diagnostics,
    )
