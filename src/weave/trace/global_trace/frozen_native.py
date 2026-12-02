"""Content-verified build cache for the standalone frozen-trace filter."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from weave.trace.global_trace.format import GlobalTraceBuildError

NATIVE_ROOT = Path(__file__).resolve().parents[1] / "cpp"
DEFAULT_NATIVE_SOURCE = NATIVE_ROOT / "FrozenWssTrace.cpp"
DEFAULT_NATIVE_BINARY = NATIVE_ROOT / "build/frozen_wss_trace"
DEFAULT_STATS_SOURCE = DEFAULT_NATIVE_SOURCE.with_name("FrozenSegmentStats.cpp")
DEFAULT_STATS_BINARY = DEFAULT_NATIVE_BINARY.with_name("frozen_segment_stats")
BUILD_FLAGS = ("-O3", "-std=c++11", "-Wall", "-Wextra")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs(source: Path) -> dict:
    paths = (source, *(source.with_name(name) for name in (
        "GlobalTrace.hpp", "SegmentSelection.hpp", "PageBitmap.hpp")))
    return {"sources": {path.name: _digest(path) for path in paths}, "flags": list(BUILD_FLAGS)}


def _compiler() -> str:
    for candidate in (os.environ.get("CXX"), "g++", "clang++", "c++"):
        if candidate and (resolved := shutil.which(candidate)) is not None:
            return resolved
    raise GlobalTraceBuildError("no C++ compiler found; install g++/clang++ or set CXX")


def resolve_frozen_wss_binary(
    path: Path | str = DEFAULT_NATIVE_BINARY, *, build_native: bool = True,
) -> Path:
    """Reuse the default binary only when its input and output digests match."""
    return _resolve_binary(path, DEFAULT_NATIVE_BINARY, DEFAULT_NATIVE_SOURCE, build_native)


def resolve_frozen_segment_stats_binary(
    path: Path | str = DEFAULT_STATS_BINARY, *, build_native: bool = True,
) -> Path:
    """Build the exact per-Segment frozen-page summarizer with the same cache contract."""
    return _resolve_binary(path, DEFAULT_STATS_BINARY, DEFAULT_STATS_SOURCE, build_native)


def _resolve_binary(path: Path | str, default: Path, source: Path, build_native: bool) -> Path:
    binary = Path(path).expanduser().resolve()
    if binary != default.resolve():
        if not binary.is_file():
            raise GlobalTraceBuildError(f"frozen-WSS native binary does not exist: {binary}")
        return binary
    source = source.resolve()
    expected = _inputs(source)
    receipt = binary.with_name(binary.name + ".build.json")
    try:
        cached = json.loads(receipt.read_text(encoding="utf-8"))
        valid = (cached.get("schema") == "wasp-frozen-filter-build-v1" and cached.get("inputs") == expected
                 and binary.is_file() and os.access(binary, os.X_OK) and cached.get("binary_sha256") == _digest(binary))
    except (OSError, ValueError, AttributeError):
        valid = False
    if valid:
        return binary
    if not build_native:
        raise GlobalTraceBuildError(f"frozen-WSS native build identity is missing or stale; enable rebuilding: {binary}")
    binary.parent.mkdir(parents=True, exist_ok=True)
    print("[frozen-wss] Rebuilding native filter: source/binary content identity changed or missing", file=sys.stderr, flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix=".frozen-build-", dir=binary.parent) as temporary:
            staged = Path(temporary) / binary.name
            command = [_compiler(), *BUILD_FLAGS, str(source), "-o", str(staged)]
            subprocess.run(command, check=True)
            if _inputs(source) != expected:
                raise GlobalTraceBuildError("frozen-WSS source changed during compilation")
            staged_receipt = Path(temporary) / receipt.name
            staged_receipt.write_text(json.dumps({
                "schema": "wasp-frozen-filter-build-v1", "inputs": expected,
                "binary_sha256": _digest(staged), "compiler": command[0],
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            staged.replace(binary)
            staged_receipt.replace(receipt)
    except (OSError, subprocess.CalledProcessError) as error:
        raise GlobalTraceBuildError("failed to build frozen-WSS native filter") from error
    return binary


def require_segment_selection(binary: Path) -> None:
    """Reject an explicit old binary before scanning the source trace."""
    try:
        result = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise GlobalTraceBuildError(f"cannot inspect native filter capabilities: {binary}") from error
    if result.returncode or "--segment-selection" not in result.stdout:
        raise GlobalTraceBuildError(f"native filter lacks --segment-selection; rebuild it from the delivered source: {binary}")
