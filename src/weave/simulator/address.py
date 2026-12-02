"""Stable address encoding shared by Python control-plane code and C++ replay."""
from __future__ import annotations

import hashlib
from typing import Mapping


DISK_ID_BITS = 24
LBA_BITS = 40
MAX_NUMERIC_DISK_ID = (1 << DISK_ID_BITS) - 2


class StableDiskIdMap:
    """Map disk strings to deterministic IDs in the simulator's 24-bit field."""

    def __init__(self, initial: Mapping[str, int] | None = None):
        self._ids: dict[str, int] = {}
        self._disk_by_id: dict[int, str] = {}
        for disk_id, numeric_id in (initial or {}).items():
            self._register(str(disk_id), numeric_id)

    def _register(self, disk_id: str, numeric_id: int) -> None:
        if not isinstance(numeric_id, int) or isinstance(numeric_id, bool):
            raise ValueError(f"numeric disk id must be int: {numeric_id!r}")
        if not 0 <= numeric_id <= MAX_NUMERIC_DISK_ID:
            raise ValueError(
                f"numeric disk id exceeds the {DISK_ID_BITS}-bit range: "
                f"{numeric_id}"
            )
        owner = self._disk_by_id.get(numeric_id)
        if owner is not None and owner != disk_id:
            raise ValueError(
                f"numeric disk id {numeric_id} is shared by {owner!r} "
                f"and {disk_id!r}"
            )
        self._ids[disk_id] = numeric_id
        self._disk_by_id[numeric_id] = disk_id

    @staticmethod
    def _stable_numeric_id(disk_id: str) -> int:
        digest = hashlib.sha256(disk_id.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % (
            MAX_NUMERIC_DISK_ID + 1
        )

    def get_or_assign(self, disk_id: str) -> int:
        key = str(disk_id)
        existing = self._ids.get(key)
        if existing is not None:
            return existing
        numeric_id = self._stable_numeric_id(key)
        owner = self._disk_by_id.get(numeric_id)
        if owner is not None and owner != key:
            raise ValueError(
                "disk-id hash collision; provide a frozen disk_id_map: "
                f"{owner!r} and {key!r} -> {numeric_id}"
            )
        self._register(key, numeric_id)
        return numeric_id

    def snapshot(self) -> dict[str, int]:
        return dict(self._ids)
