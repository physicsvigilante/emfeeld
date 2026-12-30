"""Shared canonical hashing, JSON writing, and sealed-directory inventory helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def file_inventory(folder: Path) -> dict[str, str]:
    """Return relative-POSIX-path -> SHA-256 map for all files except integrity.json."""
    root = Path(folder)
    return {
        p.relative_to(root).as_posix(): sha256_bytes(p.read_bytes())
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "integrity.json"
    }


def write_json(
    path: str | Path,
    data,
    *,
    sort_keys: bool = True,
    ensure_ascii: bool = True,
) -> None:
    """Write deterministic formatted JSON with strict allow_nan=False."""
    Path(path).write_text(
        json.dumps(data, indent=2, sort_keys=sort_keys, ensure_ascii=ensure_ascii, allow_nan=False) + "\n",
        encoding="utf-8",
    )
