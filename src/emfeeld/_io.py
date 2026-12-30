"""Shared canonical hashing, JSON writing, and sealed-directory inventory helpers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def windows_long_path(path: str | Path, *, threshold: int = 120) -> Path:
    """Return a Win32 extended-length Path on Windows when the absolute path is long.

    Uses ``os.path.abspath`` rather than ``Path.resolve`` so leaf symlinks retain
    their symlink identity for downstream preflight checks (such as
    ``protect_saved_evidence``). On non-Windows platforms returns ``Path(path)``.
    """
    p = Path(path)
    if os.name != "nt":
        return p
    raw = str(p)
    if raw.startswith("\\\\?\\"):
        return p
    abs_str = os.path.abspath(raw)
    if abs_str.startswith("\\\\?\\"):
        return Path(abs_str)
    if len(abs_str) < threshold:
        return p
    if abs_str.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + abs_str[2:])
    return Path("\\\\?\\" + abs_str)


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
