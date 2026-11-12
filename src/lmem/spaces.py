"""Portable memory-space identities and deterministic, separate storage paths.

A space is a local data boundary, not authentication. Instances never change
their space in response to retrieved text or individual tool/API arguments.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

DEFAULT_SPACE = "default"
SPACE_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_RESERVED = {"con", "prn", "aux", "nul", "clock$", "conin$", "conout$"} | {
    f"{prefix}{number}" for prefix in ("com", "lpt") for number in range(1, 10)
}


def validate_space(value: str) -> str:
    """Reject aliases, path syntax and Windows device names on every platform."""
    if (not isinstance(value, str) or re.fullmatch(SPACE_PATTERN, value) is None
            or value in _RESERVED):
        raise ValueError("Memory space must be 1–64 lowercase letters, digits, '_' or '-', "
                         "start with a letter or digit, and not be a reserved device name")
    return value


def resolve_space_store(base_path: str | os.PathLike, space: str = DEFAULT_SPACE) -> str:
    """Default keeps the existing database. Named spaces never reuse that file."""
    space = validate_space(space)
    if str(base_path) == ":memory:":
        return ":memory:"
    base = Path(base_path).expanduser().resolve()
    if space == DEFAULT_SPACE:
        return str(base)
    target = base.parent / (base.name + ".spaces") / space / "memory.sqlite3"
    # Reject aliases via symlinks/junctions within managed space directories.
    # Resolving the base itself remains supported for ordinary installation paths.
    if os.path.normcase(str(target.resolve())) != os.path.normcase(str(target)):
        raise ValueError("Memory space storage must not redirect through a symbolic link or junction")
    if target.is_file() and target.stat().st_nlink > 1:
        raise ValueError("Memory space database must not be a hard link")
    return str(target)


def list_spaces(base_path: str | os.PathLike) -> list[str]:
    """List local created spaces without creating files or opening databases."""
    spaces = {DEFAULT_SPACE}
    if str(base_path) == ":memory:":
        return sorted(spaces)
    base = Path(base_path).expanduser().resolve()
    root = base.parent / (base.name + ".spaces")
    if not root.is_dir():
        return sorted(spaces)
    for child in root.iterdir():
        try:
            name = validate_space(child.name)
            if name != DEFAULT_SPACE and Path(resolve_space_store(base, name)).is_file():
                spaces.add(name)
        except (ValueError, OSError):
            continue
    return sorted(spaces, key=lambda value: (value != DEFAULT_SPACE, value))
