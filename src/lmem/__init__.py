"""Public Python adapters for the shared memory kernel."""
from __future__ import annotations
from typing import TYPE_CHECKING

__version__ = "0.2.3"
__all__ = ["MemoryHarness", "HarnessAnswer", "load_config"]

if TYPE_CHECKING:
    from .config import load_config
    from .pipeline.harness import HarnessAnswer, MemoryHarness


def __getattr__(name: str):
    # Configuration/schema imports stay independent of the kernel facade.
    if name in {"MemoryHarness", "HarnessAnswer"}:
        from .pipeline import harness
        return getattr(harness, name)
    if name == "load_config":
        from .config import load_config
        return load_config
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
