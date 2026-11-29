"""Shared memory runtime and historical evaluation implementations."""

from importlib.util import find_spec
from pathlib import Path
import sys

# Preserve `python -m systems.<module>` from a checkout without installation.
_SOURCE = Path(__file__).resolve().parents[1] / "src"
if (_SOURCE / "lmem" / "__init__.py").is_file() and "lmem" not in sys.modules:
    if find_spec("lmem") is None:
        sys.path.insert(0, str(_SOURCE))
