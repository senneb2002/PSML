from __future__ import annotations

from pathlib import Path

_src_package = Path(__file__).resolve().parent.parent / "src" / "plastic_lab"
__path__ = [str(_src_package)]

__version__ = "0.1.0"
