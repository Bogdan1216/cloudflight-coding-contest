"""Locate the supplied environment for root-level command-line entry points."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENVIRONMENT_DIRECTORY = ROOT / "level-3"


def configure_imports():
    """Use the bundled engine without depending on the caller's working directory."""
    directory = str(ENVIRONMENT_DIRECTORY)
    if directory not in sys.path:
        sys.path.insert(0, directory)
