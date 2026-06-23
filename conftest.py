"""Pytest configuration for SignalScout.

Adds the project root to sys.path so tests can import the package as
`src.pipeline.*` regardless of the directory pytest is invoked from. Placing
this at the project root means pytest auto-loads it before collecting tests.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Prepend (not append) so the project's own modules win over any same-named
# packages that might already be on sys.path.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
