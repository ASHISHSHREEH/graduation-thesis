"""pytest configuration: make the Hearing/python modules importable by bare name.

The DSP modules import each other with bare names (e.g. `from baseline_crosstalk
import ...`), so Hearing/python must be on sys.path regardless of the cwd pytest is
launched from.
"""

import sys
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parent.parent / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))
