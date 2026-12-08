"""Entry point for Hugging Face Spaces and `python app.py`.

The real code lives in src/stemsep. Installed users should run `stemsep serve` instead.
"""

import contextlib
import logging
import os
import sys
from pathlib import Path

if os.environ.get("SPACE_ID"):
    with contextlib.suppress(ImportError):
        import spaces  # noqa: F401  (ZeroGPU needs this imported before torch)

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from stemsep.ui import launch  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    launch()
