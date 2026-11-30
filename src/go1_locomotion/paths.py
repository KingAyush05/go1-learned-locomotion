"""Local artifact locations."""
import os
from pathlib import Path

CHECKPOINTS = Path(os.environ.get("GO1_CHECKPOINTS", "checkpoints")).resolve()
