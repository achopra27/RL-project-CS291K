import sys
from pathlib import Path

BENDERS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENDERS))              # sim, autopilot
sys.path.insert(0, str(BENDERS / "phase0"))   # common helpers (trim)
