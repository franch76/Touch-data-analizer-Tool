from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
SOURCE_CORE_PATH = ROOT_DIR / "source" / "excel_dataVisualizer.py"

TIME_COL = "Time"
Y_COL = "Deviation_Button0"


def load_core_module():
    if not SOURCE_CORE_PATH.exists():
        raise FileNotFoundError(f"Core script not found: {SOURCE_CORE_PATH}")
    spec = importlib.util.spec_from_file_location("excel_dataVisualizer", SOURCE_CORE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("Failed to load core module spec.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CORE = load_core_module()

IDLE_Q = CORE.IDLE_Q
K_SIGMA = CORE.K_SIGMA
ABS_MIN = CORE.ABS_MIN
MIN_RUN = CORE.MIN_RUN
PLATEAU_Q = CORE.PLATEAU_Q

