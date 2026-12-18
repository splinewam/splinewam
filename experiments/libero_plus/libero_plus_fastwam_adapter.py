"""LIBERO-plus uses the same model-facing interface as LIBERO."""

from __future__ import annotations

from pathlib import Path
import sys

_LIBERO_ADAPTER_DIR = Path(__file__).resolve().parents[1] / "libero"
if str(_LIBERO_ADAPTER_DIR) not in sys.path:
    sys.path.insert(0, str(_LIBERO_ADAPTER_DIR))

from libero_fastwam_adapter import (  # noqa: E402,F401
    DEFAULT_CAMERA_ORDER,
    DEFAULT_EXEC_STEPS,
    DEFAULT_MAX_DELAY,
    DEFAULT_MIN_DELAY,
    DEFAULT_SIM_CONFIG,
    model_action_to_env,
    obs_to_model_input,
)

