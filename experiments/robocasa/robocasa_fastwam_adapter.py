"""Observation and action adapter between RoboCasa and the FastWAM model client."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


# Native RoboCasa camera names corresponding to shape_meta.images [base1, base2, wrist].
DEFAULT_CAMERA_ORDER = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)
DEFAULT_SIM_CONFIG = "configs/sim_robocasa.yaml"
DEFAULT_EXEC_STEPS = 16
DEFAULT_MIN_DELAY = 2
DEFAULT_MAX_DELAY = 4


def quat_wxyz_to_axisangle(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to axis-angle rotation vector."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    if q.shape[0] != 4:
        raise ValueError(f"quat_wxyz must be 4-D, got {q.shape}")
    qw, qx, qy, qz = q
    return Rotation.from_quat([qx, qy, qz, qw]).as_rotvec().astype(np.float32)


def obs_to_model_input(
    obs: dict,
    *,
    camera_order: tuple[str, ...] = DEFAULT_CAMERA_ORDER,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert standard RoboCasa observation dict to image list and 7-D proprio."""
    images = []
    for cam in camera_order:
        if cam not in obs["images"]:
            raise KeyError(f"Camera {cam!r} missing from obs.images; available: {list(obs['images'].keys())}")
        images.append(obs["images"][cam])

    state = obs["state"]
    if "eef_states" not in state:
        raise KeyError(f"'eef_states' missing from obs.state; available: {list(state.keys())}")
    eef = np.asarray(state["eef_states"], dtype=np.float32).reshape(-1)
    if eef.shape[0] != 8:
        raise ValueError(f"eef_states must be 8-D [pos3, quat_wxyz4, gripper1], got {eef.shape}")

    proprio = np.concatenate(
        [eef[0:3], quat_wxyz_to_axisangle(eef[3:7]), eef[7:8]]
    ).astype(np.float32)
    return images, proprio


def model_action_to_env(
    action: np.ndarray,
    *,
    binarize_gripper: bool = True,
) -> np.ndarray:
    """Convert model action chunk to 7-D RoboCasa execution actions."""
    action = np.asarray(action, dtype=np.float32).copy()
    if binarize_gripper:
        action[..., -1] = np.sign(action[..., -1])
    return action
