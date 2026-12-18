"""Observation and action adapter between LIBERO and the FastWAM model client."""

from __future__ import annotations

import math

import numpy as np


# Native LIBERO camera names corresponding to shape_meta.images [primary, wrist].
DEFAULT_CAMERA_ORDER = ("agentview", "robot0_eye_in_hand")
DEFAULT_SIM_CONFIG = "configs/sim_libero.yaml"
DEFAULT_EXEC_STEPS = 10
DEFAULT_MIN_DELAY = 0
DEFAULT_MAX_DELAY = 0


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion (x, y, z, w) to axis-angle rotation vector."""
    quat = np.asarray(quat, dtype=np.float32).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] * 2.0 * math.acos(quat[3]) / den).astype(np.float32)


def obs_to_model_input(
    obs: dict,
    *,
    camera_order: tuple[str, ...] = DEFAULT_CAMERA_ORDER,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert standard LIBERO observation dict to image list and 8-D proprio."""
    images = []
    for cam in camera_order:
        if cam not in obs["images"]:
            raise KeyError(f"Camera {cam!r} missing from obs.images; available: {list(obs['images'].keys())}")
        images.append(obs["images"][cam])

    state = obs["state"]
    for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"):
        if key not in state:
            raise KeyError(f"Key {key!r} missing from obs.state; available: {list(state.keys())}")

    proprio = np.concatenate(
        [
            np.asarray(state["robot0_eef_pos"], dtype=np.float32),
            quat2axisangle(state["robot0_eef_quat"]),
            np.asarray(state["robot0_gripper_qpos"], dtype=np.float32),
        ]
    ).astype(np.float32)
    return images, proprio


def model_action_to_env(
    action: np.ndarray,
    *,
    binarize_gripper: bool = True,
) -> np.ndarray:
    """Convert model action chunk to 7-D LIBERO execution actions."""
    action = np.asarray(action, dtype=np.float32).copy()
    action[..., -1] = -(action[..., -1] * 2.0 - 1.0)
    if binarize_gripper:
        action[..., -1] = np.sign(action[..., -1])
    return action
