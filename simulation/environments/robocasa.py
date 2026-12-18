"""Model-agnostic single-episode evaluation wrapper for RoboCasa.

This module depends only on ``robocasa`` / ``robosuite`` and ``numpy`` (no
FastWAM code), decoupling the RoboCasa simulation environment from any specific
policy so that any model can be evaluated at atomic episode granularity and
plugged into the shared runtime via the backend at the bottom of this file.

Design boundaries (decoupling from specific models):
- Logic belonging to the RoboCasa evaluation protocol that is identical across
  all models (env enumeration, seed-determined initial layouts, max steps,
  image orientation correction, EEF frame transform, 7->12 action padding) lives
  on the environment side.
- Logic specific to a checkpoint, training statistics, or model conventions
  (image crop/resize, normalization, further proprio encoding, action
  ensembling) stays on the model side.

Runtime dependencies: instantiation launches MuJoCo simulation, so this must
run in the ``robocasa`` conda environment with ``NUMBA_DISABLE_JIT=1``
(otherwise ``robosuite.make`` fails with numba "can't unbox array"). The
offscreen rendering backend ``MUJOCO_GL`` depends on the node: GPU nodes
typically auto-detect ``egl`` when unset, while CPU-only nodes generally need
``MUJOCO_GL=osmesa`` (software rendering).

See :meth:`RobocasaEpisodeEnv._standardize_obs` for the standardized observation format.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from simulation.common.master import BinarySuccessReporter

logger = logging.getLogger(__name__)

# Rendering resolution used for training data, kept as the default.
ROBOCASA_ENV_RESOLUTION = 256

# Per-task (env_name) max evaluation steps (mirrors casatwin_evaluation reference, model-agnostic).
TASK_MAX_STEPS = {
    # Pick and place tasks
    "PnPCounterToCab": 500,
    "PnPCabToCounter": 500,
    "PnPCounterToSink": 700,
    "PnPSinkToCounter": 500,
    "PnPCounterToMicrowave": 600,
    "PnPMicrowaveToCounter": 500,
    "PnPCounterToStove": 500,
    "PnPStoveToCounter": 500,
    # Door tasks
    "OpenSingleDoor": 500,
    "CloseSingleDoor": 500,
    "OpenDoubleDoor": 1000,
    "CloseDoubleDoor": 700,
    # Drawer tasks
    "OpenDrawer": 500,
    "CloseDrawer": 500,
    # Stove tasks
    "TurnOnStove": 500,
    "TurnOffStove": 500,
    # Sink tasks
    "TurnOnSinkFaucet": 500,
    "TurnOffSinkFaucet": 500,
    "TurnSinkSpout": 500,
    # Coffee tasks
    "CoffeeSetupMug": 600,
    "CoffeeServeMug": 600,
    "CoffeePressButton": 300,
    # Microwave tasks
    "TurnOnMicrowave": 500,
    "TurnOffMicrowave": 500,
}

# Three RoboCasa cameras (matching reference camera order: [base1, base2, wrist]).
_DEFAULT_CAMERA_NAMES = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)

# Default robot and RoboCasa layout/style candidates (matching reference implementation).
_DEFAULT_ROBOT = "PandaOmron"
_DEFAULT_LAYOUT_STYLE_IDS = ((1, 1), (2, 2), (4, 4), (6, 9), (7, 10))
_DEFAULT_OBJ_INSTANCE_SPLIT = "B"

# RoboCasa -> canonical EEF frame: rotate EEF axes by +90 deg about z.
# R_canonical = R_robocasa @ _EEF_AXES_XFORM
_EEF_AXES_XFORM = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class RobocasaEpisodeSpec:
    """Lightweight description of an episode to evaluate.

    Unlike LIBERO, RoboCasa has no pre-saved init_states; the initial layout is
    fully determined by ``seed``, so ``(env_name, seed)`` uniquely reproduces a
    rollout. ``task_description`` (language instruction) is only available via
    ``env.get_ep_meta()['lang']`` after reset, so it is left blank during
    enumeration and backfilled by the env worker upon reset.
    """

    env_name: str
    rollout_idx: int
    seed: int
    task_description: str = ""

    def __str__(self) -> str:  # for logging and filenames
        return f"{self.env_name}/rollout{self.rollout_idx}/seed{self.seed}"


class RobocasaEpisodeEnv:
    """Atomic evaluation wrapper for a single RoboCasa episode.

    Each instance corresponds to one rollout identified by ``(env_name, seed)``.
    Typical usage::

        specs = RobocasaEpisodeEnv.list_episodes(["OpenDrawer"], num_rollouts_per_task=5)
        env = RobocasaEpisodeEnv(specs[0])
        obs = env.reset()
        for _ in range(env.max_steps):
            action = policy(obs)        # model side handles pre-/post-processing and outputs 7-D action
            obs, reward, done, info = env.step(action)
            if done:
                break
        success = env.check_success()
        env.close()
    """

    def __init__(
        self,
        spec: RobocasaEpisodeSpec,
        *,
        resolution: int = ROBOCASA_ENV_RESOLUTION,
        camera_names: tuple[str, ...] = _DEFAULT_CAMERA_NAMES,
        robots: str = _DEFAULT_ROBOT,
        seed: Optional[int] = None,
        save_video_dir: Optional[str] = None,
        save_chunk_dir: Optional[str] = None,
    ) -> None:
        # Defer importing robocasa until instantiation to avoid simulator side effects when only enumerating.
        import pathlib

        import robocasa  # noqa: F401 -- register robocasa environments
        import robosuite
        from robosuite.controllers import load_composite_controller_config

        self.spec = spec
        self.resolution = int(resolution)
        self.camera_names = tuple(camera_names)
        self.robots = robots
        # Seed priority: explicit argument > spec.seed (ensures reproducible rollouts).
        self.seed = int(seed) if seed is not None else int(spec.seed)
        self.save_video_dir = (
            pathlib.Path(save_video_dir) if save_video_dir is not None else None
        )
        self.save_chunk_dir = (
            pathlib.Path(save_chunk_dir) if save_chunk_dir is not None else None
        )

        if spec.env_name not in TASK_MAX_STEPS:
            raise ValueError(f"Unknown RoboCasa env: {spec.env_name}")

        controller_config = load_composite_controller_config(
            controller=None,
            robot=robots if isinstance(robots, str) else robots[0],
        )
        env_kwargs = dict(
            env_name=spec.env_name,
            robots=robots,
            controller_configs=controller_config,
            camera_names=list(self.camera_names),
            camera_widths=self.resolution,
            camera_heights=self.resolution,
            has_renderer=False,
            has_offscreen_renderer=True,
            ignore_done=True,
            use_object_obs=True,
            use_camera_obs=False,  # render images via env.sim.render, matching reference implementation
            camera_depths=False,
            seed=self.seed,
            obj_instance_split=_DEFAULT_OBJ_INSTANCE_SPLIT,
            generative_textures=None,
            randomize_cameras=False,
            layout_and_style_ids=_DEFAULT_LAYOUT_STYLE_IDS,
            translucent_robot=False,
        )
        self._env = robosuite.make(**env_kwargs)

        self.task_description = spec.task_description
        self._base2world: Optional[np.ndarray] = None
        self._last_obs: Optional[dict] = None
        self._closed = False
        # Video frame buffer (only populated when save_video_dir is not None).
        self._frame_buffer: list[np.ndarray] = []
        self._video_saved = False
        self._action_chunk_lengths: list[int] = []
        self._action_chunk_delays: list[int] = []
        self._raw_action_lengths: list[int] = []
        self._chunks_saved = False
        self._step_count = 0
        logger.info("Created RoboCasa episode env: %s", spec)

    # ------------------------------------------------------------------
    # Episode enumeration
    # ------------------------------------------------------------------
    @classmethod
    def list_episodes(
        cls,
        env_names: list[str],
        num_rollouts_per_task: int = 5,
        base_seed: int = 0,
    ) -> list[RobocasaEpisodeSpec]:
        """Enumerate all evaluation episodes for the given envs.

        Args:
            env_names: List of RoboCasa env names to evaluate, e.g. ``["OpenDrawer"]``.
            num_rollouts_per_task: Number of rollouts per env.
            base_seed: Base rollout seed; rollout ``i`` uses ``seed = base_seed + i``
                (mirrors the reproducible ``global_rank * num_evals + rollout_i``
                semantics of the reference implementation using the global rollout index).

        Returns:
            List of ``RobocasaEpisodeSpec`` items (``task_description`` left empty and filled after reset).
        """
        specs: list[RobocasaEpisodeSpec] = []
        for env_name in env_names:
            if env_name not in TASK_MAX_STEPS:
                raise ValueError(f"Unknown RoboCasa env: {env_name}")
            for rollout_idx in range(int(num_rollouts_per_task)):
                specs.append(
                    RobocasaEpisodeSpec(
                        env_name=env_name,
                        rollout_idx=rollout_idx,
                        seed=int(base_seed) + rollout_idx,
                        task_description="",
                    )
                )
        return specs

    @staticmethod
    def get_max_steps(env_name: str) -> int:
        """Return max evaluation steps for an env (RoboCasa evaluation protocol)."""
        if env_name not in TASK_MAX_STEPS:
            raise ValueError(f"Unknown RoboCasa env: {env_name}")
        return TASK_MAX_STEPS[env_name]

    @staticmethod
    def env_names() -> list[str]:
        """Return all known RoboCasa env names."""
        return list(TASK_MAX_STEPS.keys())

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def max_steps(self) -> int:
        return self.get_max_steps(self.spec.env_name)

    @property
    def num_cameras(self) -> int:
        return len(self.camera_names)

    @property
    def action_dim(self) -> int:
        """Full action dimensionality of the underlying simulator (robosuite convention, usually 12)."""
        return int(self._env.action_spec[0].shape[0])

    # ------------------------------------------------------------------
    # Observation standardization (mirrors casatwin_evaluation render_obs)
    # ------------------------------------------------------------------
    def _compute_base2world(self) -> np.ndarray:
        """Read the robot base pose in the world frame (4x4) from the current controller."""
        controller = self._env.robots[0].composite_controller
        arm = controller.arms[0]
        base_pos = controller.part_controllers[arm].origin_pos
        base_mat = controller.part_controllers[arm].origin_ori
        base2world = np.eye(4)
        base2world[:3, :3] = base_mat
        base2world[:3, 3] = base_pos
        return base2world

    def _render_images(self) -> dict[str, np.ndarray]:
        """Offscreen-render each camera image and flip vertically (mirrors reference ``rgb[::-1]``)."""
        images: dict[str, np.ndarray] = {}
        for cam in self.camera_names:
            rgb = self._env.sim.render(
                height=self.resolution,
                width=self.resolution,
                camera_name=cam,
                depth=False,
                segmentation=False,
            )
            # IMPORTANT: flip vertically to match dataset/training orientation (offscreen renders are upside down).
            images[cam] = np.ascontiguousarray(rgb[::-1])
        return images

    def _compute_proprio(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute both proprioception representations (mirrors reference render_obs).

        Returns:
            - proprios: 8-D ``[7 joint positions, 1 gripper position]``.
            - eef_states: 8-D ``[eef position (3, base frame), eef quaternion wxyz (4,
              with +90 deg z-axis EEF transform applied), gripper openness (1)]``.
        """
        from scipy.spatial.transform import Rotation as R

        robot = self._env.robots[0]
        proprios_direct = np.asarray(robot.get_robot_joint_positions())  # [7]
        proprios_gripper = np.asarray(robot.get_gripper_joint_positions("right"))[0:1]  # [1]
        proprios = np.concatenate([proprios_direct, proprios_gripper], axis=0).astype(np.float32)

        controller = robot.composite_controller
        arm = controller.arms[0]
        eef_pos = controller.part_controllers[arm].ref_pos
        eef_mat = controller.part_controllers[arm].ref_ori_mat
        eef2world = np.eye(4)
        eef2world[:3, :3] = eef_mat
        eef2world[:3, 3] = eef_pos

        base2world = self._base2world if self._base2world is not None else self._compute_base2world()
        eef2base = np.linalg.inv(base2world) @ eef2world
        eef2base_pos = eef2base[:3, 3]
        rot_mat = eef2base[:3, :3] @ _EEF_AXES_XFORM  # robocasa -> canonical EEF frame
        rot_quat = R.from_matrix(rot_mat).as_quat(canonical=True)[..., [3, 0, 1, 2]]  # xyzw -> wxyz

        gripper_key = list(controller.grippers.keys())[0]
        gripper_openness = (
            controller.part_controllers[gripper_key].joint_pos[0:1]
            / controller.part_controllers[gripper_key].actuator_max[0]
        )
        eef_states = np.concatenate([eef2base_pos, rot_quat, gripper_openness]).astype(np.float32)
        return proprios, eef_states

    def _standardize_obs(self) -> dict:
        """Convert current RoboCasa state into a model-agnostic standard dictionary.

        Exposes only camera images and robot proprioception (no object state):
        - images: vertically flipped uint8 HWC arrays keyed by native camera name.
        - state: two proprioception representations:
          - ``proprios``: 8-D ``[7 joint positions, 1 gripper position]``.
          - ``eef_states``: 8-D ``[eef position (3), quaternion wxyz (4), gripper openness (1)]``,
            expressed in the robot base frame with the +90 deg z-axis EEF transform applied.
          The model side selects one (or both) per its own convention without further
          normalization or concatenation here.
        """
        images = self._render_images()
        proprios, eef_states = self._compute_proprio()
        return {
            "images": images,
            "state": {"proprios": proprios, "eef_states": eef_states},
        }

    # ------------------------------------------------------------------
    # Video recording
    # ------------------------------------------------------------------
    def _obs_to_frame(self, obs: dict) -> np.ndarray:
        """Stitch standardized obs camera images horizontally into a single frame."""
        images = list(obs["images"].values())
        if len(images) == 1:
            return np.ascontiguousarray(images[0])
        return np.ascontiguousarray(np.concatenate(images, axis=1))

    def _record_frame(self, obs: dict) -> None:
        if self.save_video_dir is None:
            return
        self._frame_buffer.append(self._obs_to_frame(obs))

    def _episode_filename_stem(self, success: bool) -> str:
        """Return the shared filename stem for episode video and action chunk files."""
        description = self.task_description.replace(" ", "_") if self.task_description else "na"
        return (
            f"rollout{self.spec.rollout_idx:03d}_seed{self.spec.seed}_{success}_{description}"
        )

    def _save_video(self, success: bool) -> None:
        """Write frame buffer to mp4 (idempotent: writes at most once per episode)."""
        if self.save_video_dir is None or self._video_saved:
            return
        if len(self._frame_buffer) == 0:
            logger.warning("Video buffer is empty; skipping write: %s", self.spec)
            self._video_saved = True
            return

        import imageio

        filename = f"{self._episode_filename_stem(success)}.mp4"
        out_dir = self.save_video_dir / self.spec.env_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename

        # Resuming re-runs episodes that were interrupted when previously killed.
        # Since filenames include the success flag, a different outcome for the
        # same (rollout_idx, seed) would leave two files and cause double-counting
        # in filename-based stats. Remove older videos (including partial ones)
        # for the same (rollout_idx, seed) so only the current file remains.
        stem = f"rollout{self.spec.rollout_idx:03d}_seed{self.spec.seed}_"
        for old in out_dir.glob(f"{stem}*.mp4"):
            if old == out_path:
                continue
            try:
                old.unlink()
                logger.info("Removed stale video for same seed (rerun overwrite): %s", old.name)
            except OSError:
                logger.warning("Failed to remove stale video %s; deduplicate by seed in post-processing", old.name)

        writer = imageio.get_writer(str(out_path), fps=24)
        try:
            for frame in self._frame_buffer:
                writer.append_data(frame)
        finally:
            writer.close()
        self._video_saved = True
        logger.info("Saved episode video (%d frames): %s", len(self._frame_buffer), out_path)

    def record_action_chunk(self, num_steps: int, *, delay: int = 0,
                            raw_action_length: int | None = None) -> None:
        """Record an action chunk and its delay.

        The ``action_chunks`` entries store ``executed_steps + delay`` so that
        subtracting ``delays`` yields the number of new video frames.
        """
        num_steps = int(num_steps)
        delay = int(delay)
        if num_steps < 0 or delay < 0:
            raise ValueError(
                f"action chunk steps and delay must be non-negative: steps={num_steps}, delay={delay}")
        if raw_action_length is None:
            raw_action_length = num_steps
        raw_action_length = int(raw_action_length)
        if raw_action_length < 0:
            raise ValueError(f"raw action length must be non-negative: {raw_action_length}")
        self._action_chunk_lengths.append(num_steps + delay)
        self._action_chunk_delays.append(delay)
        self._raw_action_lengths.append(raw_action_length)

    def _save_chunks(self, success: bool) -> None:
        """Write action chunk length arrays to a JSON file sharing the video stem."""
        if self.save_chunk_dir is None or self._chunks_saved:
            return
        out_dir = self.save_chunk_dir / self.spec.env_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self._episode_filename_stem(success)}.json"
        stem = f"rollout{self.spec.rollout_idx:03d}_seed{self.spec.seed}_"
        for old in out_dir.glob(f"{stem}*.json"):
            if old == out_path:
                continue
            try:
                old.unlink()
                logger.info("Removed stale action chunks for same seed (rerun overwrite): %s", old.name)
            except OSError:
                logger.warning("Failed to remove stale action chunks %s; deduplicate by seed in post-processing", old.name)

        expected = int(self._step_count)
        delays = getattr(self, "_action_chunk_delays", [])
        raw_lengths = getattr(self, "_raw_action_lengths", [])
        actual = sum(self._action_chunk_lengths) - sum(delays)
        if (len(self._action_chunk_lengths) != len(delays)
                or len(self._action_chunk_lengths) != len(raw_lengths)):
            logger.warning(
                "Action chunk metadata length mismatch: %s chunks=%d delays=%d raw_lengths=%d",
                self.spec,
                len(self._action_chunk_lengths),
                len(delays),
                len(raw_lengths),
            )
        if actual != expected:
            logger.warning(
                "Total action chunk steps minus delay mismatches video frames: %s chunks-delay=%d video_frames=%d",
                self.spec,
                actual,
                expected + 1,
            )
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        try:
            tmp_path.write_text(
                json.dumps(
                    {
                        "action_chunks": self._action_chunk_lengths,
                        "delays": delays,
                        "raw_action_lengths": raw_lengths,
                    },
                    ensure_ascii=False,
                ) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_path, out_path)
        finally:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
        self._chunks_saved = True
        logger.info(
            "Saved episode action chunks (%d chunks, %d total steps after subtracting delay): %s",
            len(self._action_chunk_lengths), actual, out_path)

    # ------------------------------------------------------------------
    # Interaction interface
    # ------------------------------------------------------------------
    def _pad_action(self, action) -> np.ndarray:
        """Zero-pad a 7-D policy action on the right to the simulator's full action dimension.

        RoboCasa/robosuite ``action_spec`` is typically 12-D while the policy
        outputs only the first 7 dims ``[dx,dy,dz,drx,dry,drz,gripper]``; the
        remaining dims (base/torso, etc.) stay zero.
        """
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        full = np.zeros(self.action_dim, dtype=np.float32)
        n = min(action.shape[0], self.action_dim)
        full[:n] = action[:n]
        return full

    def reset(self, num_steps_wait: int = 0) -> dict:
        """Reset the environment (generating initial layout from seed) and return standardized obs.

        Args:
            num_steps_wait: Number of zero-action settling steps after reset.
                These dummy steps do not count toward max_steps; only the final
                settled frame is recorded as the start of the video.

        Reads the language instruction and base2world after reset, and clears the frame buffer.
        """
        self._ensure_open()
        self._frame_buffer = []
        self._video_saved = False
        self._action_chunk_lengths = []
        self._action_chunk_delays = []
        self._raw_action_lengths = []
        self._chunks_saved = False
        self._step_count = 0

        self._env.reset()
        # Language instruction and base pose must be read after reset.
        try:
            self.task_description = self._env.get_ep_meta()["lang"]
        except Exception:  # noqa: BLE001 -- tolerate envs without a lang field
            logger.warning("Failed to read ep_meta['lang']: %s", self.spec)
            self.task_description = self.spec.task_description
        self._base2world = self._compute_base2world()
        self._last_obs = self._standardize_obs()

        for _ in range(int(num_steps_wait)):
            self._env.step(self._pad_action(np.zeros(7, dtype=np.float32)))
            self._last_obs = self._standardize_obs()

        # Record only the final settled frame as the video start (initial frame when num_steps_wait=0).
        self._record_frame(self._last_obs)
        return self._last_obs

    def get_obs(self) -> dict:
        """Return the currently cached standardized obs (requires reset first)."""
        if self._last_obs is None:
            raise RuntimeError("Cannot get obs before reset.")
        return self._last_obs

    def step(self, action) -> tuple[dict, float, bool, dict]:
        """Execute a single action step.

        Args:
            action: 7-D action ``[dx,dy,dz,drx,dry,drz,gripper]`` in dataset
                space (padded internally to the full simulator action dim).
                Gripper sign is not flipped (matches training dataset convention).

        Returns:
            ``(obs, reward, done, info)``, where ``done`` is determined by
            ``_check_success`` (the underlying env is built with
            ``ignore_done=True`` and does not terminate naturally).
        """
        self._ensure_open()
        full_action = self._pad_action(action)
        _, reward, _, info = self._env.step(full_action)
        self._step_count += 1
        done = bool(self._env._check_success())
        self._last_obs = self._standardize_obs()
        self._record_frame(self._last_obs)

        if self.save_video_dir is not None and not self._video_saved:
            if done or self._step_count >= self.max_steps:
                self._save_video(success=done)

        return self._last_obs, float(reward), done, info

    def step_chunk(
        self, actions, *, record_chunk: bool = True
    ) -> tuple[dict, bool, dict]:
        """Execute an action chunk sequentially and return only the final outcome.

        Intermediate observations are consumed internally (including video
        recording) to minimize IPC overhead. Stops early if ``done`` (task
        success) is reached or step count hits ``max_steps``.

        Args:
            actions: Array of shape ``[T, 7]`` or length-T sequence of 7-D actions.

        Returns:
            ``(obs, done, info)``:
            - ``obs``: final standardized obs after the chunk.
            - ``done``: whether the task succeeded during the chunk.
            - ``info``: dict with ``num_executed``, ``last_reward``,
              ``reached_max_steps``, and ``raw_info`` (last frame's raw info).
        """
        self._ensure_open()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.ndim != 2:
            raise ValueError(f"actions must have shape [T, 7] or [7], got {actions.shape}")

        done = False
        last_reward = 0.0
        raw_info: dict = {}
        num_executed = 0
        for action in actions:
            obs, reward, done, raw_info = self.step(action)
            last_reward = reward
            num_executed += 1
            if done or self._step_count >= self.max_steps:
                break

        info = {
            "num_executed": num_executed,
            "last_reward": last_reward,
            "reached_max_steps": self._step_count >= self.max_steps,
            "raw_info": raw_info,
        }
        if record_chunk:
            self.record_action_chunk(num_executed)
        return self._last_obs, bool(done), info

    def check_success(self) -> bool:
        """Return whether the task has succeeded."""
        self._ensure_open()
        return bool(self._env._check_success())

    def close(self) -> None:
        """Release simulator resources (idempotent).

        If video recording is enabled but has not been flushed yet (caller
        exited before done / max_steps), flush once using the current success
        status before closing so no footage is lost.
        """
        if self._closed:
            return
        if self.save_video_dir is not None and not self._video_saved:
            try:
                self._save_video(success=self.check_success())
            except Exception:  # noqa: BLE001 -- fallback video write failure must not block cleanup
                logger.exception("Fallback video write failed before close: %s", self.spec)
        if self.save_chunk_dir is not None and not self._chunks_saved:
            try:
                self._save_chunks(success=self.check_success())
            except Exception:  # noqa: BLE001 -- fallback chunk write failure must not block cleanup
                logger.exception("Fallback action chunk write failed before close: %s", self.spec)
        try:
            self._env.close()
        except Exception:  # noqa: BLE001 -- avoid raising during resource release
            logger.exception("Error closing RoboCasa env: %s", self.spec)
        finally:
            self._closed = True
            self._last_obs = None
            logger.info("Closed RoboCasa episode env: %s", self.spec)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Environment is closed; cannot continue.")

    def __enter__(self) -> "RobocasaEpisodeEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class RobocasaBackend:
    name = "RoboCasa"
    default_num_steps_wait = 0

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--env-names",
            nargs="+",
            default=["OpenDrawer"],
            help="List of RoboCasa env names to evaluate; pass 'all' for all known envs",
        )
        parser.add_argument(
            "--num-rollouts",
            type=int,
            default=5,
            help="Number of rollouts per env",
        )
        parser.add_argument("--base-seed", type=int, default=0)

    @staticmethod
    def list_episodes(args: argparse.Namespace) -> list[RobocasaEpisodeSpec]:
        env_names = args.env_names
        if len(env_names) == 1 and env_names[0].lower() == "all":
            env_names = RobocasaEpisodeEnv.env_names()
        return RobocasaEpisodeEnv.list_episodes(
            env_names,
            num_rollouts_per_task=args.num_rollouts,
            base_seed=args.base_seed,
        )

    @staticmethod
    def spec_to_dict(spec: RobocasaEpisodeSpec) -> dict:
        return {
            "env_name": spec.env_name,
            "rollout_idx": int(spec.rollout_idx),
            "seed": int(spec.seed),
            "task_description": spec.task_description,
        }

    @staticmethod
    def spec_from_dict(data: dict) -> RobocasaEpisodeSpec:
        return RobocasaEpisodeSpec(
            env_name=data["env_name"],
            rollout_idx=int(data["rollout_idx"]),
            seed=int(data["seed"]),
            task_description=data.get("task_description", ""),
        )

    @staticmethod
    def episode_key(spec_dict: dict) -> str:
        return f"{spec_dict['env_name']}/{int(spec_dict['seed'])}"

    @staticmethod
    def episode_label(spec_dict: dict) -> str:
        return (
            f"{spec_dict['env_name']}/rollout{int(spec_dict['rollout_idx'])}/"
            f"seed{int(spec_dict['seed'])}"
        )

    @staticmethod
    def result_metadata(spec_dict: dict) -> dict:
        return {
            "env_name": spec_dict["env_name"],
            "rollout_idx": int(spec_dict["rollout_idx"]),
            "seed": int(spec_dict["seed"]),
        }

    @staticmethod
    def create_reporter() -> BinarySuccessReporter:
        return BinarySuccessReporter(
            "env", lambda record: str(record.get("env_name", "?")))

    @staticmethod
    def create_env(
        spec: RobocasaEpisodeSpec,
        *,
        seed: int | None,
        save_video_dir: str | None,
        save_chunk_dir: str | None = None,
    ) -> RobocasaEpisodeEnv:
        del seed
        return RobocasaEpisodeEnv(
            spec,
            save_video_dir=save_video_dir,
            save_chunk_dir=save_chunk_dir,
        )

    @staticmethod
    def worker_env(_args: argparse.Namespace, _ctx: object) -> dict[str, str]:
        return {"NUMBA_DISABLE_JIT": "1"}

    @staticmethod
    def worker_description(
        _args: argparse.Namespace,
        _ctx: object,
        env: dict[str, str],
    ) -> str:
        return (
            "NUMBA_DISABLE_JIT=1, "
            f"MUJOCO_GL={env.get('MUJOCO_GL', '<unset, auto-detect>')}"
        )


BACKEND = RobocasaBackend()
