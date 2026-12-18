"""Model-agnostic single-episode evaluation wrapper for LIBERO.

This module depends only on ``libero`` and ``numpy`` (no FastWAM code),
decoupling the LIBERO simulation environment from any specific policy so that
any model can be evaluated at atomic episode granularity.

Design boundaries (decoupling from specific models):
- Logic belonging to the LIBERO evaluation protocol that is identical across
  all models (episode enumeration, initial states, max steps, image orientation
  correction, no-op settling steps) lives on the environment side.
- Logic specific to a checkpoint, training statistics, or model conventions
  (image crop/resize, normalization, proprio quat2axisangle and concatenation,
  gripper sign flipping, action ensembling) stays on the model side.

See :meth:`LiberoEpisodeEnv._standardize_obs` for the standardized observation format.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from simulation.common.master import BinarySuccessReporter

logger = logging.getLogger(__name__)

# LIBERO reads ``LIBERO_CONFIG_PATH`` while importing ``libero.libero``.  Keep the
# repository-local configuration so a worker never falls back to the user's
# ``~/.libero/config.yaml``.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "libero"
os.environ["LIBERO_CONFIG_PATH"] = str(_DEFAULT_CONFIG_PATH)

# Rendering resolution used for training data, kept as the default.
LIBERO_ENV_RESOLUTION = 256

# Per-suite max evaluation steps (LIBERO evaluation protocol, model-agnostic).
_MAX_STEPS_BY_SUITE = {
    "libero_spatial": 400,
    "libero_object": 400,
    "libero_goal": 400,
    "libero_10": 700,
    "libero_90": 700,
}

# Optional override: --max-steps-by-suite is passed to worker subprocesses via env var,
# formatted as "libero_spatial=600,libero_object=600,libero_goal=600,libero_10=700".
MAX_STEPS_ENV_VAR = "SIM_LIBERO_MAX_STEPS"


def parse_max_steps_override(text: str | None) -> dict[str, int]:
    """Parse "suite=steps,..."; returns an empty dict for empty string or None."""
    out: dict[str, int] = {}
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, _, value = item.partition("=")
        if not value or int(value) <= 0:
            raise ValueError(f"max steps override must be formatted as suite=<positive int>, got {item!r}")
        out[name.strip()] = int(value)
    return out


def max_steps_with_override(task_suite_name: str, defaults: dict[str, int]) -> int:
    override = parse_max_steps_override(os.environ.get(MAX_STEPS_ENV_VAR))
    if task_suite_name in override:
        return override[task_suite_name]
    if task_suite_name not in defaults:
        raise ValueError(f"Unknown task suite: {task_suite_name}")
    return defaults[task_suite_name]


def add_max_steps_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-steps-by-suite",
        default=None,
        help="Override max_steps per suite, e.g., libero_spatial=600,libero_object=600,"
             "libero_goal=600,libero_10=700; defaults to plugin values when omitted",
    )


def max_steps_worker_env(args: argparse.Namespace) -> dict[str, str]:
    text = getattr(args, "max_steps_by_suite", None)
    if not text:
        return {}
    parse_max_steps_override(text)  # validate format eagerly
    return {MAX_STEPS_ENV_VAR: str(text)}

# Default dual cameras in LIBERO.
_DEFAULT_CAMERA_NAMES = ("agentview", "robot0_eye_in_hand")

# Keep video basenames below Linux's 255-byte NAME_MAX limit.  The margin leaves
# room for filesystem differences and future filename metadata.
_VIDEO_FILENAME_MAX_BYTES = 240

# Native LIBERO no-op used to settle objects after reset: -1 in the last dim opens the gripper.
# This is an environment initialization action, not a degraded fallback policy action.
_DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


@dataclass(frozen=True)
class LiberoEpisodeSpec:
    """Lightweight description of an episode to evaluate (excludes large initial-state arrays)."""

    task_suite_name: str
    task_id: int
    trial_idx: int
    task_description: str

    def __str__(self) -> str:  # for logging and filenames
        return f"{self.task_suite_name}/task{self.task_id}/trial{self.trial_idx}"


class LiberoEpisodeEnv:
    """Atomic evaluation wrapper for a single LIBERO episode.

    Each instance corresponds to one rollout identified by ``(task_suite, task_id, trial_idx)``.
    Typical usage::

        specs = LiberoEpisodeEnv.list_episodes(["libero_spatial"], num_trials_per_task=10)
        env = LiberoEpisodeEnv(specs[0])
        obs = env.reset()
        obs = env.settle()              # optional: step no-ops to let objects settle
        for _ in range(env.max_steps):
            action = policy(obs)        # model side handles pre-/post-processing
            obs, reward, done, info = env.step(action)
            if done:
                break
        success = env.check_success()
        env.close()
    """

    def __init__(
        self,
        spec: LiberoEpisodeSpec,
        *,
        resolution: int = LIBERO_ENV_RESOLUTION,
        camera_names: tuple[str, ...] = _DEFAULT_CAMERA_NAMES,
        seed: Optional[int] = None,
        save_video_dir: Optional[str] = None,
        save_chunk_dir: Optional[str] = None,
    ) -> None:
        # Defer importing libero until instantiation to avoid simulator side effects when only enumerating.
        import pathlib

        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        self.spec = spec
        self.resolution = int(resolution)
        self.camera_names = tuple(camera_names)
        self.seed = seed
        self.save_video_dir = (
            pathlib.Path(save_video_dir) if save_video_dir is not None else None
        )
        self.save_chunk_dir = (
            pathlib.Path(save_chunk_dir) if save_chunk_dir is not None else None
        )

        benchmark_dict = benchmark.get_benchmark_dict()
        if spec.task_suite_name not in benchmark_dict:
            raise ValueError(f"Unknown task suite: {spec.task_suite_name}")
        task_suite = benchmark_dict[spec.task_suite_name]()

        task = task_suite.get_task(spec.task_id)
        self.task_description = task.language

        # Fetch all initial states for this task and index cyclically by trial_idx.
        init_states = task_suite.get_task_init_states(spec.task_id)
        if len(init_states) == 0:
            raise ValueError(f"task {spec.task_id} has no initial states.")
        self._init_state = init_states[spec.trial_idx % len(init_states)]

        bddl_file = (
            pathlib.Path(get_libero_path("bddl_files"))
            / task.problem_folder
            / task.bddl_file
        )
        env_args = {
            "bddl_file_name": str(bddl_file),
            "camera_heights": self.resolution,
            "camera_widths": self.resolution,
            "camera_names": list(self.camera_names),
        }
        self._env = OffScreenRenderEnv(**env_args)
        if seed is not None:
            # IMPORTANT: seed affects object positions even when using fixed initial states.
            self._env.seed(int(seed))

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
        logger.info("Created LIBERO episode env: %s", spec)

    # ------------------------------------------------------------------
    # Episode enumeration
    # ------------------------------------------------------------------
    @classmethod
    def list_episodes(
        cls,
        task_suite_names: list[str],
        num_trials_per_task: Optional[int] = None,
    ) -> list[LiberoEpisodeSpec]:
        """Enumerate all evaluation episodes across the given suites.

        Args:
            task_suite_names: List of suite names to evaluate, e.g. ``["libero_spatial"]``.
            num_trials_per_task: Number of trials per task. ``None`` uses the number of
                initial states bundled with each task; an integer cycles or truncates as needed.

        Returns:
            List of ``LiberoEpisodeSpec`` items ready for environment construction.
        """
        from libero.libero import benchmark

        benchmark_dict = benchmark.get_benchmark_dict()
        specs: list[LiberoEpisodeSpec] = []
        for suite_name in task_suite_names:
            if suite_name not in benchmark_dict:
                raise ValueError(f"Unknown task suite: {suite_name}")
            task_suite = benchmark_dict[suite_name]()
            for task_id in range(int(task_suite.n_tasks)):
                task = task_suite.get_task(task_id)
                num_init = len(task_suite.get_task_init_states(task_id))
                num_trials = num_init if num_trials_per_task is None else int(num_trials_per_task)
                for trial_idx in range(num_trials):
                    specs.append(
                        LiberoEpisodeSpec(
                            task_suite_name=suite_name,
                            task_id=task_id,
                            trial_idx=trial_idx,
                            task_description=task.language,
                        )
                    )
        return specs

    @staticmethod
    def get_max_steps(task_suite_name: str) -> int:
        """Return max evaluation steps for a suite (LIBERO protocol, overridable via --max-steps-by-suite)."""
        return max_steps_with_override(task_suite_name, _MAX_STEPS_BY_SUITE)

    @staticmethod
    def dummy_action() -> list[float]:
        """No-op action for stepping the simulator while keeping the robot still."""
        return list(_DUMMY_ACTION)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def max_steps(self) -> int:
        return self.get_max_steps(self.spec.task_suite_name)

    @property
    def num_cameras(self) -> int:
        return len(self.camera_names)

    # ------------------------------------------------------------------
    # Observation standardization
    # ------------------------------------------------------------------
    def _standardize_obs(self, raw_obs: dict) -> dict:
        """Convert raw LIBERO obs into a model-agnostic standard dictionary.

        Exposes only camera images and robot proprioception (no object state):
        - images: per-camera uint8 HWC arrays rotated 180 deg (LIBERO offscreen
          renders are flipped vertically and horizontally; rotating 180 deg
          matches dataset orientation).
        - state: all raw robot proprioception fields (``robot0_*``, including
          EEF pose, gripper qpos/qvel, joint pos/cos/sin/vel, etc.), without
          quat2axisangle or concatenation (left to the model side). The
          aggregate ``robot0_proprio-state`` vector is also preserved.
        """
        images: dict[str, np.ndarray] = {}
        for cam in self.camera_names:
            key = f"{cam}_image"
            if key not in raw_obs:
                raise KeyError(f"Missing camera image field in obs: {key}")
            # IMPORTANT: rotate 180 deg to match dataset/training orientation.
            images[cam] = np.ascontiguousarray(raw_obs[key][::-1, ::-1])

        # Collect all robot proprioception fields: starting with robot0_ and non-image.
        # Object states (<obj>_pos / object-state, etc.) do not start with robot0_ and are excluded.
        image_keys = {f"{cam}_image" for cam in self.camera_names}
        state: dict[str, np.ndarray] = {}
        for key, value in raw_obs.items():
            if key in image_keys:
                continue
            if key.startswith("robot0_"):
                state[key] = np.asarray(value, dtype=np.float32)

        return {"images": images, "state": state}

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
        description = self.task_description.replace(" ", "_")
        filename_prefix = (
            f"task{self.spec.task_id:02d}_trial{self.spec.trial_idx:03d}_{success}_"
        )
        filename_suffix = ".mp4"
        description_budget = (
            _VIDEO_FILENAME_MAX_BYTES
            - len(filename_prefix.encode("utf-8"))
            - len(filename_suffix.encode("utf-8"))
        )
        description_bytes = description.encode("utf-8")
        if len(description_bytes) > description_budget:
            description = description_bytes[:description_budget].decode(
                "utf-8", errors="ignore"
            )
            logger.warning(
                "Video filename too long; truncated language description: %s (limit %d bytes)",
                self.spec,
                _VIDEO_FILENAME_MAX_BYTES,
            )
        return f"{filename_prefix}{description}"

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
        out_dir = self.save_video_dir / self.spec.task_suite_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename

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
        out_dir = self.save_chunk_dir / self.spec.task_suite_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{self._episode_filename_stem(success)}.json"
        stem = f"task{self.spec.task_id:02d}_trial{self.spec.trial_idx:03d}_"
        for old in out_dir.glob(f"{stem}*.json"):
            if old == out_path:
                continue
            try:
                old.unlink()
                logger.info("Removed stale action chunks for same trial (rerun overwrite): %s", old.name)
            except OSError:
                logger.warning("Failed to remove stale action chunks %s; deduplicate by trial in post-processing", old.name)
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
                len(self._frame_buffer),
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
    def reset(self, num_steps_wait: int = 0) -> dict:
        """Reset the environment to this episode's initial state and return standardized obs.

        Args:
            num_steps_wait: Number of no-op settling steps after reset (LIBERO
                evaluation convention). These dummy steps do not count toward
                max_steps; intermediate frames are not recorded, and only the
                final settled frame is recorded as the start of the video (the
                robot does not move during settling, so intermediate frames are
                uninformative for playback).

        Also clears the video frame buffer.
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
        raw_obs = self._env.set_init_state(self._init_state)
        self._last_obs = self._standardize_obs(raw_obs)

        for _ in range(int(num_steps_wait)):
            raw_obs, _, _, _ = self._env.step(self.dummy_action())
            self._last_obs = self._standardize_obs(raw_obs)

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
            action: 7-D action ``[dx,dy,dz,droll,dpitch,dyaw,gripper]`` following
                the native LIBERO convention (gripper: -1=open / +1=close).

        Returns:
            ``(obs, reward, done, info)``, where ``done`` is the evaluation
            success/termination signal.

        When video recording is enabled, appends one frame per step and writes
        the video to disk once done or when step count reaches max_steps.
        """
        self._ensure_open()
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        raw_obs, reward, done, info = self._env.step(action.tolist())
        self._last_obs = self._standardize_obs(raw_obs)
        self._step_count += 1
        self._record_frame(self._last_obs)

        done = bool(done)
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
        success/termination) is reached or step count hits ``max_steps``.

        Args:
            actions: Array of shape ``[T, action_dim]`` or length-T action sequence.
                Each action follows native LIBERO conventions (gripper: -1=open / +1=close).

        Returns:
            ``(obs, done, info)``:
            - ``obs``: final standardized obs after the chunk.
            - ``done``: whether the episode completed/terminated during the chunk.
            - ``info``: summary dict containing ``num_executed`` (steps executed),
              ``last_reward``, ``reached_max_steps``, and ``raw_info`` (last frame's raw info).
        """
        self._ensure_open()
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.ndim != 2:
            raise ValueError(f"actions must have shape [T, action_dim] or [action_dim], got {actions.shape}")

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
        return bool(self._env.check_success())

    def close(self) -> None:
        """Release simulator resources (idempotent).

        If video recording is enabled but has not been flushed yet (e.g., the
        caller exited before done / max_steps), flush once using the current
        success status before closing so no footage is lost.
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
            logger.exception("Error closing LIBERO env: %s", self.spec)
        finally:
            self._closed = True
            self._last_obs = None
            logger.info("Closed LIBERO episode env: %s", self.spec)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Environment is closed; cannot continue.")

    def __enter__(self) -> "LiberoEpisodeEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class LiberoBackend:
    name = "LIBERO"
    default_num_steps_wait = 30

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--suites", nargs="+", default=["libero_spatial"])
        parser.add_argument(
            "--num-trials",
            type=int,
            default=None,
            help="Number of trials per task; uses all init states when omitted",
        )
        add_max_steps_argument(parser)
        parser.add_argument("--task-ids", type=int, nargs="+", default=None,
                            help="Evaluate only these task IDs (shared across suites); evaluates all when omitted")

    @staticmethod
    def list_episodes(args: argparse.Namespace) -> list[LiberoEpisodeSpec]:
        specs = LiberoEpisodeEnv.list_episodes(
            args.suites, num_trials_per_task=args.num_trials)
        task_ids = getattr(args, "task_ids", None)
        if task_ids:
            specs = [sp for sp in specs if sp.task_id in set(task_ids)]
        return specs

    @staticmethod
    def spec_to_dict(spec: LiberoEpisodeSpec) -> dict:
        return {
            "task_suite_name": spec.task_suite_name,
            "task_id": int(spec.task_id),
            "trial_idx": int(spec.trial_idx),
            "task_description": spec.task_description,
        }

    @staticmethod
    def spec_from_dict(data: dict) -> LiberoEpisodeSpec:
        return LiberoEpisodeSpec(
            task_suite_name=data["task_suite_name"],
            task_id=int(data["task_id"]),
            trial_idx=int(data["trial_idx"]),
            task_description=data.get("task_description", ""),
        )

    @staticmethod
    def episode_key(spec_dict: dict) -> str:
        return (
            f"{spec_dict['task_suite_name']}/"
            f"{int(spec_dict['task_id'])}/{int(spec_dict['trial_idx'])}"
        )

    @staticmethod
    def episode_label(spec_dict: dict) -> str:
        return (
            f"{spec_dict['task_suite_name']}/task{int(spec_dict['task_id'])}/"
            f"trial{int(spec_dict['trial_idx'])}"
        )

    @staticmethod
    def result_metadata(spec_dict: dict) -> dict:
        return {
            "task_suite_name": spec_dict["task_suite_name"],
            "task_id": int(spec_dict["task_id"]),
            "trial_idx": int(spec_dict["trial_idx"]),
        }

    @staticmethod
    def create_reporter() -> BinarySuccessReporter:
        return BinarySuccessReporter(
            "suite", lambda record: str(record.get("task_suite_name", "?")))

    @staticmethod
    def create_env(
        spec: LiberoEpisodeSpec,
        *,
        seed: int | None,
        save_video_dir: str | None,
        save_chunk_dir: str | None = None,
    ) -> LiberoEpisodeEnv:
        return LiberoEpisodeEnv(
            spec,
            seed=seed,
            save_video_dir=save_video_dir,
            save_chunk_dir=save_chunk_dir,
        )

    @staticmethod
    def worker_env(args: argparse.Namespace, context: object) -> dict[str, str]:
        """Explicitly pass LIBERO config path (and optional max_steps override) to each worker subprocess."""
        return {"LIBERO_CONFIG_PATH": str(_DEFAULT_CONFIG_PATH), **max_steps_worker_env(args)}


BACKEND = LiberoBackend()
