"""LIBERO-plus episode plugin.

LIBERO-plus keeps LIBERO's seven-dimensional action and observation interface, but
expands each of the four standard suites with perturbation-specific tasks.  The
plus package also uses virtual BDDL names for camera, robot-state and sensor-noise
variants; ``ControlEnv`` resolves those names at environment construction time.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import io
import logging
import os
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from simulation.common.master import BinarySuccessReporter

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PLUS_ROOT_ENV = os.environ.get("LIBERO_PLUS_ROOT")
_PLUS_ROOT = Path(os.path.expanduser(_PLUS_ROOT_ENV)).resolve() if _PLUS_ROOT_ENV else None
_CONFIG_PATH = _REPO_ROOT / "configs" / "libero_plus"

if _PLUS_ROOT is not None and str(_PLUS_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUS_ROOT))

from .libero import (  # noqa: E402
    LIBERO_ENV_RESOLUTION,
    LiberoEpisodeEnv,
    add_max_steps_argument,
    max_steps_with_override,
    max_steps_worker_env,
)

# The sibling import initializes the standard LIBERO plugin as well; restore the
# plus-specific path after that import before importing any external plus module.
os.environ["LIBERO_CONFIG_PATH"] = str(_CONFIG_PATH)


_SUITE_NAMES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)
_MAX_STEPS_BY_SUITE = {
    "libero_spatial": 400,
    "libero_object": 400,
    "libero_goal": 400,
    "libero_10": 700,
}
@dataclass(frozen=True)
class LiberoPlusEpisodeSpec:
    """Describes one rollout of a LIBERO-plus perturbation task."""

    task_suite_name: str
    task_id: int
    trial_idx: int
    task_description: str
    category: str
    difficulty_level: Optional[int]

    def __str__(self) -> str:
        return f"{self.task_suite_name}/task{self.task_id}/trial{self.trial_idx}"


@lru_cache(maxsize=1)
def _classification_by_suite() -> dict[str, dict[str, dict]]:
    if _PLUS_ROOT is not None:
        path = _PLUS_ROOT / "libero" / "libero" / "benchmark" / "task_classification.json"
    else:
        from libero.libero import benchmark as _bm

        path = Path(_bm.__file__).resolve().parent / "task_classification.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"LIBERO-plus task_classification.json not found at {path}. "
            "Install LIBERO-plus or set LIBERO_PLUS_ROOT=<LIBERO-plus-dir>."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        suite_name: {str(item["name"]): dict(item) for item in items}
        for suite_name, items in raw.items()
    }


def _get_task_metadata(suite_name: str, task_name: str) -> dict:
    try:
        return _classification_by_suite()[suite_name][task_name]
    except KeyError as exc:
        raise KeyError(
            f"Entry {suite_name}/{task_name} not found in LIBERO-plus classification"
        ) from exc


@lru_cache(maxsize=4)
def _get_task_suite(suite_name: str):
    """Construct and cache a suite while suppressing verbose stdout from plus benchmark init."""
    from libero.libero import benchmark

    benchmark_dict = benchmark.get_benchmark_dict()
    if suite_name not in benchmark_dict:
        raise ValueError(f"Unknown LIBERO-plus task suite: {suite_name}")
    with contextlib.redirect_stdout(io.StringIO()):
        return benchmark_dict[suite_name]()


def _task_bddl_path(task_suite_name: str, task) -> Path:
    """Return the task's BDDL path, including virtual perturbation filenames used by plus."""
    return Path(_get_libero_path("bddl_files")) / task_suite_name / str(task.bddl_file)


def _task_init_states_path(task_suite_name: str, task) -> tuple[Path, bool]:
    """Resolve the initial-states path according to LIBERO-plus benchmark rules.

    LIBERO-plus task names include perturbation suffixes, while initial-state
    files usually reuse the base task. This preserves the branch order of
    ``Benchmark.get_task_init_states``; in particular, ``_table_`` / ``_tb_``
    only strip numbered perturbation suffixes rather than truncating at the
    first occurrence of the marker, since base task names can themselves
    contain ``_table_``.
    """
    filename = str(task.init_states_file)
    init_root = Path(_get_libero_path("init_states"))
    if "_add_" in filename or "_level" in filename:
        return init_root / "libero_newobj" / task_suite_name / filename, True

    extension = filename.rsplit(".", 1)[-1]
    if "_language_" in filename:
        filename = filename.split("_language_", 1)[0] + "." + extension
    elif "_view_" in filename:
        filename = filename.split("_view_", 1)[0] + "." + extension
    else:
        if "_table_" in filename:
            filename = re.sub(r"_table_\d+", "", filename)
        if "_tb_" in filename:
            filename = re.sub(r"_tb_\d+", "", filename)
        if "_light_" in filename:
            filename = filename.split("_light_", 1)[0] + "." + extension
    return init_root / task_suite_name / filename, False


def _get_libero_path(key: str) -> str:
    # Import lazily so merely loading ``simulation/run.py --help`` does not load
    # MuJoCo or the plus benchmark package.
    from libero.libero import get_libero_path

    return get_libero_path(key)


def _load_init_states(path: Path, reshape_single_state: bool):
    import torch

    if not path.exists():
        raise FileNotFoundError(f"LIBERO-plus initial states file not found: {path}")
    # The plus environment is installed with PyTorch 2.6, whose default
    # ``weights_only=True`` rejects the trusted tensor-only init files.
    try:
        init_states = torch.load(str(path), weights_only=False)
    except TypeError:  # compatibility with older PyTorch releases
        init_states = torch.load(str(path))
    if reshape_single_state and getattr(init_states, "ndim", 0) == 1:
        init_states = init_states.reshape(1, -1)
    return init_states


def _optional_difficulty(value) -> Optional[int]:
    return None if value is None else int(value)


# For tasks without ``_language_``, the plus benchmark registry converts
# underscores in the **filename** to spaces as task.language
# (``grab_language_from_filename``), leaking perturbation suffixes verbatim into
# the instruction, e.g., "... place it on the plate table 1" or
# "... initstate 0 noise 3". Strip them here.
#
# Across all 10,030 tasks, there are exactly 8 suffix patterns (one per task,
# with no exceptions):
#   _view_<h>_<v>_<scale>_<rot>_<vert>_initstate_<k>[_noise_<n>]  camera / robot init state / sensor noise
#   _light_<n>                                                    lighting
#   _table_<n> / _tb_<n>                                          background texture
#   _add_<n> / [_moved]_level<n>_sample<m>                        object layout
# Must be end-anchored and require trailing digits: base task names themselves
# may contain "_table_" (e.g., pick_up_the_black_bowl_from_table_center_...), so
# truncating at the first marker occurrence would cut off the sentence.
_PERTURB_SUFFIX_RE = re.compile(
    r"(?: view \d+ \d+ \d+ \d+ \d+ initstate \d+(?: noise \d+)?"
    r"| light \d+| add \d+| table \d+| tb \d+"
    r"|(?: moved)? level\d+ sample\d+)$"
)


def _task_language(task) -> str:
    """Evaluation instruction: registry task.language with perturbation suffixes stripped.

    Follows LIBERO as well as OpenVLA / OpenVLA-OFT / openpi / lerobot harnesses
    by sourcing from ``task.language``; the only difference is stripping the
    suffix so non-language perturbations receive instructions identical to the
    training data (8493/8493 exact matches against training text).

    For language-paraphrase tasks (task name contains ``_language_``),
    ``task.language`` already holds the rewritten BDDL text with no suffix to
    strip and is returned verbatim, as that is what the perturbation tests.
    """
    language = str(task.language).strip()
    if "_language_" in str(task.name):
        return language
    return _PERTURB_SUFFIX_RE.sub("", language).strip()


class LiberoPlusEpisodeEnv(LiberoEpisodeEnv):
    """Reuse the LIBERO rollout state machine with LIBERO-plus task and scene resolution."""

    def __init__(
        self,
        spec: LiberoPlusEpisodeSpec,
        *,
        resolution: int = LIBERO_ENV_RESOLUTION,
        camera_names: tuple[str, ...] = ("agentview", "robot0_eye_in_hand"),
        seed: Optional[int] = None,
        save_video_dir: Optional[str] = None,
        save_chunk_dir: Optional[str] = None,
    ) -> None:
        import pathlib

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

        task_suite = _get_task_suite(spec.task_suite_name)
        task = task_suite.get_task(spec.task_id)
        self.task_description = _task_language(task)

        init_path, reshape_single_state = _task_init_states_path(
            spec.task_suite_name, task)
        init_states = _load_init_states(init_path, reshape_single_state)
        if len(init_states) == 0:
            raise ValueError(f"task {spec.task_id} has no initial states.")
        self._init_state = init_states[spec.trial_idx % len(init_states)]

        # Do not check this path with exists(): plus's ControlEnv deliberately
        # accepts virtual camera/robot/noise BDDL names and resolves them itself.
        bddl_file = _task_bddl_path(spec.task_suite_name, task)
        env_args = {
            "bddl_file_name": str(bddl_file),
            "camera_heights": self.resolution,
            "camera_widths": self.resolution,
            "camera_names": list(self.camera_names),
        }
        self._env = OffScreenRenderEnv(**env_args)
        if seed is not None:
            self._env.seed(int(seed))

        self._last_obs: Optional[dict] = None
        self._closed = False
        self._frame_buffer: list[np.ndarray] = []
        self._video_saved = False
        self._action_chunk_lengths: list[int] = []
        self._action_chunk_delays: list[int] = []
        self._raw_action_lengths: list[int] = []
        self._chunks_saved = False
        self._step_count = 0
        logger.info(
            "Created LIBERO-plus episode env: %s category=%s difficulty=%s",
            spec,
            spec.category,
            spec.difficulty_level,
        )

    @classmethod
    def list_episodes(
        cls,
        task_suite_names: list[str],
        num_trials_per_task: Optional[int] = 1,
    ) -> list[LiberoPlusEpisodeSpec]:
        if num_trials_per_task is None:
            num_trials_per_task = 1
        num_trials = int(num_trials_per_task)
        if num_trials < 1:
            raise ValueError("LIBERO-plus --num-trials must be >= 1")

        specs: list[LiberoPlusEpisodeSpec] = []
        for suite_name in task_suite_names:
            if suite_name not in _SUITE_NAMES:
                raise ValueError(
                    f"Unknown LIBERO-plus task suite: {suite_name}; "
                    f"valid options: {', '.join(_SUITE_NAMES)}"
                )
            task_suite = _get_task_suite(suite_name)
            for task_id in range(int(task_suite.n_tasks)):
                task = task_suite.get_task(task_id)
                metadata = _get_task_metadata(suite_name, task.name)
                description = _task_language(task)
                for trial_idx in range(num_trials):
                    specs.append(
                        LiberoPlusEpisodeSpec(
                            task_suite_name=suite_name,
                            task_id=task_id,
                            trial_idx=trial_idx,
                            task_description=description,
                            category=str(metadata["category"]),
                            difficulty_level=_optional_difficulty(
                                metadata.get("difficulty_level")),
                        )
                    )
        return specs

    @staticmethod
    def get_max_steps(task_suite_name: str) -> int:
        return max_steps_with_override(task_suite_name, _MAX_STEPS_BY_SUITE)


class LiberoPlusReporter:
    """Aggregate success rates across suite, perturbation category, and difficulty level."""

    def __init__(self) -> None:
        self._suite = BinarySuccessReporter(
            "suite", lambda record: str(record.get("task_suite_name", "?")))
        self._category = BinarySuccessReporter(
            "category", lambda record: str(record.get("category", "unknown")))
        self._difficulty = BinarySuccessReporter(
            "difficulty",
            lambda record: (
                "unknown"
                if record.get("difficulty_level") is None
                else str(record["difficulty_level"])
            ),
        )

    def add(self, record: dict) -> None:
        self._suite.add(record)
        self._category.add(record)
        self._difficulty.add(record)

    def progress_text(self) -> str:
        return f"{self._suite.progress_text()} | {self._category.progress_text()}"

    def final_lines(self) -> list[str]:
        lines = ["By suite:", *self._suite.final_lines()]
        lines.extend(["By perturbation category:", *self._category.final_lines()])
        lines.extend(["By difficulty:", *self._difficulty.final_lines()])
        return lines


class LiberoPlusBackend:
    name = "LIBERO-plus"
    default_num_steps_wait = 30

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--suites",
            nargs="+",
            default=list(_SUITE_NAMES),
            help="LIBERO-plus suites; standard evaluation uses libero_spatial/object/goal/10",
        )
        parser.add_argument(
            "--num-trials",
            type=int,
            default=1,
            help="Number of trials per perturbed task; defaults to 1 initial state per task",
        )
        add_max_steps_argument(parser)

    @staticmethod
    def list_episodes(args: argparse.Namespace) -> list[LiberoPlusEpisodeSpec]:
        return LiberoPlusEpisodeEnv.list_episodes(
            args.suites, num_trials_per_task=args.num_trials)

    @staticmethod
    def spec_to_dict(spec: LiberoPlusEpisodeSpec) -> dict:
        return {
            "task_suite_name": spec.task_suite_name,
            "task_id": int(spec.task_id),
            "trial_idx": int(spec.trial_idx),
            "task_description": spec.task_description,
            "category": spec.category,
            "difficulty_level": spec.difficulty_level,
        }

    @staticmethod
    def spec_from_dict(data: dict) -> LiberoPlusEpisodeSpec:
        return LiberoPlusEpisodeSpec(
            task_suite_name=data["task_suite_name"],
            task_id=int(data["task_id"]),
            trial_idx=int(data["trial_idx"]),
            task_description=data.get("task_description", ""),
            category=str(data.get("category", "unknown")),
            difficulty_level=_optional_difficulty(data.get("difficulty_level")),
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
            "category": spec_dict.get("category", "unknown"),
            "difficulty_level": _optional_difficulty(
                spec_dict.get("difficulty_level")),
        }

    @staticmethod
    def create_reporter() -> LiberoPlusReporter:
        return LiberoPlusReporter()

    @staticmethod
    def create_env(
        spec: LiberoPlusEpisodeSpec,
        *,
        seed: int | None,
        save_video_dir: str | None,
        save_chunk_dir: str | None = None,
    ) -> LiberoPlusEpisodeEnv:
        return LiberoPlusEpisodeEnv(
            spec,
            seed=seed,
            save_video_dir=save_video_dir,
            save_chunk_dir=save_chunk_dir,
        )

    @staticmethod
    def worker_env(args: argparse.Namespace, context: object) -> dict[str, str]:
        return {"LIBERO_CONFIG_PATH": str(_CONFIG_PATH), **max_steps_worker_env(args)}


BACKEND = LiberoPlusBackend()
