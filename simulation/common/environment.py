"""Load a one-file environment plugin and expose the common runtime interface."""

from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from typing import Mapping

from .master import BinarySuccessReporter


_REQUIRED = (
    "list_episodes",
    "spec_to_dict",
    "spec_from_dict",
    "episode_key",
    "create_env",
)


@dataclass(frozen=True)
class EnvironmentWrapper:
    """Adapter between a compact environment plugin and the shared runtime."""

    key: str
    backend: object

    def __post_init__(self) -> None:
        missing = [name for name in _REQUIRED if not hasattr(self.backend, name)]
        if missing:
            raise TypeError(
                f"Environment plugin {self.key!r} is missing required attributes: {', '.join(missing)}")

    @property
    def name(self) -> str:
        return str(getattr(self.backend, "name", self.key))

    @property
    def default_num_steps_wait(self) -> int:
        return int(getattr(self.backend, "default_num_steps_wait", 0))

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        fn = getattr(self.backend, "add_arguments", None)
        if callable(fn):
            fn(parser)

    def list_episodes(self, args: argparse.Namespace) -> list:
        return self.backend.list_episodes(args)

    def spec_to_dict(self, spec: object) -> dict:
        return self.backend.spec_to_dict(spec)

    def spec_from_dict(self, data: dict):
        return self.backend.spec_from_dict(data)

    def episode_key(self, spec_dict: dict) -> str:
        return str(self.backend.episode_key(spec_dict))

    def episode_label(self, spec_dict: dict) -> str:
        fn = getattr(self.backend, "episode_label", None)
        return str(fn(spec_dict)) if callable(fn) else self.episode_key(spec_dict)

    def result_metadata(self, spec_dict: dict) -> dict:
        fn = getattr(self.backend, "result_metadata", None)
        return dict(fn(spec_dict)) if callable(fn) else {}

    def create_reporter(self):
        fn = getattr(self.backend, "create_reporter", None)
        if callable(fn):
            return fn()
        return BinarySuccessReporter("all", lambda _record: "all")

    def create_env(
        self,
        spec,
        *,
        seed: int | None,
        save_video_dir: str | None,
        save_chunk_dir: str | None = None,
    ):
        return self.backend.create_env(
            spec,
            seed=seed,
            save_video_dir=save_video_dir,
            save_chunk_dir=save_chunk_dir,
        )

    def worker_args(self, args: argparse.Namespace, context: object) -> list[str]:
        fn = getattr(self.backend, "worker_args", None)
        return list(fn(args, context)) if callable(fn) else []

    def worker_env(
        self,
        args: argparse.Namespace,
        context: object,
    ) -> Mapping[str, str]:
        fn = getattr(self.backend, "worker_env", None)
        return fn(args, context) if callable(fn) else {}

    def worker_description(
        self,
        args: argparse.Namespace,
        context: object,
        env: Mapping[str, str],
    ) -> str:
        fn = getattr(self.backend, "worker_description", None)
        return str(fn(args, context, env)) if callable(fn) else ""


def load_environment(name: str) -> EnvironmentWrapper:
    key = str(name).strip().lower().replace("-", "_")
    if not key.isidentifier() or key.startswith("_"):
        raise ValueError(f"Invalid environment name: {name!r}")
    try:
        module = importlib.import_module(f"simulation.environments.{key}")
    except ModuleNotFoundError as exc:
        if exc.name == f"simulation.environments.{key}":
            raise ValueError(
                f"Unknown environment {name!r}; expected simulation/environments/{key}.py"
            ) from exc
        raise
    if not hasattr(module, "BACKEND"):
        raise TypeError(f"Environment module {module.__name__} must export BACKEND")
    return EnvironmentWrapper(key=key, backend=module.BACKEND)


__all__ = ["EnvironmentWrapper", "load_environment"]
