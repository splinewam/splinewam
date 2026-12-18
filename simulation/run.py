"""Single entrypoint for all distributed simulation environments.

Public use starts a launcher.  The launcher uses the same file internally for the
shared Master and worker roles, so an environment plugin only needs one module.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_SIMULATION_PARENT = _THIS_DIR.parent
if str(_SIMULATION_PARENT) not in sys.path:
    sys.path.insert(0, str(_SIMULATION_PARENT))

from simulation.common.environment import load_environment  # noqa: E402
from simulation.common.launcher import (  # noqa: E402
    add_common_launcher_args,
    run_launcher,
)
from simulation.common.master import (  # noqa: E402
    add_common_master_args,
    run_master_cli,
)
from simulation.common.worker import (  # noqa: E402
    add_common_worker_args,
    run_worker_cli,
)
from simulation.common import protocol  # noqa: E402


def _bootstrap_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--env", default=None)
    parser.add_argument(
        "--role",
        choices=("launcher", "master", "worker"),
        default="launcher",
    )
    return parser


def _role_parser(role: str, environment) -> argparse.ArgumentParser:
    descriptions = {
        "launcher": f"{environment.name} distributed simulation launcher",
        "master": f"{environment.name} distributed simulation master",
        "worker": f"{environment.name} distributed simulation worker",
    }
    parser = argparse.ArgumentParser(description=descriptions[role])
    parser.add_argument("--env", required=True, help="Environment plugin name")
    parser.add_argument("--role", choices=("launcher", "master", "worker"),
                        default=role, help=argparse.SUPPRESS)
    if role == "launcher":
        add_common_launcher_args(
            parser, default_num_steps_wait=environment.default_num_steps_wait)
        environment.add_arguments(parser)
    elif role == "master":
        add_common_master_args(
            parser, default_num_steps_wait=environment.default_num_steps_wait)
    else:
        add_common_worker_args(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    bootstrap = _bootstrap_parser()
    known, _ = bootstrap.parse_known_args(argv)
    if known.env is None:
        if argv is None:
            argv = sys.argv[1:]
        if "--help" in argv or "-h" in argv:
            parser = argparse.ArgumentParser(description="Unified distributed simulation entry point")
            parser.add_argument(
                "--env",
                required=True,
                help="Environment plugin name, e.g. libero, libero_plus, or robocasa",
            )
            parser.add_argument(
                "--role",
                choices=("launcher", "master", "worker"),
                default="launcher",
                help="Internal process role; normally leave as default launcher",
            )
            parser.print_help()
            return
        bootstrap.error("--env is required")
    environment = load_environment(known.env)
    parser = _role_parser(known.role, environment)
    args = parser.parse_args(argv)

    if args.role == "launcher":
        run_launcher(
            args,
            environment=environment,
            entrypoint=_THIS_DIR / "run.py",
        )
    elif args.role == "master":
        run_master_cli(args, backend=environment, protocol=protocol)
    else:
        run_worker_cli(args, backend=environment, protocol=protocol)


if __name__ == "__main__":
    main()
