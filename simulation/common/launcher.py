"""Common multi-node process launcher with per-worker resource hooks."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("launcher")


@dataclass(frozen=True)
class WorkerLaunchContext:
    rank: int
    world_size: int
    local_index: int
    global_index: int
    workers_per_node: int
    identity: str


def add_common_launcher_args(
    parser: argparse.ArgumentParser,
    *,
    default_num_steps_wait: int,
) -> None:
    parser.add_argument("--workers-per-node", type=int, default=2)
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--num-steps-wait", type=int, default=default_num_steps_wait)
    parser.add_argument("--model-port", type=int, default=5558)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output root directory storing logs/, videos/, chunks/, results.jsonl, and master_addr.txt.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from <output-dir>/results.jsonl; logs are opened in append mode.",
    )
    parser.add_argument(
        "--no-retry-crashed",
        action="store_true",
        help="Skip previously crashed episodes when resuming.",
    )
    parser.add_argument(
        "--advertise-addr",
        default=None,
        help="Address written to master_addr.txt for model clients; auto-detected by default.",
    )


def _detect_advertise_addr() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("**.***.***.***", 1))
        return sock.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"
    finally:
        sock.close()


def run_launcher(
    args: argparse.Namespace,
    *,
    environment,
    entrypoint: Path,
) -> None:
    """Launch one Master on rank 0 and one simulator process per worker slot.

    ``worker_env`` is evaluated separately for every worker. A GPU simulator backend can assign
    ``CUDA_VISIBLE_DEVICES`` from ``WorkerLaunchContext.local_index`` without changing this code.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if args.workers_per_node < 1:
        raise ValueError("--workers-per-node must be >= 1")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    master_env_port = int(os.environ.get("MASTER_PORT", "5557"))
    if not 0 <= rank < world_size:
        raise ValueError(f"Expected 0 <= RANK < WORLD_SIZE, got {rank}/{world_size}")

    total_workers = world_size * args.workers_per_node
    logger.info(
        "%s RANK=%d/%d MASTER=%s:%d workers/node=%d total_workers=%d",
        environment.name,
        rank,
        world_size,
        master_addr,
        master_env_port,
        args.workers_per_node,
        total_workers,
    )

    output_dir = Path(args.output_dir)
    log_dir = output_dir / "logs"
    video_dir = output_dir / "videos"
    chunk_dir = output_dir / "chunks"
    log_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    spec_file = log_dir / "episode_specs.json"

    if rank == 0:
        specs = environment.list_episodes(args)
        if args.num_episodes is not None:
            specs = specs[:args.num_episodes]
        spec_data = [environment.spec_to_dict(spec) for spec in specs]
        spec_tmp = spec_file.with_suffix(".json.tmp")
        spec_tmp.write_text(
            json.dumps(spec_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(spec_tmp, spec_file)
        logger.info("Generated %d episodes: %s", len(spec_data), spec_file)

        advertise = args.advertise_addr or _detect_advertise_addr()
        addr_file = output_dir / "master_addr.txt"
        tmp = addr_file.with_suffix(".txt.tmp")
        tmp.write_text(f"{advertise}\n", encoding="utf-8")
        os.replace(tmp, addr_file)
        logger.info("Wrote master address file: %s -> %s", addr_file, advertise)

    procs: list[subprocess.Popen] = []
    log_files: list = []

    def spawn_logged(cmd: list[str], name: str, env: dict[str, str]) -> subprocess.Popen:
        stream = open(
            log_dir / f"{name}.log",
            "a" if args.resume else "w",
            encoding="utf-8",
        )
        log_files.append(stream)
        logger.info("Process %s log -> %s", name, log_dir / f"{name}.log")
        return subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)

    if rank == 0:
        master_cmd = [
            sys.executable,
            "-u",
            str(entrypoint),
            "--env",
            environment.key,
            "--role",
            "master",
            "--spec-file",
            str(spec_file),
            "--env-port",
            str(master_env_port),
            "--model-port",
            str(args.model_port),
            "--expected-workers",
            str(total_workers),
            "--num-steps-wait",
            str(args.num_steps_wait),
            "--results-file",
            str(output_dir / "results.jsonl"),
            "--log-file",
            str(log_dir / "master.log"),
        ]
        if args.resume:
            master_cmd.append("--resume")
        if args.no_retry_crashed:
            master_cmd.append("--no-retry-crashed")
        logger.info("Starting master: %s", " ".join(master_cmd))
        procs.append(subprocess.Popen(master_cmd))

    for local_index in range(args.workers_per_node):
        identity = f"r{rank}-w{local_index}"
        ctx = WorkerLaunchContext(
            rank=rank,
            world_size=world_size,
            local_index=local_index,
            global_index=rank * args.workers_per_node + local_index,
            workers_per_node=args.workers_per_node,
            identity=identity,
        )
        worker_cmd = [
            sys.executable,
            "-u",
            str(entrypoint),
            "--env",
            environment.key,
            "--role",
            "worker",
            "--master-addr",
            master_addr,
            "--master-env-port",
            str(master_env_port),
            "--identity",
            identity,
            "--seed",
            str(args.seed),
            "--save-video-dir",
            str(video_dir),
            "--save-chunk-dir",
            str(chunk_dir),
            *environment.worker_args(args, ctx),
        ]
        worker_env = dict(os.environ)
        worker_env.update({
            str(k): str(v) for k, v in environment.worker_env(args, ctx).items()
        })
        suffix = environment.worker_description(args, ctx, worker_env)
        logger.info("Starting env worker %s%s", identity, f" ({suffix})" if suffix else "")
        procs.append(spawn_logged(worker_cmd, identity, worker_env))

    def terminate_all(*_args) -> None:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()

    signal.signal(signal.SIGINT, terminate_all)
    signal.signal(signal.SIGTERM, terminate_all)

    exit_code = 0
    try:
        while True:
            running = [proc for proc in procs if proc.poll() is None]
            failed = [proc for proc in procs if proc.poll() not in (None, 0)]
            if failed:
                exit_code = failed[0].returncode or 1
                terminate_all()
                break
            if not running:
                break
            time.sleep(0.2)
        for proc in procs:
            ret = proc.wait()
            if ret != 0 and exit_code == 0:
                exit_code = ret
    finally:
        terminate_all()
        for stream in log_files:
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass
    logger.info("RANK=%d all processes exited, exit_code=%d", rank, exit_code)
    raise SystemExit(exit_code)


__all__ = [
    "WorkerLaunchContext",
    "add_common_launcher_args",
    "run_launcher",
]
