"""Environment-independent distributed Master and result reporting interfaces."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol, runtime_checkable

import zmq

logger = logging.getLogger("master")
RESULTS_FILENAME = "results.jsonl"


def load_finished_keys(results_path: Path) -> dict[str, dict]:
    """Read a JSONL checkpoint, ignoring incomplete/corrupt lines."""
    finished: dict[str, dict] = {}
    if not results_path.exists():
        return finished
    bad = 0
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = rec["key"]
            except Exception:  # noqa: BLE001
                bad += 1
                continue
            finished[str(key)] = rec
    if bad:
        logger.warning(
            "Checkpoint file %s has %d unparseable line(s) skipped; corresponding episodes will be re-run.",
            results_path,
            bad,
        )
    return finished


def append_result(results_path: Path, record: dict) -> None:
    """Append and fsync one result record."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
    with open(results_path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def setup_logging(log_file: Optional[str] = None, *, append: bool = False) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(
            log_file, mode="a" if append else "w", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
        force=True,
    )


@runtime_checkable
class ResultReporter(Protocol):
    """Environment-owned metric aggregation.

    A future environment may implement arbitrary task hierarchies and official metrics without
    changing the scheduler. Records include standard execution fields plus backend metadata.
    """

    def add(self, record: dict) -> None: ...

    def progress_text(self) -> str: ...

    def final_lines(self) -> list[str]: ...


class BinarySuccessReporter:
    """Default grouped success reporter for environments with boolean episode success."""

    def __init__(
        self,
        group_name: str,
        group_from_record: Callable[[dict], str],
    ) -> None:
        self.group_name = group_name
        self.group_from_record = group_from_record
        self.stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"done": 0, "success": 0, "crashed": 0})

    def add(self, record: dict) -> None:
        group = str(self.group_from_record(record))
        stat = self.stats[group]
        stat["done"] += 1
        if record.get("crashed"):
            stat["crashed"] += 1
        elif record.get("success"):
            stat["success"] += 1

    def progress_text(self) -> str:
        if not self.stats:
            return f"Per-{self.group_name}: no results yet"
        parts = []
        for name, stat in sorted(self.stats.items()):
            rate = 100.0 * stat["success"] / max(stat["done"], 1)
            parts.append(
                f"{name} {stat['success']}/{stat['done']}={rate:.1f}%")
        return f"Per-{self.group_name} success rate: " + " | ".join(parts)

    def final_lines(self) -> list[str]:
        lines = []
        for name, stat in sorted(self.stats.items()):
            rate = 100.0 * stat["success"] / max(stat["done"], 1)
            lines.append(
                f"  [{name}] success rate {stat['success']}/{stat['done']} = {rate:.1f}%"
                f", crashed {stat['crashed']}")
        return lines


@runtime_checkable
class MasterBackend(Protocol):
    """Environment-specific episode identity, metadata and metrics."""

    def spec_to_dict(self, spec: object) -> dict: ...

    def spec_from_dict(self, data: dict): ...

    def episode_key(self, spec_dict: dict) -> str: ...

    def episode_label(self, spec_dict: dict) -> str: ...

    def result_metadata(self, spec_dict: dict) -> dict: ...

    def create_reporter(self) -> ResultReporter: ...


def add_common_master_args(
    parser: argparse.ArgumentParser,
    *,
    default_num_steps_wait: int,
) -> None:
    parser.add_argument("--spec-file", required=True)
    parser.add_argument("--env-port", type=int, default=5557)
    parser.add_argument("--model-port", type=int, default=5558)
    parser.add_argument("--expected-workers", type=int, default=0)
    parser.add_argument("--num-steps-wait", type=int, default=default_num_steps_wait)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--results-file", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-retry-crashed", action="store_true")


def run_master_cli(
    args: argparse.Namespace,
    *,
    backend: MasterBackend,
    protocol,
) -> None:
    """Load launcher-generated episode specs and run the shared Master."""
    setup_logging(args.log_file, append=args.resume)
    spec_data = json.loads(Path(args.spec_file).read_text(encoding="utf-8"))
    if not isinstance(spec_data, list):
        raise TypeError("--spec-file must contain a JSON list of episode specs")
    specs = [backend.spec_from_dict(item) for item in spec_data]

    if args.results_file is not None:
        results_path = Path(args.results_file)
    elif args.log_file is not None:
        results_path = Path(args.log_file).resolve().parent.parent / RESULTS_FILENAME
    else:
        results_path = Path(RESULTS_FILENAME)
    logger.info(
        "Checkpoint file: %s%s",
        results_path,
        " (existing)" if results_path.exists() else " (new)",
    )

    DistributedMaster(
        specs,
        backend=backend,
        protocol=protocol,
        env_port=args.env_port,
        model_port=args.model_port,
        expected_workers=args.expected_workers,
        num_steps_wait=args.num_steps_wait,
        results_path=results_path,
        resume=args.resume,
        retry_crashed=not args.no_retry_crashed,
    ).run()


@dataclass
class EpisodeState:
    uid: str
    spec_dict: dict
    status: str = "pending"
    worker: Optional[str] = None
    step_id: int = 0
    success: Optional[bool] = None
    num_steps: int = 0
    error: Optional[str] = None
    raw_output: object = None
    executed_steps: int = 0
    total_delay: int = 0
    num_infer: int = 0
    # Number of rounds that actually invoked the model (the model side may set
    # model_call=False in put_action to mark check-only rounds reusing a prior plan).
    num_model_calls: int = 0
    result_payload: dict | None = None
    # Early stopping (--early-stopping): consecutive rounds where model decoded
    # length is below the threshold. This counter must live in Master rather than
    # the model client: multiple client processes share the same obs queue, so
    # consecutive rounds of the same episode may be handled by different processes
    # with no per-client continuity.
    consecutive_short: int = 0


@dataclass
class MasterStats:
    total: int = 0
    done: int = 0
    crashed: int = 0
    success: int = 0


class DistributedMaster:
    """Common ROUTER/DEALER scheduler for arbitrary episode-based environments."""

    def __init__(
        self,
        episode_specs: list,
        *,
        backend: MasterBackend,
        protocol,
        env_port: int = 5557,
        model_port: int = 5558,
        expected_workers: int = 0,
        num_steps_wait: int = 0,
        results_path: Optional[Path] = None,
        resume: bool = False,
        retry_crashed: bool = True,
    ) -> None:
        self.backend = backend
        self.protocol = protocol
        self.reporter = backend.create_reporter()

        self.ctx = zmq.Context.instance()
        self.env_router = self.ctx.socket(zmq.ROUTER)
        self.env_router.bind(f"tcp://*:{env_port}")
        self.model_router = self.ctx.socket(zmq.ROUTER)
        self.model_router.bind(f"tcp://*:{model_port}")
        logger.info("Master bound env-ROUTER:%d model-ROUTER:%d", env_port, model_port)

        self.poller = zmq.Poller()
        self.poller.register(self.env_router, zmq.POLLIN)
        self.poller.register(self.model_router, zmq.POLLIN)
        self.num_steps_wait = int(num_steps_wait)
        self.expected_workers = int(expected_workers)
        self.results_path = results_path
        self.resume = bool(resume)
        self.retry_crashed = bool(retry_crashed)

        finished = load_finished_keys(results_path) if (resume and results_path) else {}
        if self.retry_crashed:
            before = len(finished)
            finished = {k: v for k, v in finished.items() if not v.get("crashed")}
            retried = before - len(finished)
            if retried:
                logger.info("Found %d crashed record(s) in checkpoint; will retry", retried)

        self.episodes: dict[str, EpisodeState] = {}
        self.pending: deque[str] = deque()
        self.skipped: dict[str, dict] = {}
        for i, spec in enumerate(episode_specs):
            uid = f"ep{i:06d}"
            spec_dict = backend.spec_to_dict(spec)
            key = backend.episode_key(spec_dict)
            if key in finished:
                self.skipped[uid] = finished[key]
                continue
            self.episodes[uid] = EpisodeState(uid=uid, spec_dict=spec_dict)
            self.pending.append(uid)

        self.ready_workers: deque[str] = deque()
        self.obs_queue: deque[str] = deque()
        self.obs_store: dict[str, object] = {}
        self.known_workers: set[str] = set()
        self.shutdown_sent: set[str] = set()
        self.stats = MasterStats(total=len(self.episodes))

        self.prior_done = 0
        self.prior_success = 0
        self.prior_crashed = 0
        for record in self.skipped.values():
            self.reporter.add(record)
            if record.get("crashed"):
                self.prior_crashed += 1
            else:
                self.prior_done += 1
                self.prior_success += int(bool(record.get("success")))
        if self.resume:
            logger.info(
                "Resuming from checkpoint: skipped %d, remaining %d",
                len(self.skipped),
                self.stats.total,
            )

        self._start_time: Optional[float] = None
        self._models_seen: set[bytes] = set()
        self._models_done_sent: set[bytes] = set()

    def _send_worker(self, worker: str, msg: dict) -> None:
        self.env_router.send_multipart([worker.encode(), self.protocol.pack(msg)])

    def _send_model(self, model: bytes, msg: dict) -> None:
        self.model_router.send_multipart([model, self.protocol.pack(msg)])

    def _dispatch(self) -> None:
        while self.ready_workers and self.pending:
            worker = self.ready_workers.popleft()
            uid = self.pending.popleft()
            ep = self.episodes[uid]
            ep.status = "assigned"
            ep.worker = worker
            self._send_worker(worker, {
                "type": self.protocol.M2W_ASSIGN,
                "uid": uid,
                "spec": ep.spec_dict,
                "num_steps_wait": self.num_steps_wait,
            })
            logger.info(
                "Dispatched %s -> worker %s (%s)",
                uid,
                worker,
                self.backend.episode_label(ep.spec_dict),
            )

    @property
    def _all_terminal(self) -> bool:
        return self.stats.done + self.stats.crashed >= self.stats.total

    @staticmethod
    def _fmt_hms(seconds: float) -> str:
        seconds = int(max(seconds, 0))
        hours, rem = divmod(seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"

    def _result_record(self, ep: EpisodeState, *, crashed: bool) -> dict:
        payload = ep.result_payload or {}
        record = {
            "key": self.backend.episode_key(ep.spec_dict),
            "uid": ep.uid,
            **self.backend.result_metadata(ep.spec_dict),
            "task_description": ep.spec_dict.get("task_description", ""),
            "success": None if crashed else ep.success,
            "num_steps": int(ep.num_steps),
            "crashed": bool(crashed),
            "num_infer": int(ep.num_infer),
            "num_model_calls": int(ep.num_model_calls),
            "total_delay": int(ep.total_delay),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        reserved = set(record)
        for key, value in payload.items():
            if key not in reserved:
                record[key] = value
        if crashed and ep.error:
            record["error"] = ep.error.splitlines()[0][:500]
        return record

    def _record_terminal(self, ep: EpisodeState, *, crashed: bool) -> None:
        record = self._result_record(ep, crashed=crashed)
        self.reporter.add(record)
        if self.results_path is not None:
            try:
                append_result(self.results_path, record)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to write checkpoint file (%s will be re-run next time)", ep.uid)
        self._log_progress(ep, crashed=crashed)

    def _log_progress(self, ep: EpisodeState, *, crashed: bool) -> None:
        finished = self.stats.done + self.stats.crashed
        label = self.backend.episode_label(ep.spec_dict)
        if crashed:
            logger.info("Crashed %s (%s)", ep.uid, label)
        else:
            early = bool((ep.result_payload or {}).get("early_stopped"))
            logger.info(
                "Finished %s (%s) success=%s steps=%d%s",
                ep.uid,
                label,
                ep.success,
                ep.num_steps,
                " (early stopped)" if early else "",
            )

        if self._start_time is not None and finished > 0:
            elapsed = time.time() - self._start_time
            remaining = self.stats.total - finished
            eta = elapsed / finished * remaining
            eta_clock = time.strftime("%H:%M:%S", time.localtime(time.time() + eta))
            timing = (
                f"elapsed {self._fmt_hms(elapsed)} | ETA {self._fmt_hms(eta)} "
                f"(~{eta_clock})"
            )
        else:
            timing = "timer not started"
        logger.info(
            "Progress %d/%d | %s | %s",
            finished,
            self.stats.total,
            timing,
            self.reporter.progress_text(),
        )

    def _handle_worker_msg(self, worker: str, msg: dict) -> None:
        p = self.protocol
        mtype = msg.get("type")
        if worker not in self.known_workers:
            self.known_workers.add(worker)
            suffix = f"/{self.expected_workers}" if self.expected_workers > 0 else ""
            logger.info(
                "Env worker connected: %s (%d%s connected)",
                worker,
                len(self.known_workers),
                suffix,
            )

        if mtype == p.W2M_READY:
            if worker not in self.ready_workers:
                self.ready_workers.append(worker)
            return

        if mtype == p.W2M_EPISODE_READY:
            uid = msg["uid"]
            ep = self.episodes.get(uid)
            if ep is None:
                return
            ep.status = "awaiting_action"
            ep.step_id = 0
            ep.executed_steps = 0
            ep.raw_output = None
            ep.consecutive_short = 0
            if msg.get("task_description"):
                ep.spec_dict["task_description"] = msg["task_description"]
            self.obs_store[uid] = msg["obs"]
            self.obs_queue.append(uid)
            return

        if mtype == p.W2M_STEP_RESULT:
            uid = msg["uid"]
            ep = self.episodes.get(uid)
            if ep is None:
                return
            ep.status = "awaiting_action"
            ep.step_id += 1
            ep.executed_steps = int(msg.get("executed_steps", 0))
            if not bool(msg.get("rtc_prefix_valid", True)):
                # The short-chunk branch executes zero-action waits after the
                # observation instead of a prefix of the current model output.
                # Do not condition RTC on this round's raw output next round.
                ep.raw_output = None
            self.obs_store[uid] = msg["obs"]
            self.obs_queue.append(uid)
            return

        if mtype == p.W2M_EPISODE_DONE:
            uid = msg["uid"]
            ep = self.episodes.get(uid)
            if ep is None or ep.status in ("done", "crashed"):
                return
            ep.status = "done"
            payload = dict(msg.get("result", {}))
            payload.update({
                key: value
                for key, value in msg.items()
                if key not in {"type", "uid", "worker", "num_steps", "result"}
            })
            ep.result_payload = payload
            ep.success = (
                bool(payload["success"]) if payload.get("success") is not None else None)
            ep.num_steps = int(msg.get("num_steps", 0))
            self.stats.done += 1
            self.stats.success += int(bool(ep.success))
            self.obs_store.pop(uid, None)
            ep.raw_output = None
            self._record_terminal(ep, crashed=False)
            return

        if mtype == p.W2M_ERROR:
            uid = msg.get("uid")
            ep = self.episodes.get(uid) if uid else None
            if ep is None or ep.status in ("done", "crashed"):
                return
            ep.status = "crashed"
            ep.error = msg.get("msg", "")
            self.stats.crashed += 1
            self.obs_store.pop(ep.uid, None)
            ep.raw_output = None
            self._record_terminal(ep, crashed=True)
            if ep.error:
                logger.warning("Crash details for %s: %s", uid, ep.error.splitlines()[0])
            return

        logger.warning("Unknown worker message: %s", mtype)

    def _handle_model_msg(self, model: bytes, msg: dict) -> None:
        p = self.protocol
        mtype = msg.get("type")
        if model not in self._models_seen:
            self._models_seen.add(model)
            logger.info(
                "Model connected: %s (%d model(s) total)",
                model.hex()[:12],
                len(self._models_seen),
            )

        if mtype == p.P2M_GET_OBS:
            if self._all_terminal:
                self._send_model(model, {"type": p.M2P_ALL_DONE})
                self._models_done_sent.add(model)
                return
            if not self.obs_queue:
                self._send_model(model, {"type": p.M2P_NO_OBS})
                return
            uid = self.obs_queue.popleft()
            ep = self.episodes.get(uid)
            if ep is None or ep.status != "awaiting_action":
                self._send_model(model, {"type": p.M2P_NO_OBS})
                return
            ep.status = "executing"
            if self._start_time is None:
                self._start_time = time.time()
                logger.info(
                    "First observation sent to model; timer started. Evaluating %d episode(s).",
                    self.stats.total,
                )
            self._send_model(model, {
                "type": p.M2P_OBS,
                "uid": uid,
                "spec": ep.spec_dict,
                "step_id": ep.step_id,
                "obs": self.obs_store[uid],
                "raw_output": ep.raw_output,
                "executed_steps": ep.executed_steps,
            })
            return

        if mtype == p.P2M_PUT_ACTION:
            uid = msg["uid"]
            ep = self.episodes.get(uid)
            self._send_model(model, {"type": p.M2P_ACK, "uid": uid})
            if ep is None or ep.status in ("done", "crashed") or ep.worker is None:
                return
            ep.raw_output = msg.get("raw_output")
            delay = max(int(msg.get("delay", 0)), 0)
            max_delay = max(int(msg.get("max_delay", delay)), delay)
            ep.total_delay += delay
            ep.num_infer += 1
            ep.num_model_calls += int(bool(msg.get("model_call", True)))
            # Early stopping: accumulate consecutive short-round count here.
            # Any non-short round resets the counter, so the criterion is
            # consecutive rather than cumulative. When the worker receives
            # early_stop_ready, it marks the episode as failed if the environment
            # has still not succeeded after executing this round -- success must
            # be checked after action execution, so only the worker can decide.
            early_stopping = bool(msg.get("early_stopping", False))
            if early_stopping:
                if bool(msg.get("short_round", False)):
                    ep.consecutive_short += 1
                else:
                    ep.consecutive_short = 0
            else:
                ep.consecutive_short = 0
            step_msg = {
                "type": p.M2W_STEP,
                "uid": uid,
                "action": msg["action"],
                "delay": delay,
                "max_delay": max_delay,
                "raw_action_length": max(int(msg.get("raw_action_length", len(msg["action"]))), 0),
                "async_mode": bool(msg.get("async_mode", delay > 0)),
                "early_stop_ready": bool(early_stopping and ep.consecutive_short >= 2),
            }
            if msg.get("exec_steps") is not None:
                step_msg["exec_steps"] = max(int(msg["exec_steps"]), 1)
            self._send_worker(ep.worker, step_msg)
            return

        logger.warning("Unknown model message: %s", mtype)

    def _notify_models_done(self) -> None:
        if not self._all_terminal:
            return
        for model in self._models_seen - self._models_done_sent:
            self._send_model(model, {"type": self.protocol.M2P_ALL_DONE})
            self._models_done_sent.add(model)

    def _maybe_shutdown_workers(self) -> None:
        if not self._all_terminal:
            return
        while self.ready_workers:
            worker = self.ready_workers.popleft()
            if worker not in self.shutdown_sent:
                self._send_worker(worker, {"type": self.protocol.M2W_SHUTDOWN})
                self.shutdown_sent.add(worker)

    def _shutdown_complete(self) -> bool:
        if not self._all_terminal:
            return False
        if self.expected_workers > 0:
            return len(self.shutdown_sent) >= self.expected_workers
        return bool(self.known_workers) and self.shutdown_sent >= self.known_workers

    def run(self) -> None:
        if self.stats.total == 0 and self.expected_workers <= 0:
            logger.info("No episodes remaining (all completed in checkpoint); exiting.")
            self._report()
            self.env_router.close(linger=0)
            self.model_router.close(linger=0)
            return
        logger.info("Starting evaluation of %d episode(s).", self.stats.total)
        while True:
            self._dispatch()
            self._notify_models_done()
            self._maybe_shutdown_workers()
            if self._shutdown_complete():
                break
            events = dict(self.poller.poll(timeout=200))
            if self.env_router in events:
                worker_id, data = self.env_router.recv_multipart()
                self._handle_worker_msg(worker_id.decode(), self.protocol.unpack(data))
            if self.model_router in events:
                model_id, data = self.model_router.recv_multipart()
                self._handle_model_msg(model_id, self.protocol.unpack(data))
        self._report()
        self.env_router.close(linger=0)
        self.model_router.close(linger=0)

    def _report(self) -> None:
        crashed = [ep for ep in self.episodes.values() if ep.status == "crashed"]
        unfinished = [
            (ep.uid, ep.status)
            for ep in self.episodes.values()
            if ep.status not in ("done", "crashed")
        ]
        total_time = time.time() - self._start_time if self._start_time is not None else 0.0
        logger.info("=" * 60)
        logger.info(
            "Run finished: success %d / done %d / crashed %d / total %d "
            "(run success rate %.1f%%) | elapsed %s",
            self.stats.success,
            self.stats.done,
            self.stats.crashed,
            self.stats.total,
            100.0 * self.stats.success / max(self.stats.done, 1),
            self._fmt_hms(total_time),
        )
        if self.skipped:
            all_done = self.prior_done + self.stats.done
            all_success = self.prior_success + self.stats.success
            all_crashed = self.prior_crashed + self.stats.crashed
            logger.info(
                "Cumulative (including %d prior): success %d / done %d / crashed %d "
                "(cumulative success rate %.1f%%)",
                len(self.skipped),
                all_success,
                all_done,
                all_crashed,
                100.0 * all_success / max(all_done, 1),
            )
        for line in self.reporter.final_lines():
            logger.info("%s", line)
        num_infer = sum(ep.num_infer for ep in self.episodes.values())
        total_delay = sum(ep.total_delay for ep in self.episodes.values())
        if num_infer > 0:
            logger.info(
                "Inferences %d | total delay %d step(s) | avg delay %.2f step/call",
                num_infer,
                total_delay,
                total_delay / num_infer,
            )
        if crashed:
            logger.warning("Crashed episodes (%d):", len(crashed))
            for ep in crashed:
                logger.warning(
                    "  %s: %s", ep.uid, self.backend.episode_label(ep.spec_dict))
        if unfinished:
            logger.warning("Unfinished episodes: %s", unfinished)


__all__ = [
    "BinarySuccessReporter",
    "DistributedMaster",
    "EpisodeState",
    "MasterBackend",
    "MasterStats",
    "RESULTS_FILENAME",
    "ResultReporter",
    "add_common_master_args",
    "append_result",
    "load_finished_keys",
    "run_master_cli",
    "setup_logging",
]
