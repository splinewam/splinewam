"""Environment-independent worker state machine and asynchronous action timeline."""

from __future__ import annotations

import argparse
import logging
import os
import socket as pysocket
import traceback
import uuid

import numpy as np
import zmq

logger = logging.getLogger("env_worker")


class DistributedEnvWorker:
    """Common worker for environments implementing reset/get_obs/step_chunk/check_success."""

    def __init__(
        self,
        master_addr: str,
        master_env_port: int,
        *,
        backend,
        protocol,
        identity: str | None = None,
        save_video_dir: str | None = None,
        save_chunk_dir: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.backend = backend
        self.protocol = protocol
        self.identity = identity or (
            f"{pysocket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}")
        self.save_video_dir = save_video_dir
        self.save_chunk_dir = save_chunk_dir
        self.seed = seed

        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.IDENTITY, self.identity.encode())
        self.sock.connect(f"tcp://{master_addr}:{master_env_port}")
        logger.info(
            "[%s] Connected to Master env-ROUTER tcp://%s:%d",
            self.identity,
            master_addr,
            master_env_port,
        )

        self._env = None
        self._cur_uid: str | None = None
        self._total_steps = 0
        self._delay_prev = 0

    def collect_episode_result(self) -> dict:
        """Return environment-specific terminal metrics.

        Environments may implement ``get_episode_result()`` to return scores or subtask fields.
        Boolean environments fall back to ``check_success()``.
        """
        result_fn = getattr(self._env, "get_episode_result", None)
        if callable(result_fn):
            result = result_fn()
            if not isinstance(result, dict):
                raise TypeError("get_episode_result() must return a dict")
            return result
        return {"success": bool(self._env.check_success())}

    def _episode_result_and_success(self) -> tuple[dict, bool]:
        """Fetch terminal metrics and success status once using the same semantics as ``collect_episode_result``.

        Early stopping must check success before deciding whether to terminate,
        and termination reports the same metrics. Custom ``get_episode_result()``
        implementations may be expensive or have side effects, so query once and
        reuse. If the boolean ``success`` key is absent (e.g., score-only
        environments), treat it as not succeeded so early stopping still takes
        effect rather than silently doing nothing.
        """
        result = self.collect_episode_result()
        return result, bool(result.get("success", False))

    def _send(self, msg: dict) -> None:
        msg.setdefault("worker", self.identity)
        self.sock.send(self.protocol.pack(msg))

    def _close_env(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:  # noqa: BLE001
                logger.exception("[%s] Error closing env", self.identity)
            self._env = None
        self._cur_uid = None
        self._total_steps = 0
        self._delay_prev = 0

    def _handle_assign(self, msg: dict) -> None:
        uid = msg["uid"]
        spec = self.backend.spec_from_dict(msg["spec"])
        self._cur_uid = uid
        self._total_steps = 0
        self._delay_prev = 0
        try:
            self._env = self.backend.create_env(
                spec,
                seed=self.seed,
                save_video_dir=self.save_video_dir,
                save_chunk_dir=self.save_chunk_dir,
            )
            obs = self._env.reset(num_steps_wait=int(msg.get("num_steps_wait", 0)))
            ready = {
                "type": self.protocol.W2M_EPISODE_READY,
                "uid": uid,
                "obs": obs,
            }
            task_description = getattr(self._env, "task_description", None)
            if task_description:
                ready["task_description"] = task_description
            self._send(ready)
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] Failed to assign %s", self.identity, uid)
            self._close_env()
            self._send({
                "type": self.protocol.W2M_ERROR,
                "uid": uid,
                "msg": f"{exc}\n{traceback.format_exc()}",
            })
            self._send({"type": self.protocol.W2M_READY})

    @staticmethod
    def _available(seq: np.ndarray, start: int, n: int) -> np.ndarray:
        """Return only actions that exist in ``seq``; never repeat an action."""
        if n <= 0:
            return seq[:0]
        if start < 0:
            start = 0
        if start >= len(seq):
            return seq[:0]
        return np.asarray(seq[start:start + n], dtype=np.float32)

    def _step_chunk_without_recording(self, actions):
        """Execute a segment of actions without recording pre/post async halves as separate chunks.

        Newer environments support the ``record_chunk`` flag; keep a keyword-free
        fallback call for custom environments on the older interface so the
        worker execution protocol remains backward-compatible.
        """
        if callable(getattr(self._env, "record_action_chunk", None)):
            return self._env.step_chunk(actions, record_chunk=False)
        return self._env.step_chunk(actions)

    def _handle_step(self, msg: dict) -> None:
        uid = msg["uid"]
        if self._env is None or uid != self._cur_uid:
            logger.warning(
                "[%s] Received stale/mismatched step uid=%s (current %s); ignoring",
                self.identity,
                uid,
                self._cur_uid,
            )
            return
        try:
            chunk = np.asarray(msg["action"], dtype=np.float32)
            if chunk.ndim == 1:
                chunk = chunk[None, :]
            if chunk.ndim != 2:
                raise ValueError(f"action chunk must be a 2D array, got {chunk.shape}")
            delay = max(int(msg.get("delay", 0)), 0)
            max_delay = max(int(msg.get("max_delay", delay)), delay)
            action_dim = int(chunk.shape[1])
            skip = int(self._delay_prev)
            exec_steps = int(msg.get("exec_steps", 0)) or max(len(chunk) - delay, 1)
            exec_steps = max(exec_steps, 1)
            async_mode = bool(msg.get("async_mode", False) or delay > 0 or skip > 0)

            rtc_prefix_valid = True
            short_async_chunk = False
            if async_mode:
                # The first ``skip`` steps of the current chunk were already
                # executed during the previous inference round. Only when the
                # remaining length strictly exceeds ``max_delay`` can we keep a
                # full RTC prefix after the observation boundary.
                if len(chunk) > skip + max_delay:
                    boundary = max(skip, min(exec_steps, len(chunk) - max_delay))
                    pre = self._available(chunk, skip, boundary - skip)
                else:
                    # When actions run short, consume all unexecuted real actions
                    # and capture the observation at their end. Only zero actions
                    # run during this round's inference, so the next chunk needs
                    # no skip.
                    short_async_chunk = True
                    rtc_prefix_valid = False
                    boundary = max(skip, len(chunk))
                    pre = self._available(chunk, skip, max(len(chunk) - skip, 0))
                    logger.warning(
                        "[%s] %s: chunk=%d <= previous_delay=%d + max_delay=%d; "
                        "disabling RTC for this round, consuming remaining actions "
                        "and waiting with %d zero-action step(s)",
                        self.identity, uid, len(chunk), skip, max_delay, delay)
            else:
                # Synchronous execution must never request more steps than the
                # model actually returned, even for old clients without the new
                # capped exec_steps field.
                boundary = min(exec_steps, len(chunk))
                pre = self._available(chunk, 0, boundary)

            if len(pre) == 0:
                logger.warning(
                    "[%s] %s: no executable actions before observation boundary "
                    "(chunk=%d, skip=%d, boundary=%d)",
                    self.identity,
                    uid,
                    len(chunk),
                    skip,
                    boundary,
                )
            _, done, info = self._step_chunk_without_recording(pre)
            executed_to_obs = int(info["num_executed"])
            reached_max = bool(info["reached_max_steps"])
            obs = self._env.get_obs()
            executed = executed_to_obs

            if not done and not reached_max and delay > 0:
                if short_async_chunk:
                    post = np.zeros((delay, action_dim), dtype=np.float32)
                else:
                    post = self._available(chunk, boundary, delay)
                    if len(post) != delay:
                        raise RuntimeError(
                            "Async RTC branch did not preserve enough actions: "
                            f"chunk={len(chunk)}, boundary={boundary}, "
                            f"delay={delay}, max_delay={max_delay}")
                _, done, info = self._step_chunk_without_recording(post)
                executed += int(info["num_executed"])
                reached_max = bool(info["reached_max_steps"])

            # Early stopping (--early-stopping): Master counted two consecutive
            # rounds whose model decoded length fell below the threshold. If the
            # environment has still not succeeded after executing this round,
            # fail the episode. The check must happen after action execution
            # because these two rounds may finish the task.
            early_stopped = False
            early_result: dict | None = None
            if (not bool(done) and not reached_max
                    and bool(msg.get("early_stop_ready", False))):
                early_result, succeeded = self._episode_result_and_success()
                if succeeded:
                    # These short rounds actually completed the task (the env's
                    # done signal may lag by one frame): finish normally as a
                    # success instead of an early-stop failure.
                    done = True
                else:
                    early_stopped = True
                    logger.info(
                        "[%s] %s: two consecutive rounds had insufficient model "
                        "decoded length without success; early-stopping as failure "
                        "(%d steps executed)",
                        self.identity, uid, self._total_steps + executed)

            record_chunk = getattr(self._env, "record_action_chunk", None)
            if callable(record_chunk):
                # Persist the delay together with the complete logical chunk.  The
                # environment stores ``executed + delay`` as the chunk column so
                # subtracting the delay column reconstructs physical steps.
                record_chunk(
                    executed,
                    delay=delay,
                    raw_action_length=max(int(msg.get("raw_action_length", len(chunk))), 0),
                )
            self._total_steps += executed
            self._delay_prev = delay if rtc_prefix_valid else 0
            if bool(done) or reached_max or early_stopped:
                # Reuse the terminal metrics already fetched by the early-stop branch.
                result = (early_result if early_result is not None
                          else self.collect_episode_result())
                self._send({
                    "type": self.protocol.W2M_EPISODE_DONE,
                    "uid": uid,
                    "num_steps": self._total_steps,
                    "result": result,
                    # Allows result records to distinguish max_steps timeout from early stopping.
                    "early_stopped": bool(early_stopped),
                })
                self._close_env()
                self._send({"type": self.protocol.W2M_READY})
            else:
                self._send({
                    "type": self.protocol.W2M_STEP_RESULT,
                    "uid": uid,
                    "obs": obs,
                    "done": False,
                    "executed_steps": int(skip + executed_to_obs),
                    "delay": delay,
                    "rtc_prefix_valid": rtc_prefix_valid,
                })
        except Exception as exc:  # noqa: BLE001
            logger.exception("[%s] Failed to step %s", self.identity, uid)
            self._close_env()
            self._send({
                "type": self.protocol.W2M_ERROR,
                "uid": uid,
                "msg": f"{exc}\n{traceback.format_exc()}",
            })
            self._send({"type": self.protocol.W2M_READY})

    def run(self) -> None:
        self._send({"type": self.protocol.W2M_READY})
        while True:
            msg = self.protocol.unpack(self.sock.recv())
            mtype = msg.get("type")
            if mtype == self.protocol.M2W_ASSIGN:
                self._handle_assign(msg)
            elif mtype == self.protocol.M2W_STEP:
                self._handle_step(msg)
            elif mtype == self.protocol.M2W_SHUTDOWN:
                logger.info("[%s] Received shutdown; exiting.", self.identity)
                self._close_env()
                break
            else:
                logger.warning("[%s] Unknown message type: %s", self.identity, mtype)
        self.sock.close(linger=0)


def add_common_worker_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    parser.add_argument(
        "--master-env-port",
        type=int,
        default=int(os.environ.get("MASTER_ENV_PORT", "5557")),
    )
    parser.add_argument("--identity", default=None)
    parser.add_argument("--save-video-dir", default=None)
    parser.add_argument("--save-chunk-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)


def run_worker_cli(args: argparse.Namespace, *, backend, protocol) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    DistributedEnvWorker(
        master_addr=args.master_addr,
        master_env_port=args.master_env_port,
        backend=backend,
        protocol=protocol,
        identity=args.identity,
        save_video_dir=args.save_video_dir,
        save_chunk_dir=args.save_chunk_dir,
        seed=args.seed,
    ).run()


__all__ = ["DistributedEnvWorker", "add_common_worker_args", "run_worker_cli"]
