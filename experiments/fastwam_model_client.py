"""FastWAM model client for distributed evaluation Masters (LIBERO / LIBERO-plus / RoboCasa).

The client supports configurable inference delay so RTC operates on realistic
overlap; setting ``--min-delay 0 --max-delay 0`` runs synchronous evaluation.
Timeline of one interaction round (``exec_steps=16``, current ``delay=3``,
previous ``delay_prev=2``):

```
Receive chunk_A (computed from previous observation time)
  A[0..1] already elapsed -> worker skip = delay_prev = 2
  Execute A[2..15]        <- only exec_steps - skip = 14 steps to reach next obs
  [Capture obs] -> client inference (sampled delay=3)
  Execute A[16..18]       <- 3 steps; robot keeps moving during inference
```

Asynchronous mode reserves ``max_delay`` real actions after the observation
boundary for the next round, shortening the observation boundary first if space
is tight. If fewer than ``max_delay`` real actions remain after skipping the
prefix already executed in the previous round, the worker consumes the remaining
real actions, captures an observation at the end, disables RTC for this round,
and waits out inference latency with zero actions. The next round starts from
step 0 of the new chunk. Synchronous mode only executes actions actually
returned by the model. No mode ever repeats the final action.

## RTC guidance span (standard action / SplineWAM JP-RTC)

- **Standard action**: first 4 steps hard + next 4 steps soft (8 action steps guided).
- **SplineWAM (cubic B-spline)**: enabling ``--rtc`` defaults to **JP-RTC**
  (minimum-norm Gauss-Newton guidance in raw action space), applying continuity
  constraints directly to the first ``n_hard`` + ``n_soft`` decoded action steps
  and pulling them back to spline parameter space via the decoder Jacobian.

## State lives on the client, not the server

Cross-round state (previous raw model output used as the RTC prefix source)
round-trips via the ``raw_output`` field: the client attaches it to
``put_action``, and the master stores it by uid and echoes it verbatim with the
next observation for the same uid without inspecting its contents. This keeps
state intact even when multiple client processes share the observation queue.

Reused building blocks:
- FastWAMInference: loads config/weights/stats and outputs denormalized raw
  actions plus normalized raw model outputs.
- ``libero_fastwam_adapter`` / ``libero_plus_fastwam_adapter`` /
  ``robocasa_fastwam_adapter``: environment-specific obs/action adapters.
- ``simulation/common/protocol.py``: shared simulation communication protocol.

This file depends on FastWAM and belongs to the model side. It can run in a
different conda environment from env workers (e.g., the fastwam environment).

Supports two action modes:
- Standard mode (use_bspline_action=false): model directly regresses a [T, 7]
  action chunk.
- B-spline mode (use_bspline_action=true): model regresses a cubic B-spline
  control-point window decoded via bsp_helpers into an [M, 7] action sequence.
  Synchronous mode only executes available actions; asynchronous mode reserves
  real actions for JP-RTC first, and disables RTC with zero-action waiting on
  short chunks. No path ever repeats the final action.

## Execution policy (steps between observations)

``exec_steps`` does not need to be constant -- it is sent to the master with
every ``put_action``, and the worker executes the received value directly
(``simulation/common/worker.py``). The fixed policy works for both standard
actions and bsp3; the two dynamic policies apply only to bsp3. The three
policies are mutually exclusive:

| Policy | Flag | Interval per round |
| --- | --- | --- |
| Fixed (default) | `--exec-steps N` | Sync: at most `N`; async: desired boundary `N`, shortened if needed to reserve `max_delay` |
| Window prefix (bsp3 only) | `--exec-bsp-steps N` | Decoded action steps M' from the **first N rows** of the window |
| Decoded ratio (bsp3 only) | `--exec-bsp-ratio R` | Full window decodes to M steps; take `min(M, max(ceil(M*R), min_steps))` |

The latter two are only valid for `action_representation=bsp3`; passing them
with standard actions raises an error.

`--exec-bsp-steps` supersedes the legacy `--replan-bsp-steps`: the decoded
length of the window prefix directly sets the desired execution boundary; async
mode still reserves `max_delay` real actions after the observation boundary.
No mode ever pads with the final action.

## Early stopping (--early-stopping)

Requires `--exec-bsp-min-steps N` (N>0): if the **full-window decoded length**
`M < N` (before applying ratio/prefix adjustments) for two consecutive rounds
and the environment still does not report success after executing both rounds,
the episode is marked failed and terminated early. The threshold uses `M` rather
than the adjusted execution step count -- the latter is always raised to at
least `min_steps`, which would make the check always false.

Responsibilities are split by data ownership: the client knows `M` and only
flags whether the current round is short; the consecutive counter lives in the
master's `EpisodeState` (multiple clients share the obs queue, so adjacent
rounds of the same episode may land on different processes); success checking
and termination live on the worker (success can only be checked after execution).

"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import functools
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import zmq
from omegaconf import OmegaConf

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
sys.path.insert(0, str(_THIS_DIR))

from fastwam_inference import FastWAMInference  # noqa: E402
from fastwam.utils.bsp_helpers import (  # noqa: E402
    DEFAULT_DEGREE,
    decode_action_bsp_legacy_window,
    min_decodable_rows,
)
from fastwam.utils.rtc import RTCConfig  # noqa: E402

logger = logging.getLogger("fastwam_model_client")


def load_evaluation_cfg(path: str) -> dict:
    """Load evaluation parameters required by the model client."""
    cfg = OmegaConf.load(path)
    raw = cfg.get("EVALUATION", {})

    def _safe(key, default=None):
        try:
            return OmegaConf.select(raw, key, throw_on_resolution_failure=False)
        except Exception:  # noqa: BLE001
            return default

    return {
        "binarize_gripper": bool(_safe("binarize_gripper", True)),
        "num_inference_steps": _safe("num_inference_steps", None),
        "text_cfg_scale": float(_safe("text_cfg_scale", 1.0) or 1.0),
        "negative_prompt": str(_safe("negative_prompt", "") or ""),
        "sigma_shift": _safe("sigma_shift", None),
        "action_horizon": _safe("action_horizon", None),
        "rand_device": str(_safe("rand_device", "cpu") or "cpu"),
        "tiled": bool(_safe("tiled", False)),
    }


def load_environment_modules(env_name: str):
    """Load environment-specific protocol and adapter without mixing translation logic into the generic client."""
    env_key = str(env_name).strip().lower().replace("-", "_")
    adapter_name = f"{env_key}_fastwam_adapter"
    adapter_dir = _THIS_DIR / env_key
    protocol_path = _REPO_ROOT / "simulation" / "common" / "protocol.py"
    if str(adapter_dir) not in sys.path:
        sys.path.insert(0, str(adapter_dir))
    adapter = importlib.import_module(adapter_name)

    spec = importlib.util.spec_from_file_location(
        "fastwam_simulation_protocol", protocol_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load {protocol_path}")
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    return protocol, adapter


class FastWAMModelClient:
    def __init__(
        self,
        engine: FastWAMInference,
        eval_cfg: dict,
        *,
        protocol,
        obs_to_model_input,
        model_action_to_env,
        master_addr: str,
        model_port: int,
        camera_order: tuple[str, ...],
        seed: int = 0,
        poll_interval: float = 0.05,
        exec_bsp_steps: int | None = None,
        exec_bsp_ratio: float | None = None,
        exec_bsp_min_steps: int = 0,
        early_stopping: bool = False,
        rtc_config: RTCConfig | None = None,
        exec_steps: int = 16,
        min_delay: int = 2,
        max_delay: int = 4,
        addr_file: str | None = None,
        recv_timeout_ms: int = 30000,
        max_silence_s: float = 0.0,
    ) -> None:
        self.engine = engine
        self.protocol = protocol
        self.obs_to_model_input = obs_to_model_input
        self.model_action_to_env = model_action_to_env
        self.camera_order = camera_order
        self.poll_interval = poll_interval

        # Async parameters: observation interval and simulated inference delay (virtual clock, in timesteps)
        self.exec_steps = int(exec_steps)
        self.min_delay = int(min_delay)
        self.max_delay = int(max_delay)
        if self.exec_steps < 1:
            raise ValueError(f"exec_steps must be >= 1, got {self.exec_steps}")
        if self.min_delay < 0 or self.max_delay < self.min_delay:
            raise ValueError(
                f"Expected 0 <= min_delay <= max_delay, got [{self.min_delay}, {self.max_delay}]")
        self._delay_rng = np.random.default_rng(seed)
        # max_delay > 0 denotes the asynchronous timeline.  The distinction is
        # needed for fixed execution: synchronous runs may shorten exec_steps to
        # the decoded action length, while asynchronous runs keep their temporal
        # horizon and let the worker represent missing time with zero actions.
        self.async_mode = self.max_delay > 0

        # RTC: state is not stored in a local dict; it round-trips via raw_output through master (see module docstring).
        self.engine.configure_rtc(rtc_config)

        # ---- Execution policy: fixed applies to all action representations; dynamic applies only to bsp3 ----
        # Mutually exclusive and meaningful only in bsp3 mode; when either is set,
        # the observation interval is derived from decoded output instead of fixed exec_steps.
        self.exec_bsp_steps = None if exec_bsp_steps is None else int(exec_bsp_steps)
        self.exec_bsp_ratio = None if exec_bsp_ratio is None else float(exec_bsp_ratio)
        self.exec_bsp_min_steps = int(exec_bsp_min_steps)
        if self.exec_bsp_steps is not None and self.exec_bsp_ratio is not None:
            raise ValueError("--exec-bsp-steps and --exec-bsp-ratio are mutually exclusive; specify at most one")
        # A degree-k window needs at least 2(k+1) rows for its valid domain to pass the observation time (8 for cubic).
        self.bspline_degree = int(getattr(engine, "bspline_degree", DEFAULT_DEGREE))
        _min_rows = min_decodable_rows(self.bspline_degree)
        if self.exec_bsp_steps is not None and self.exec_bsp_steps < _min_rows:
            raise ValueError(
                f"exec_bsp_steps must be >= {_min_rows} (a degree={self.bspline_degree} window "
                f"requires at least 2*(degree+1) rows to decode), got {self.exec_bsp_steps}")
        if self.exec_bsp_ratio is not None and not 0.0 < self.exec_bsp_ratio <= 1.0:
            raise ValueError(
                f"exec_bsp_ratio must be in (0, 1], got {self.exec_bsp_ratio}")
        if self.exec_bsp_min_steps < 0:
            raise ValueError(
                f"exec_bsp_min_steps must be non-negative, got {self.exec_bsp_min_steps}")
        self.dynamic_exec = (self.exec_bsp_steps is not None
                             or self.exec_bsp_ratio is not None)

        # exec_bsp_min_steps behaves differently across the three policies (always capped at full-window decoded length M, no padding):
        #   --exec-bsp-ratio R: execute min(M, max(ceil(M*R), N)) steps; lower bound raises executed steps directly.
        #   --exec-bsp-steps K: if the first K rows decode to fewer than N steps, fall back to full-window
        #     decoding and take the first N steps (see _predict_chunk). Early knots can cluster tightly,
        #     making the first K rows yield only 2-3 steps; pulling from the full-window spline stays closer
        #     to model intent than repeating the final action.
        #   --exec-steps S: leaves execution steps unchanged (S is fixed and already clamped to M in sync mode),
        #     used solely as the short-round threshold for early stopping.
        self.early_stopping = bool(early_stopping)
        if self.early_stopping and self.exec_bsp_min_steps <= 0:
            raise ValueError(
                "--early-stopping requires --exec-bsp-min-steps > 0, otherwise the short-round threshold can never trigger")

        # Early stopping: two consecutive rounds with full-window decoded length < exec_bsp_min_steps
        # without environment success mark the episode failed. The client only flags whether each round
        # is short; consecutive counting and termination happen on master/worker because multiple client
        # processes share the obs queue and adjacent rounds of an episode may hit different processes
        # (see the exception note under "State lives on the client, not the server" in the module docstring).
        # All three policies share the same short-round criterion (full-window decoded length < N) for comparability.

        self.binarize_gripper = bool(eval_cfg["binarize_gripper"])
        self.use_bspline_action = bool(getattr(engine, "use_bspline_action", False))
        bsp_key = str(getattr(engine, "bspline_action_key", "action_bsp"))
        self._decode_bsp = functools.partial(
            decode_action_bsp_legacy_window, degree=DEFAULT_DEGREE)
        if self.use_bspline_action:
            logger.info("B-spline decoding: cubic (degree=3) key=%s", bsp_key)
        if self.dynamic_exec and not self.use_bspline_action:
            raise ValueError(
                "--exec-bsp-steps / --exec-bsp-ratio are only supported for B-spline models "
                "(action_representation=bsp3); use --exec-steps for standard actions")

        # Inference hyperparameters (from EVALUATION; None entries fall back to config defaults in FastWAMInference)
        self.infer_kwargs = dict(
            num_inference_steps=(
                None if eval_cfg["num_inference_steps"] is None
                else int(eval_cfg["num_inference_steps"])
            ),
            text_cfg_scale=float(eval_cfg["text_cfg_scale"]),
            negative_prompt=str(eval_cfg["negative_prompt"]),
            sigma_shift=eval_cfg["sigma_shift"],
            rand_device=str(eval_cfg["rand_device"]),
            tiled=bool(eval_cfg["tiled"]),
            seed=seed,
        )
        if eval_cfg["action_horizon"] is not None:
            self.infer_kwargs["action_horizon"] = int(eval_cfg["action_horizon"])
        # The RTC prefix row count must match the denoising tensor row count.
        # EVALUATION may override action_horizon, so record the effective value
        # rather than letting build_rtc_prefix guess the config default.
        self._rtc_rows = int(self.infer_kwargs.get(
            "action_horizon", engine.default_action_horizon))

        self.ctx = zmq.Context.instance()
        self.model_port = int(model_port)
        # The peer address may change mid-evaluation (e.g., sim pod preempted and
        # restarted with a new IP), so resolve it dynamically via _resolve_addr
        # on every reconnect rather than fixing it once.
        self.addr_file = addr_file
        self.master_addr = str(master_addr)
        self.recv_timeout_ms = int(recv_timeout_ms)
        self.max_silence_s = float(max_silence_s)
        self.sock: Optional[zmq.Socket] = None
        self._cur_endpoint: Optional[str] = None
        self._reconnects = 0
        logger.info("Model ready; connecting to Master model-ROUTER ...")
        self._connect(self._resolve_addr())

    # ------------------------------------------------------------------
    # Connection management: peer IP may change mid-run
    # ------------------------------------------------------------------
    def _resolve_addr(self) -> str:
        """Resolve the current peer address to connect to.

        ``--master-addr-file`` takes precedence: the simulation side writes its
        own IP to this shared file on every (re)start, and the client re-reads
        it on every reconnect so peer IP changes require no job restart. Falls
        back to ``--master-addr`` if the file is absent or empty (e.g., before
        first write at startup).
        """
        if self.addr_file is not None:
            try:
                txt = Path(self.addr_file).read_text(encoding="utf-8").strip()
                if txt:
                    # Accept both "ip" and "ip:port" formats
                    return txt.split(":")[0].strip()
            except FileNotFoundError:
                pass
            except OSError as e:  # noqa: BLE001 -- transient shared-FS errors shouldn't crash eval
                logger.warning("Failed to read --master-addr-file (%s); falling back to %s",
                               e, self.master_addr)
        return self.master_addr

    def _connect(self, addr: str) -> None:
        """Create/recreate DEALER socket and connect to ``addr``.

        On reconnect we discard and recreate the socket instead of reusing +
        disconnecting: a DEALER may still buffer unsent requests or unread
        responses for a dead master (whose uids are now invalid), which would
        desync the new connection. ``linger=0`` ensures close never blocks on
        unsent messages.
        """
        endpoint = f"tcp://{addr}:{self.model_port}"
        if self.sock is not None:
            try:
                self.sock.close(linger=0)
            except Exception:  # noqa: BLE001
                pass
        self.sock = self.ctx.socket(zmq.DEALER)
        # Receive with timeout: if the peer process dies while TCP stays "open",
        # an infinite recv would hang and waste GPU allocation. Timeout is the
        # only reliable liveness signal because the socket layer cannot tell
        # whether the peer process is alive.
        self.sock.setsockopt(zmq.RCVTIMEO, self.recv_timeout_ms)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(endpoint)
        self._cur_endpoint = endpoint
        logger.info("Connected to Master model-ROUTER %s", endpoint)

    # Note: an earlier version skipped socket recreation when the address was
    # unchanged and relied on ZMQ auto-reconnect. While functionally viable
    # (ZMQ connect sockets do auto-reconnect), it leaves request-response
    # misalignment: a timed-out request's reply may still arrive later, causing
    # every subsequent round to receive the previous round's reply. We therefore
    # always recreate the socket after a timeout -- one TCP handshake guarantees
    # a clean request stream.

    @property
    def min_chunk_len(self) -> int:
        """Action length required without shortening the fixed observation boundary.

        The worker aims to capture an observation at ``exec_steps`` and reserve
        ``max_delay`` real actions after it. Shorter chunks preserve the tail
        first by shrinking the observation boundary to ``len(chunk) - max_delay``.
        If remaining real actions are still insufficient for that tail, RTC is
        disabled for the round, the observation is captured at the end of the
        actions, and zero actions simulate the actual inference delay.
        """
        return self.exec_steps + self.max_delay

    def _resolve_exec_steps(self, n_decoded: int) -> int:
        """Observation interval for this round: ``exec_steps`` under fixed policy,
        or derived from decoded length under bsp3 dynamic policies.

        ``n_decoded`` is the number of action steps decoded from the window
        (already truncated by ``--exec-bsp-steps`` when applicable, i.e.,
        ``len(raw_chunk)``). Fixed policy applies to all action representations;
        dynamic policies apply only to bsp3:

        - Fixed (neither flag set): returns ``min(exec_steps, n_decoded)`` in
          sync mode; in async mode returns ``exec_steps`` as the desired
          observation boundary, which the worker shortens if needed to reserve
          ``max_delay`` real actions.
        - ``--exec-bsp-steps N`` (bsp3 only): execute all ``n_decoded`` steps
          decoded from the first N rows. Lower-bound handling (falling back to
          full-window decoding if the first N rows yield fewer than
          ``exec_bsp_min_steps``) is already handled in ``_predict_chunk``.
        - ``--exec-bsp-ratio R`` (bsp3 only): take ``ceil(n_decoded * R)`` from
          full-window decoding, enforce at least ``exec_bsp_min_steps``, and cap
          at ``n_decoded``.

        Dynamic policy results are always clamped to ``[1, n_decoded]``. Short
        chunks in async mode disable RTC for the round and wait out inference
        latency with zero actions. No mode ever repeats the final action.
        Using ceil instead of floor ensures degenerate windows (e.g.
        ``n_decoded=1``) still execute 1 step rather than 0.
        """
        if not self.dynamic_exec:
            if self.async_mode:
                return self.exec_steps
            return max(1, min(self.exec_steps, n_decoded))
        if n_decoded <= 0:
            return 1
        if self.exec_bsp_ratio is not None:
            n = max(
                math.ceil(n_decoded * self.exec_bsp_ratio),
                self.exec_bsp_min_steps,
            )
        else:
            n = n_decoded
        return max(1, min(int(n), n_decoded))

    def _predict_chunk(self, obs: dict, task_description: str, *,
                       prev_state: dict | None, executed_steps: int,
                       step_id: int) -> tuple[np.ndarray, dict, int, int]:
        """Single obs -> (action chunk, raw_output, exec_steps, raw_action_length).

        Three differences from the synchronous version:

        1. The RTC prefix comes from ``prev_state["model_output"]`` (relayed by
           master) rather than a client-local dict; the shift uses master's
           ``executed_steps`` rather than ``len(chunk)``.
        2. The chunk is not truncated to a fixed length on the client. The
           worker consumes only real actions and reserves ``max_delay`` steps
           after the async observation boundary; if unable to reserve, it
           disables RTC and waits out inference with zero actions.
        3. Returns ``raw_output`` so the caller passes it to master in
           ``put_action`` for safekeeping.

        The third return value is the desired observation boundary for this
        round: at most ``self.exec_steps`` in fixed sync mode; potentially
        shortened by the async worker to reserve ``max_delay`` real actions;
        computed per round from decoded length under dynamic policies
        (``--exec-bsp-steps`` / ``--exec-bsp-ratio``), so it must be sent with
        every ``put_action`` instead of reusing a constant.
        """
        images, proprio = self.obs_to_model_input(obs, camera_order=self.camera_order)

        # step_id == 0 means the episode was just reset; no prefix is available
        rtc_prefix = None
        if (self.engine.rtc_enabled and step_id > 0
                and isinstance(prev_state, dict)
                and prev_state.get("model_output") is not None):
            rtc_prefix = self.engine.build_rtc_prefix(
                prev_state["model_output"], executed_steps=int(executed_steps),
                rows=self._rtc_rows)

        out = self.engine.inference(
            images=images, text=task_description, proprio=proprio,
            rtc_prefix=rtc_prefix, **self.infer_kwargs
        )
        raw_action = out["action"]
        model_output = out["model_output"]  # Raw output in normalized space, used by RTC next round
        new_state = {"model_output": model_output}

        if self.use_bspline_action:
            full_decoded = self._decode_bsp(raw_action)
            raw_action_length = len(full_decoded)
            # --exec-bsp-steps: decode only the first N window rows. --exec-bsp-ratio
            # decodes the full window and slices by action-step ratio afterward, so
            # leave the window untouched here.
            if self.exec_bsp_steps is not None:
                bsp_n = min(self.exec_bsp_steps, len(raw_action))
                decoded = self._decode_bsp(raw_action[:bsp_n])
                # If the first N rows yield fewer steps than the lower bound,
                # fall back to full-window decoding and take the first min_steps.
                # Knot spacing in a truncated window is unconstrained (early knots
                # may cluster tightly), which would collapse the observation interval;
                # taking initial steps from the same full-window spline reflects the
                # model's true trajectory better than repeating the last action or
                # zero-padding. Still capped at full-window length (no padding).
                if (self.exec_bsp_min_steps > 0
                        and len(decoded) < self.exec_bsp_min_steps
                        and len(full_decoded) > len(decoded)):
                    take = min(self.exec_bsp_min_steps, len(full_decoded))
                    logger.debug(
                        "exec_bsp_steps=%d first %d rows decoded only %d steps < min %d; "
                        "falling back to first %d steps of full-window decode (full=%d steps)",
                        self.exec_bsp_steps, bsp_n, len(decoded),
                        self.exec_bsp_min_steps, take, len(full_decoded))
                    decoded = full_decoded[:take]
            else:
                decoded = full_decoded
            if len(decoded) <= 0:
                logger.error(
                    "B-spline decode produced 0 action steps; falling back to 1 zero action. window shape=%s",
                    raw_action.shape)
                fallback = np.zeros((1, 7), dtype=np.float32)
                # On degenerate windows we emit a zero action rather than a model
                # prediction; reusing it as next round's prefix would propagate
                # error, so omit model_output to fall back to unguided inference.
                fallback_exec_steps = (
                    self.exec_steps if self.async_mode and not self.dynamic_exec else 1)
                # fallback is already a zero wait action in env action space; do
                # not pass it through gripper conversion (LIBERO maps model-space
                # 0 to a non-zero gripper command).
                return fallback, {"model_output": None}, fallback_exec_steps, 0
            raw_chunk = decoded
        else:
            raw_chunk = raw_action
            raw_action_length = len(raw_action)

        cur_exec_steps = self._resolve_exec_steps(len(raw_chunk))

        # Sync policies already cap the observation interval to decoded length in
        # _resolve_exec_steps; async policies let the worker finalize the boundary
        # from previous_delay, max_delay, and actual chunk length.
        exec_chunk = self.model_action_to_env(raw_chunk, binarize_gripper=self.binarize_gripper)
        return exec_chunk, new_state, cur_exec_steps, raw_action_length

    def run(self, log_every: int = 10) -> None:
        num_obs = 0
        num_episodes_seen = set()
        t0 = time.time()
        window_time = 0.0  # Cumulative inference time over the last log_every rounds
        delay_hist: list[int] = []
        exec_hist: list[int] = []
        es_hist: list[int] = []      # exec_steps dispatched per round (varies under dynamic policies)
        num_short_rounds = 0         # Rounds with decoded length < min_steps (when early stopping is enabled)
        # Timestamp of the last valid response. This is the only reliable
        # liveness indicator -- the socket layer gives no signal if TCP stays
        # open after the peer process dies.
        last_ok = time.time()
        while True:
            try:
                self.sock.send(self.protocol.pack({"type": self.protocol.P2M_GET_OBS}))
                msg = self.protocol.unpack(self.sock.recv())
            except zmq.Again:
                # Silence timeout: peer may have been preempted, restarted, or changed IP.
                silence = time.time() - last_ok
                if self.max_silence_s > 0 and silence > self.max_silence_s:
                    logger.error(
                        "Silent for %.0fs (> --max-silence %.0fs); exiting. Peer is likely gone; "
                        "resubmit this job to continue (eval progress is saved in simulation's "
                        "results.jsonl and will resume with --resume).",
                        silence, self.max_silence_s)
                    break
                # Must recreate the socket after a timeout rather than continuing:
                # DEALER is a stateless request-reply stream, so the timed-out
                # request's reply may still arrive later (peer was slow, or ZMQ
                # flushed a queued old request after reconnect). Without resetting,
                # every subsequent round receives the previous round's reply,
                # permanently shifted by one (observed as alternating "Unknown
                # response: ack" and "put_action received non-ACK: no_obs").
                # Recreating (not disconnect+connect) drops all in-flight messages
                # in both directions and also picks up IP changes via _resolve_addr.
                new_addr = self._resolve_addr()
                new_endpoint = f"tcp://{new_addr}:{self.model_port}"
                if new_endpoint != self._cur_endpoint:
                    self._reconnects += 1
                    logger.warning("Peer address changed: %s -> %s (reconnect #%d)",
                                   self._cur_endpoint, new_endpoint, self._reconnects)
                    last_ok = time.time()      # Reset silence timer on endpoint change
                else:
                    logger.warning(
                        "No response for %.0fs (address unchanged; recreating socket and waiting)...",
                        silence)
                self._connect(new_addr)
                continue
            last_ok = time.time()
            mtype = msg.get("type")

            if mtype == self.protocol.M2P_ALL_DONE:
                logger.info(
                    "Received ALL_DONE; exiting. Processed obs=%d, episodes=%d, elapsed %.1fs",
                    num_obs, len(num_episodes_seen), time.time() - t0,
                )
                break
            if mtype == self.protocol.M2P_NO_OBS:
                time.sleep(self.poll_interval)
                continue
            if mtype != self.protocol.M2P_OBS:
                logger.warning("Unknown response: %s", mtype)
                continue

            num_obs += 1
            uid = msg["uid"]
            step_id = int(msg["step_id"])
            obs = msg["obs"]
            spec = msg["spec"]
            num_episodes_seen.add(uid)
            # Async fields: state stored from the previous round + steps actually executed in env
            prev_state = msg.get("raw_output")
            executed_steps = int(msg.get("executed_steps", 0))
            exec_hist.append(executed_steps)

            infer_t0 = time.time()
            try:
                action_chunk, new_state, cur_exec_steps, raw_action_length = self._predict_chunk(
                    obs, spec["task_description"], prev_state=prev_state,
                    executed_steps=executed_steps, step_id=step_id)
                # Short-round check uses the full-window decoded length (before
                # ratio/min_steps adjustments), because the adjusted count is
                # always raised to >= min_steps and would never trigger. A
                # degenerate 0-step decode also counts as a short round.
                short_round = (self.early_stopping
                               and raw_action_length < self.exec_bsp_min_steps)
            except Exception:  # noqa: BLE001
                logger.exception("Inference failed for uid=%s step=%s; falling back to zero action.", uid, step_id)
                action_chunk = np.zeros((1, 7), dtype=np.float32)
                # No valid model output this round; omit prefix so next round falls back to unguided
                new_state = {"model_output": None}
                # Only 1 executable step available; do not force full fixed interval under dynamic policies
                cur_exec_steps = (1 if self.dynamic_exec
                                  else (self.exec_steps if self.async_mode else 1))
                raw_action_length = 0
                # Inference errors are not "model output too short" and should
                # not count toward early stopping (otherwise two transient GPU/
                # network glitches would fail an otherwise viable episode).
                short_round = False
            window_time += time.time() - infer_t0
            if short_round:
                num_short_rounds += 1
            es_hist.append(int(cur_exec_steps))
            if num_obs % log_every == 0:
                # Under dynamic policies exec_steps varies per round; include it to see actual intervals
                es_note = ("" if not self.dynamic_exec else
                           f" | exec_steps mean {float(np.mean(es_hist[-log_every:])):.1f}")
                logger.info(
                    "Completed %d inferences; last %d avg %.3fs | "
                    "chunk %d steps | executed_steps mean %.1f%s",
                    num_obs, log_every, window_time / log_every,
                    len(action_chunk), float(np.mean(exec_hist[-log_every:])),
                    es_note,
                )
                window_time = 0.0

            # Simulated inference latency (virtual clock): worker runs this many steps from the previous plan after obs
            delay = int(self._delay_rng.integers(self.min_delay, self.max_delay + 1))
            delay_hist.append(delay)

            self.sock.send(self.protocol.pack({
                "type": self.protocol.P2M_PUT_ACTION,
                "uid": uid,
                "step_id": step_id,
                "action": action_chunk,
                "delay": delay,
                # The worker must reserve the RTC prefix using the upper bound of
                # the delay distribution rather than just this round's sampled delay;
                # otherwise a larger delay on the next round would lack real actions.
                "max_delay": int(self.max_delay),
                # Varies per round under dynamic policies, so send the resolved value rather than a constant
                "exec_steps": cur_exec_steps,
                "raw_action_length": int(raw_action_length),
                "async_mode": bool(self.async_mode),
                # Early stopping: whether decoded length < exec_bsp_min_steps. Two
                # consecutive True rounds without env success terminate the episode
                # on the worker (counter maintained on master).
                "short_round": bool(short_round),
                "early_stopping": bool(self.early_stopping),
                "raw_output": new_state,
            }))
            try:
                ack = self.protocol.unpack(self.sock.recv())
            except zmq.Again:
                # Action sent but ACK timed out: peer may have just died. Same as
                # get_obs timeout -- recreate the socket to flush in-flight messages,
                # or a late ACK will shift every subsequent round by one. Treat this
                # action as lost; simulation marks the episode incomplete for --resume.
                logger.warning("Timed out waiting for put_action ACK; recreating socket and continuing.")
                self._connect(self._resolve_addr())
                continue
            last_ok = time.time()
            if ack.get("type") != self.protocol.M2P_ACK:
                # Unexpected message type indicates stream misalignment (put_action
                # always replies with ack on the healthy path); recreate to realign.
                logger.warning("put_action received non-ACK response (%s); recreating socket to realign.",
                               ack.get("type"))
                self._connect(self._resolve_addr())

        if delay_hist:
            logger.info("Delay distribution: mean %.2f, min %d, max %d",
                        float(np.mean(delay_hist)), min(delay_hist), max(delay_hist))
        if exec_hist:
            logger.info("executed_steps: mean %.2f, min %d, max %d",
                        float(np.mean(exec_hist)), min(exec_hist), max(exec_hist))
        if es_hist and self.dynamic_exec:
            logger.info("Dispatched exec_steps: mean %.2f, min %d, max %d",
                        float(np.mean(es_hist)), min(es_hist), max(es_hist))
        if self.early_stopping:
            logger.info(
                "Early stopping: %d / %d short rounds with decoded length < %d "
                "(2 consecutive short rounds without success mark failure on the sim side)",
                num_short_rounds, num_obs, self.exec_bsp_min_steps)
        if self._reconnects:
            logger.info("Reconnected %d times during this run (peer IP changed)", self._reconnects)
        if self.sock is not None:
            self.sock.close(linger=0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified FastWAM model evaluation client (LIBERO / LIBERO-plus / RoboCasa)")
    parser.add_argument("--env", default="libero",
                        help="Simulation environment; dynamically loads the matching adapter and default config")
    parser.add_argument("--run-dir", required=True,
                        help="Run directory providing config.yaml (and checkpoints/weights/ when --ckpt is not overridden)")
    parser.add_argument("--step", type=int, default=None,
                        help="Checkpoint step locating <run-dir>/checkpoints/weights/step_{step:06d}.pt; "
                             "defaults to the highest step. Effective only when --ckpt is unset")
    parser.add_argument("--ckpt", default=None,
                        help="Explicit checkpoint file path, overriding run-dir/step lookup")
    parser.add_argument("--config", default=None,
                        help="Explicit config.yaml path, overriding <run-dir>/config.yaml")
    parser.add_argument("--sim-config", default=None,
                        help="Evaluation config path; defaults to configs/sim_libero.yaml for "
                             "LIBERO/LIBERO-plus and configs/sim_robocasa.yaml for RoboCasa")
    parser.add_argument("--dataset-stats-path", default=None,
                        help="Explicit dataset_stats.json path; inferred by walking up ckpt parents if None")
    parser.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    parser.add_argument("--model-port", type=int, default=5558)
    parser.add_argument(
        "--master-addr-file", default=None,
        help="Shared file holding peer IP (e.g., <output-dir>/master_addr.txt). The simulation side "
             "writes its IP on every (re)start and this client re-reads it on recv timeout, switching "
             "endpoints automatically if the peer IP changes after preemption. Format: '192.168.1.10' "
             "or 'ip:port'. Takes precedence over --master-addr (used as fallback if file is missing)")
    parser.add_argument(
        "--recv-timeout", type=float, default=30.0,
        help="Per-receive timeout in seconds (default 30). Timeout is not an error -- the simulation "
             "side may pause while queueing; it triggers checking whether the peer address changed. "
             "Set 0 to block indefinitely (legacy behavior; hangs forever if peer dies)")
    parser.add_argument(
        "--max-silence", type=float, default=0.0,
        help="Exit if silent for longer than this many seconds with no peer address change "
             "(default 0 = wait indefinitely with ZMQ reconnect). Recommended on preemptible queues "
             "(e.g., 1800) to avoid holding GPUs for a dead peer; progress is preserved via --resume")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exec-bsp-steps", type=int, default=None,
                        help="B-spline models only: decode only the first N window rows (N>=8) and "
                             "set the observation interval to the decoded step count. Mutually "
                             "exclusive with --exec-bsp-ratio; setting either overrides --exec-steps")
    parser.add_argument("--exec-bsp-ratio", type=float, default=None,
                        help="B-spline models only: decode the full window and set the observation "
                             "interval to the first R fraction, i.e., ceil(M*R) steps (0 < R <= 1). "
                             "Mutually exclusive with --exec-bsp-steps; setting either overrides --exec-steps")
    parser.add_argument(
        "--exec-bsp-min-steps", type=int, default=0,
        help="Lower bound N on execution steps (default 0 = disabled; always capped at full-window "
             "decoded length without padding). Behavior per policy: "
             "--exec-bsp-ratio executes min(M, max(ceil(M*R), N)) steps; "
             "--exec-bsp-steps K falls back to first N steps of full-window decode when first K rows yield < N; "
             "--exec-steps leaves execution steps unchanged and uses N only as the --early-stopping threshold")
    parser.add_argument(
        "--early-stopping", action="store_true",
        help="Requires --exec-bsp-min-steps N (N>0); works with all three execution policies. "
             "If two consecutive rounds decode to full-window length < N (before R/K/S adjustments) "
             "and the environment still does not report success after both rounds, mark the episode "
             "failed and move on. Any round with length >= N resets the counter; degenerate 0-step "
             "decodes count as short rounds, while inference exceptions do not")
    parser.add_argument("--rtc", action="store_true",
                        help="Enable Real-Time Chunking: standard RTC for raw actions, JP-RTC by default for B-spline")
    parser.add_argument("--rtc-schedule", default="exp",
                        choices=["zeros", "ones", "linear", "exp"],
                        help="RTC prefix weight decay schedule (default: exp)")
    parser.add_argument("--rtc-max-guidance-weight", type=float, default=10.0,
                        help="Upper bound on RTC guidance weight (default: 10.0)")
    # ---- Async: observation interval and simulated delay ----
    parser.add_argument("--exec-steps", type=int, default=None,
                        help="Steps between observations (obs captured after step exec_steps of the chunk)")
    parser.add_argument("--min-delay", type=int, default=None,
                        help="Lower bound of simulated inference delay (in timesteps)")
    parser.add_argument("--max-delay", type=int, default=None,
                        help="Upper bound of simulated inference delay (in timesteps)")
    # ---- RTC guidance span: by rows (default) or by time ----
    parser.add_argument("--rtc-n-hard", type=int, default=4,
                        help="Number of hard-constrained action steps (default: 4)")
    parser.add_argument("--rtc-n-soft", type=int, default=4,
                        help="Number of soft-transition action steps after hard steps (default: 4)")
    parser.add_argument("--rtc-raw-space", action="store_true",
                        help="Compatibility flag: JP-RTC (raw action space guidance) is enabled by default for B-spline with --rtc")
    parser.add_argument("--rtc-raw-space-lambda-rel", type=float, default=1e-3,
                        help="Relative Tikhonov regularization for JP-RTC (default: 1e-3): "
                             "lambda = value * trace(J_S J_S^T)/m_S")
    parser.add_argument("--rtc-by-time", action="store_true",
                        help="Specify guidance span by time coordinates (execution_horizon / "
                             "inference_delay) instead of the default row-based span")
    parser.add_argument("--rtc-execution-horizon", type=float, default=None,
                        help="Effective only with --rtc-by-time: time coordinate (action steps) where "
                             "weight decays to 0. Defaults to exec_steps")
    parser.add_argument("--rtc-inference-delay", type=float, default=None,
                        help="Effective only with --rtc-by-time: hard-constrained prefix length "
                             "(action steps). Defaults to max_delay (steps executed during inference)")
    args = parser.parse_args()

    protocol, adapter = load_environment_modules(args.env)
    sim_config = args.sim_config or adapter.DEFAULT_SIM_CONFIG
    eval_cfg = load_evaluation_cfg(sim_config)
    exec_steps = (args.exec_steps if args.exec_steps is not None else
                  int(adapter.DEFAULT_EXEC_STEPS))
    min_delay = (args.min_delay if args.min_delay is not None else
                 int(adapter.DEFAULT_MIN_DELAY))
    max_delay = (args.max_delay if args.max_delay is not None else
                 int(adapter.DEFAULT_MAX_DELAY))

    if exec_steps < 1:
        parser.error("--exec-steps must be >= 1")
    if min_delay < 0:
        parser.error("--min-delay must be non-negative")
    if max_delay < min_delay:
        parser.error("--max-delay cannot be less than --min-delay")

    if args.exec_bsp_steps is not None and args.exec_bsp_ratio is not None:
        parser.error("--exec-bsp-steps and --exec-bsp-ratio are mutually exclusive; specify at most one")
    if args.exec_bsp_steps is not None and args.exec_bsp_steps < min_decodable_rows(DEFAULT_DEGREE):
        parser.error(f"--exec-bsp-steps must be >= {min_decodable_rows(DEFAULT_DEGREE)}")
    if args.exec_bsp_ratio is not None and not 0.0 < args.exec_bsp_ratio <= 1.0:
        parser.error("--exec-bsp-ratio must be in (0, 1]")
    if args.exec_bsp_min_steps < 0:
        parser.error("--exec-bsp-min-steps must be non-negative")
    if args.early_stopping and args.exec_bsp_min_steps <= 0:
        parser.error("--early-stopping requires --exec-bsp-min-steps > 0")
    if args.rtc_max_guidance_weight <= 0:
        parser.error("--rtc-max-guidance-weight must be positive")
    if args.rtc_execution_horizon is not None and args.rtc_execution_horizon < 0:
        parser.error("--rtc-execution-horizon must be non-negative")
    if args.rtc_inference_delay is not None and args.rtc_inference_delay < 0:
        parser.error("--rtc-inference-delay must be non-negative")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    run_dir = Path(args.run_dir)

    # config: prefer --config, otherwise <run-dir>/config.yaml
    config_path = Path(args.config) if args.config is not None else run_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    config = OmegaConf.load(str(config_path))
    logger.info("Using config: %s", config_path)

    # ckpt: prefer --ckpt (override), otherwise resolve from run-dir/step
    if args.ckpt is not None:
        ckpt = Path(os.path.expanduser(args.ckpt))
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt}")
        logger.info("Using override checkpoint: %s", ckpt)
    else:
        weights_dir = run_dir / "checkpoints" / "weights"
        if args.step is not None:
            ckpt = weights_dir / f"step_{args.step:06d}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint file not found: {ckpt}")
        else:
            candidates = sorted(
                weights_dir.glob("step_*.pt"),
                key=lambda p: int(p.stem.split("_")[1]),
            )
            if not candidates:
                raise FileNotFoundError(f"No step_*.pt checkpoints found under {weights_dir}.")
            ckpt = candidates[-1]
            logger.info("--step not specified; using latest checkpoint: %s", ckpt.name)
    ckpt = str(ckpt)

    logger.info("EVALUATION config: %s", eval_cfg)

    logger.info("Loading FastWAM inference engine ...")
    engine = FastWAMInference(
        config, ckpt, dataset_stats_path=args.dataset_stats_path, device=args.device
    )
    logger.info("FastWAM model loaded.")

    rtc_config = None
    if args.rtc:
        # B-spline models default to JP-RTC (raw_space=True); standard action chunks use standard RTC.
        use_raw_space = bool(engine.use_bspline_action)
        if args.rtc_by_time:
            rtc_config = RTCConfig(
                enabled=True,
                prefix_attention_schedule=args.rtc_schedule,
                max_guidance_weight=args.rtc_max_guidance_weight,
                execution_horizon=(
                    float(exec_steps) if args.rtc_execution_horizon is None
                    else float(args.rtc_execution_horizon)),
                inference_delay=(
                    float(max_delay) if args.rtc_inference_delay is None
                    else float(args.rtc_inference_delay)),
                raw_space=use_raw_space,
                raw_space_lambda_rel=float(args.rtc_raw_space_lambda_rel),
            )
        else:
            rtc_config = RTCConfig(
                enabled=True,
                prefix_attention_schedule=args.rtc_schedule,
                max_guidance_weight=args.rtc_max_guidance_weight,
                n_hard=args.rtc_n_hard,
                n_soft=args.rtc_n_soft,
                raw_space=use_raw_space,
                raw_space_lambda_rel=float(args.rtc_raw_space_lambda_rel),
            )

    client = FastWAMModelClient(
        engine,
        eval_cfg,
        protocol=protocol,
        obs_to_model_input=adapter.obs_to_model_input,
        model_action_to_env=adapter.model_action_to_env,
        master_addr=args.master_addr,
        model_port=args.model_port,
        camera_order=adapter.DEFAULT_CAMERA_ORDER,
        seed=args.seed,
        exec_bsp_steps=args.exec_bsp_steps,
        exec_bsp_ratio=args.exec_bsp_ratio,
        exec_bsp_min_steps=args.exec_bsp_min_steps,
        early_stopping=args.early_stopping,
        rtc_config=rtc_config,
        exec_steps=exec_steps,
        min_delay=min_delay,
        max_delay=max_delay,
        addr_file=args.master_addr_file,
        # In ZMQ, RCVTIMEO=0 means non-blocking, whereas -1 means block indefinitely
        recv_timeout_ms=(-1 if args.recv_timeout <= 0
                         else int(args.recv_timeout * 1000)),
        max_silence_s=args.max_silence,
    )

    if client.use_bspline_action:
        action_mode = "Cubic B-spline (SplineWAM)"
    else:
        action_mode = "Action Chunking"
    # The worker consumes the real chunk length and shortens the obs boundary or disables RTC if needed, so no truncation here.
    early_note = ("" if not client.early_stopping else
                  f", early_stopping=fail after 2 consecutive rounds with full-window decoded length < "
                  f"{client.exec_bsp_min_steps} without success")
    if client.exec_bsp_steps is not None:
        min_note = ("" if client.exec_bsp_min_steps <= 0 else
                    f" (falls back to first {client.exec_bsp_min_steps} steps of full-window decode "
                    f"if fewer than {client.exec_bsp_min_steps} steps)")
        replan_rule = (f"exec=all decoded steps from first {client.exec_bsp_steps} window rows"
                       f"{min_note} (varies per round), delay~U[{client.min_delay},"
                       f"{client.max_delay}]{early_note}")
    elif client.exec_bsp_ratio is not None:
        replan_rule = (f"exec=first {client.exec_bsp_ratio:g} fraction of full-window decoded steps "
                       f"(ceil, at least {client.exec_bsp_min_steps} steps and capped at decoded length, varies per round), "
                       f"delay~U[{client.min_delay},"
                       f"{client.max_delay}]{early_note}")
    else:
        replan_rule = (f"exec_steps={client.exec_steps}, delay~U[{client.min_delay},"
                       f"{client.max_delay}] -> reserve max_delay first, disable RTC on short chunks"
                       f"{early_note}")
    if rtc_config is None:
        rtc_desc = "disabled"
    elif rtc_config.by_rows:
        if rtc_config.raw_space:
            rtc_desc = (f"enabled JP-RTC (hard {rtc_config.n_hard} + "
                        f"soft {rtc_config.n_soft} action steps, lambda_rel="
                        f"{rtc_config.raw_space_lambda_rel:g}, "
                        f"schedule={rtc_config.prefix_attention_schedule.value})")
        else:
            rtc_desc = (f"enabled standard RTC (hard {rtc_config.n_hard} + "
                        f"soft {rtc_config.n_soft} = "
                        f"{int(rtc_config.n_hard or 0) + int(rtc_config.n_soft or 0)} steps, "
                        f"schedule={rtc_config.prefix_attention_schedule.value})")
    else:
        rtc_desc = (f"enabled by-time (schedule={rtc_config.prefix_attention_schedule.value}, "
                    f"horizon={rtc_config.execution_horizon:g}, "
                    f"delay={rtc_config.inference_delay:g}, "
                    f"max_w={rtc_config.max_guidance_weight:g})")
    logger.info("Action mode: %s | Exec rule: %s | RTC: %s",
                action_mode, replan_rule, rtc_desc)

    client.run()


if __name__ == "__main__":
    main()
