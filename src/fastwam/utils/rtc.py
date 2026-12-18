"""Real-Time Chunking (RTC): guide the current denoising pass with the unexecuted
tail of the previous chunk.

Method from Black et al., *Real-Time Execution of Action Chunking Flow Policies*
(arXiv:2506.07339); reference implementations are PI's kinetix and lerobot's
``policies/rtc``. Generating a new chunk is framed as inpainting: the prefix of
the new chunk should continue smoothly from the unexecuted tail of the previous
chunk, with stronger constraints earlier (steps about to be executed that can no
longer change) and greater freedom later (allowing new observations to take
effect).

This module generalizes the reference implementation in one key way: prefix
weights decay along **time coordinates** rather than **row indices**. The same
code therefore covers both:

- Equally spaced action grids (non-BSP FastWAM): row i has time coordinate i, so
  the weight curve matches the original implementation bit-for-bit (see the
  alignment notes in :func:`prefix_weights_from_times`).
- Non-uniform knot grids (BSP WAM): row i has time coordinate equal to that
  knot's time relative to the current observation, so weights live on the true
  time axis instead of being distorted by knot indexing. Because knot spacing is
  adaptive, the same row index can differ by several frames across windows, and
  row-based decay would cause the constrained future duration to drift with knot
  density.

## Alignment with FastWAM flow matching conventions

FastWAM's ``WanContinuousFlowMatchScheduler`` uses:

    x_sigma = (1 - sigma) * x_0 + sigma * noise,   v = noise - x_0
    =>  x_0 = x_sigma - sigma * v

where sigma runs from 1 (pure noise) to 0 (clean action). This is completely
isomorphic to pi0 / openpi's ``x1 = x_t - t * v`` (sigma <-> t, same velocity
sign), so there is no need to flip time or velocity signs as in lerobot's
evo1 / molmoact2 -- sigma can be passed directly as RTC's ``time``.
"""

from __future__ import annotations

import math
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Union

import torch

_LOGGER = logging.getLogger(__name__)

try:
    # Forward-mode is substantially cheaper here because the decoder output
    # (the constrained action prefix) is much smaller than the BSP window.
    from torch.func import jacfwd as _torch_func_jacfwd
except ImportError:  # pragma: no cover - compatibility with older PyTorch
    _torch_func_jacfwd = None

__all__ = [
    "RTCAttentionSchedule",
    "RTCConfig",
    "RTCPrefix",
    "RTCRawSpaceSpec",
    "prefix_weights_from_times",
    "prefix_weights_by_rows",
    "rtc_guidance_weight",
    "rtc_denoise_step",
    "shift_prefix_equal_spaced",
    "shift_prefix_bsp_abs_time",
]


class RTCAttentionSchedule(str, Enum):
    """Decay shape of prefix weights over ``[inference_delay, execution_horizon)``.

    ``ZEROS`` constrains only timestamps within the inference delay (weakest);
    ``ONES`` applies hard constraints across the entire execution horizon
    (strongest, most likely to suppress new observations); ``LINEAR`` and
    ``EXP`` provide soft transitions, with ``EXP`` decaying markedly faster.
    """

    ZEROS = "zeros"
    ONES = "ones"
    LINEAR = "linear"
    EXP = "exp"

    @classmethod
    def parse(cls, value: Union[str, "RTCAttentionSchedule"]) -> "RTCAttentionSchedule":
        if isinstance(value, cls):
            return value
        key = str(value).strip().lower()
        for item in cls:
            if item.value == key:
                return item
        raise ValueError(
            f"Unknown prefix_attention_schedule: {value!r}; "
            f"expected one of {[item.value for item in cls]}."
        )


@dataclass
class RTCConfig:
    """Inference-time RTC configuration. All parameters affect inference only, not training or weights."""

    enabled: bool = True
    # Decay shape of prefix weights
    prefix_attention_schedule: Union[str, RTCAttentionSchedule] = RTCAttentionSchedule.EXP
    # Upper bound on guidance weight (both ends of the U-shaped curve saturate at this value)
    max_guidance_weight: float = 10.0
    # Time coordinate at which weights decay to 0 (in action steps / frames).
    # On an equally spaced grid, this is the number of constrained steps.
    execution_horizon: float = 10.0
    # Inference delay (in action steps). The first inference_delay timestamps
    # have weight 1 (hard constraint), as those steps are already executed by
    # the robot during inference and cannot be altered.
    inference_delay: float = 0.0

    # ---- Row-based mode (enabled if any field below is set; ignores the two time parameters above) ----
    # Non-BSP (equally spaced): hard-constrain the first n_hard rows, followed by n_soft soft-transition rows.
    n_hard: Optional[int] = None
    n_soft: Optional[int] = None
    # BSP: anchored at the knot row j corresponding to obs, hard = [j - n_hard_past, j + n_hard_future - 1]
    # (n_hard_future includes j itself), followed immediately by n_soft soft rows.
    n_hard_past: Optional[int] = None
    n_hard_future: Optional[int] = None
    # BSP: apply guidance in raw action space (see RTCRawSpaceSpec). When enabled,
    # n_hard / n_soft are directly measured in action steps and knot-row conversion is bypassed.
    raw_space: bool = False
    # Relative Tikhonov regularization for raw_space (see RTCRawSpaceSpec.lambda_rel)
    raw_space_lambda_rel: float = 1e-3
    # BSP (takes precedence over n_hard_past/n_hard_future): define the hard region by
    # how many decoded action steps to freeze. The hard region spans from row 0 to the
    # knot span index i3 covering tau=n_hard_frames-1, i.e., rows [0, i3], so the first
    # n_hard_frames decoded actions match the previous prediction bit-for-bit
    # (B-spline local support: tau depends only on the degree+1 control points of the
    # span knots[i]<=tau<knots[i+1], so freezing up to i3 suffices without adding +degree).
    n_hard_frames: Optional[int] = None

    @property
    def by_rows(self) -> bool:
        """Whether row-based specification is enabled (otherwise time-based)."""
        return any(v is not None for v in
                   (self.n_hard, self.n_soft, self.n_hard_past,
                    self.n_hard_future, self.n_hard_frames))

    def __post_init__(self):
        self.prefix_attention_schedule = RTCAttentionSchedule.parse(
            self.prefix_attention_schedule)
        self.max_guidance_weight = float(self.max_guidance_weight)
        self.execution_horizon = float(self.execution_horizon)
        self.inference_delay = float(self.inference_delay)
        if self.max_guidance_weight <= 0:
            raise ValueError(
                f"max_guidance_weight must be positive, got {self.max_guidance_weight}")
        if self.execution_horizon < 0:
            raise ValueError(
                f"execution_horizon must be non-negative, got {self.execution_horizon}")
        for name in ("n_hard", "n_soft", "n_hard_past", "n_hard_future",
                     "n_hard_frames"):
            v = getattr(self, name)
            if v is not None:
                v = int(v)
                if v < 0:
                    raise ValueError(f"{name} must be non-negative, got {v}")
                setattr(self, name, v)
        if self.inference_delay < 0:
            raise ValueError(
                f"inference_delay must be non-negative, got {self.inference_delay}")


@dataclass
class RTCPrefix:
    """All prefix information needed for one RTC guidance pass (shifted onto the
    current observation's time axis).

    Attributes:
        target: ``[rows, D]`` or ``[B, rows, D]`` specifying what the previous
            chunk should be at each row of the current denoising tensor, in the
            same layout and normalized space as model outputs. When fewer rows
            are available, the caller pads the tail (and sets ``weights`` to 0
            on padded rows; see :attr:`weights`).
        weights: ``[rows]`` / ``[B, rows]`` (per-row) or ``[rows, D]`` /
            ``[B, rows, D]`` (per-element) prefix weights ∈ [0, 1]. 0 means
            completely free (including padded rows with no prefix available),
            and 1 means a hard constraint. The per-element form is used for BSP:
            each window row carries both knot time (col 0) and control points
            (col 1:), which need different numbers of frozen rows (basis support
            is ``degree`` knots wider than control-point support), something
            per-row weights cannot express.
        valid_rows: The first ``valid_rows`` rows carry real prefix data; the
            remainder are padded. Used only for logging and sanity checks, not
            for guidance computation (which uses only ``weights``).
    """

    target: torch.Tensor
    weights: torch.Tensor
    valid_rows: int = -1
    # Inferred in __post_init__ from the rank relationship between weights and target; callers need not set this.
    per_element: bool = False

    def __post_init__(self):
        if self.target.ndim not in (2, 3):
            raise ValueError(
                f"RTCPrefix.target must have shape [rows, D] or [B, rows, D], "
                f"got {tuple(self.target.shape)}")
        if self.weights.ndim not in (1, 2, 3):
            raise ValueError(
                f"RTCPrefix.weights must have shape [rows] / [B, rows] (per-row) or "
                f"[rows, D] / [B, rows, D] (per-element), "
                f"got {tuple(self.weights.shape)}")
        rows_t = self.target.shape[-2]
        # Per-element weights share the same rank as target (trailing axis is channel);
        # per-row weights have rows as the trailing axis.
        self.per_element = (self.weights.ndim == self.target.ndim)
        if self.per_element:
            if self.weights.shape[-2:] != self.target.shape[-2:]:
                raise ValueError(
                    f"RTCPrefix per-element weights shape {tuple(self.weights.shape)} does not match "
                    f"target {tuple(self.target.shape)} in (rows, D).")
        else:
            rows_w = self.weights.shape[-1]
            if rows_t != rows_w:
                raise ValueError(
                    f"RTCPrefix target row count {rows_t} does not match weights length {rows_w}.")
        if self.valid_rows < 0:
            self.valid_rows = rows_t

    @property
    def is_empty(self) -> bool:
        """All row weights are 0 -- guidance is a no-op and callers may pass None directly."""
        return bool((self.weights == 0).all().item())

    def to(self, *, device=None, dtype=None) -> "RTCPrefix":
        return RTCPrefix(
            target=self.target.to(device=device, dtype=dtype),
            weights=self.weights.to(device=device, dtype=dtype),
            valid_rows=self.valid_rows,
        )


@dataclass
class RTCRawSpaceSpec:
    """Everything needed to perform RTC guidance in **raw action space** (BSP only).

    By default, guidance happens in model output space by directly comparing
    control points and knot times of two B-spline windows. However, what must
    actually be stitched together are the **decoded actions**, and window-to-action
    is a nonlinear mapping -- a small discrepancy in control-point space can be
    large in action space, and vice versa. This spec moves guidance to action space.

    ## Formula: minimum-norm Gauss-Newton linear system

    Let ``a(x) = decode(unnorm(x))`` (where ``x`` is the window in normalized
    space), ``J = ∂a/∂x``, and ``W`` be per-action-step weights. We seek a
    window-space displacement ``δ`` that interpolates the decoded actions toward
    ``a_tgt`` according to ``W``. Linearizing ``a(x+δ) ≈ a(x) + Jδ`` gives:

        J δ = W ⊙ (a_tgt - a(x)) =: r

    This is enforced only on rows where ``W > 0`` (action steps with ``W = 0``
    must remain completely free rather than being constrained to "stay unchanged").
    Let ``S`` select those rows, with ``J_S = S J`` and ``r_S = S r``:

        correction = δ* = J_S^T (J_S J_S^T + λI)^{-1} r_S

    With ``m < n`` (56 < 288 in this repo), the system is underdetermined, and
    the expression above is the **minimum-norm solution** -- choosing the smallest
    window perturbation among all displacements that match the actions. This is
    exactly what we want: avoid needlessly disturbing the rest of the window.

    ## Why this is the unique right generalization

    In the non-BSP case it **reduces exactly to the default path**. There,
    ``a(x) = (x - offset)/scale`` is element-wise affine with ``J = diag(s)`` and
    ``s = 1/scale``:

        J J^T = diag(s²)
        δ* = diag(s) · diag(s^{-2}) · r = diag(s^{-1}) r
           = diag(scale) · [W ⊙ (target - x)/scale] = W ⊙ (target - x)

    which is precisely the default branch in ``rtc_denoise_step``. Thus this is
    not a separate mechanism, but the unique proper generalization of the
    original RTC correction under nonlinear decoding: when ``W = 1``, one
    linearized step lands directly on the target.

    ``(J_S J_S^T)^{-1}`` automatically absorbs two factors at once, eliminating
    any manual rescaling:
      - the ``1/scale`` introduced by ``unnorm`` (an imbalance of ~81x on the
        BSP time column vs. ~1.9x on control points);
      - the overall amplification of ``‖J‖²`` (earlier ``J^T r`` implementations
        had to tune per-column scaling + a trust-region factor, essentially
        substituting diagonal scaling for matrix inversion with uninterpretable
        hyperparameters).
    As a result, ``max_guidance_weight`` retains the exact same meaning as in
    the non-BSP path.

    Why only ``∂a/∂x_0hat`` is needed: ``∂x_0hat/∂x_t`` keeps the identity
    approximation used in the existing implementation (see the module docstring
    and lerobot's implementation, which calls ``requires_grad_`` only after
    ``v_t = denoiser(x_t)``, collapsing the Jacobian path). Only the decoding
    link remains in the chain rule.

    ## Validity range of linearization

    Linearization holds only for small ``δ``, whereas early in denoising
    ``x_0hat`` is far from the target and ``a(x+δ)`` may not actually reach
    ``a_tgt``. However, the U-shaped ``β(σ)`` itself applies strong weights
    early and relaxes in the middle, so across 10 steps this effectively acts as
    iterative Gauss-Newton. When issues arise, the proper fix is to tune
    ``lambda_rel`` (trust region) rather than multiplying the correction by an
    ad-hoc scale factor.

    Attributes:
        decode_fn: Differentiable torch decoding function ``[rows, C] -> [M, D]``.
            Takes an unnormalized window (in raw space, with col 0 in frames).
        unnorm: Element-wise affine map ``[rows, C] -> [rows, C]`` converting
            model output space back to raw space (``(x - offset) / scale``).
            Must be differentiable since it lies on the Jacobian chain.
        n_hard: Number of leading **action steps** with hard constraints (weight 1).
        n_soft: Number of immediately following action steps with soft transition.
        schedule: Soft-region decay shape, using the same family of curves as
            the row-based version.
        n_steps: Fixed number of decoded action steps. Must be fixed because
            ``a_tgt`` and ``a_hat`` must align row-by-row, whereas
            ``floor(t_max)+1`` varies with predicted knot times during denoising.
            Setting ``n_hard + n_soft`` suffices (further steps have weight 0).
        lambda_rel: Relative Tikhonov regularization:
            ``λ = lambda_rel · trace(J_S J_S^T) / m_S``, scaled by the mean
            diagonal entry of ``J_S J_S^T`` so it is invariant to the overall
            scale of ``J`` and acts as a lower bound on the relative condition
            number. ``J_S J_S^T`` can be nearly singular because adjacent
            B-spline basis functions overlap heavily and the control points
            affecting a few hard steps have many more degrees of freedom than
            constraints.
    """

    decode_fn: Callable[[torch.Tensor], torch.Tensor]
    unnorm: Callable[[torch.Tensor], torch.Tensor]
    n_hard: int = 4
    n_soft: int = 4
    schedule: Union[str, RTCAttentionSchedule] = RTCAttentionSchedule.EXP
    n_steps: Optional[int] = None
    lambda_rel: float = 1e-3
    # When both are set, action weights use the decoded action time axis rather
    # than the row-count hard/soft split. This is used by --rtc-by-time with
    # --rtc-raw-space.
    inference_delay: Optional[float] = None
    execution_horizon: Optional[float] = None
    # Optional fixed-shape implementation for the normal BSP path.  The
    # general decode_fn remains the source of truth and is used whenever the
    # preflight check rejects a window or compilation is unavailable.  These
    # fields are appended after the original public fields to preserve
    # positional-constructor compatibility.
    static_decode_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    static_safe_fn: Optional[Callable[[torch.Tensor], bool]] = None
    static_window_shape: Optional[tuple[int, int]] = None
    static_compile: bool = True
    _static_solver: Optional[Callable[..., torch.Tensor]] = field(
        default=None, init=False, repr=False)
    _static_solver_key: Optional[tuple] = field(
        default=None, init=False, repr=False)
    _static_compile_failed: bool = field(default=False, init=False, repr=False)
    _static_compile_warned: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        self.schedule = RTCAttentionSchedule.parse(self.schedule)
        self.n_hard = max(int(self.n_hard), 0)
        self.n_soft = max(int(self.n_soft), 0)
        self.lambda_rel = float(self.lambda_rel)
        if self.lambda_rel < 0:
            raise ValueError(f"lambda_rel must be non-negative, got {self.lambda_rel}")
        if self.static_window_shape is not None:
            if len(self.static_window_shape) != 2:
                raise ValueError(
                    "RTCRawSpaceSpec.static_window_shape must be (rows, channels)"
                )
            self.static_window_shape = tuple(
                int(v) for v in self.static_window_shape)
            if any(v <= 0 for v in self.static_window_shape):
                raise ValueError(
                    "RTCRawSpaceSpec.static_window_shape dimensions must be positive"
                )
        self.static_compile = bool(self.static_compile)
        if self.static_compile and (
                self.static_decode_fn is None or self.static_safe_fn is None
                or self.static_window_shape is None):
            # Without all three pieces there is no safe fixed-shape contract;
            # silently use the well-tested eager implementation.
            self.static_compile = False
        if self.inference_delay is not None:
            self.inference_delay = float(self.inference_delay)
            if self.inference_delay < 0:
                raise ValueError(
                    f"inference_delay must be non-negative, got {self.inference_delay}")
        if self.execution_horizon is not None:
            self.execution_horizon = float(self.execution_horizon)
            if self.execution_horizon < 0:
                raise ValueError(
                    f"execution_horizon must be non-negative, got {self.execution_horizon}")
            if self.inference_delay is not None:
                self.inference_delay = min(self.inference_delay, self.execution_horizon)
        if self.n_steps is None:
            self.n_steps = self.n_hard + self.n_soft
        self.n_steps = int(self.n_steps)
        if self.n_steps <= 0:
            raise ValueError(
                f"RTCRawSpaceSpec.n_steps must be positive, got {self.n_steps} "
                "(n_hard and n_soft cannot both be 0)")

    def action_weights(self, device=None,
                       dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Per-action-step weights of shape ``[n_steps]``."""
        if (self.inference_delay is not None
                and self.execution_horizon is not None):
            times = torch.arange(self.n_steps, dtype=dtype, device=device)
            return prefix_weights_from_times(
                times,
                inference_delay=self.inference_delay,
                execution_horizon=self.execution_horizon,
                schedule=self.schedule,
                dtype=dtype,
            )
        w = prefix_weights_by_rows(
            self.n_steps, n_hard=self.n_hard, n_soft=self.n_soft,
            start_row=0, schedule=self.schedule, dtype=dtype)
        return w if device is None else w.to(device=device)


def _rtc_raw_space_correction(
    x0_hat: torch.Tensor,
    target: torch.Tensor,
    spec: RTCRawSpaceSpec,
) -> torch.Tensor:
    """Solve the minimum-norm system ``J_S δ = r_S`` and return the window-space
    correction with the same shape as ``x0_hat``.

    Formula (see :class:`RTCRawSpaceSpec`):

        δ* = J_S^T (J_S J_S^T + λI)^{-1} r_S,   λ = lambda_rel · tr(J_S J_S^T) / m_S

    ``x0_hat`` / ``target`` have shape ``[B, rows, C]`` in model output
    (normalized) space. Each batch element is handled independently because
    decoding determines spans from its own knot times and batching would
    cross-contaminate them (B=1 is standard at inference).

    ``target`` is constant (detached); the Jacobian is taken only w.r.t.
    ``x0_hat``. If decoding degenerates (returns ``[0, D]``) or all weights are
    0, the correction for that element is 0 (no guidance on this step).

    ``J`` is materialized explicitly (rather than using a single VJP) because
    ``J_S J_S^T`` is required to solve the linear system. The number of rows is
    ``m_S = (constrained action steps) × D`` (default 8×7 = 56 in this repo);
    PyTorch forward-mode ``jacfwd`` is preferred to build the Jacobian. Here the
    input window has 288 variables while the constrained output has only 56
    components, so forward-mode is faster on this decoder than generic
    ``autograd.functional.jacobian``; older PyTorch without ``torch.func`` falls
    back to the original implementation. Decoding itself is just a matmul with a
    ``[rows, num_basis]`` basis matrix, negligible compared to each forward pass
    of a 6B-parameter MoT. ``J_S J_S^T`` is at most 56×56 and solved directly
    with Cholesky.
    """
    if torch.is_inference_mode_enabled():
        # enable_grad() can rebuild the graph inside torch.no_grad(), but not
        # inside inference_mode (whose tensors permanently lose autograd metadata).
        # The inference path currently uses @torch.no_grad(); guard explicitly so
        # a future switch to inference_mode cannot silently degrade to zero guidance.
        raise RuntimeError(
            "RTC raw_space guidance requires differentiating the decoder, but "
            "torch.inference_mode() is active. Replace inference_mode with "
            "torch.no_grad() in the inference entrypoint.")

    B = int(x0_hat.shape[0])
    out = torch.zeros_like(x0_hat)
    n = int(spec.n_steps)

    w_act = spec.action_weights(device=x0_hat.device, dtype=torch.float32)
    # S: select action steps with W > 0. Steps with W = 0 must be excluded
    # rather than constrained to stay unchanged -- they should remain completely
    # free so new observations can take effect.
    sel = w_act > 0
    if not bool(sel.any()):
        return out
    w_sel = w_act[sel].unsqueeze(-1)                      # [m_steps, 1]
    selected_count = int(sel.sum().item())
    # Time/row schedules currently produce a contiguous prefix of nonzero
    # weights.  A Python slice keeps the compiled graph shape-static; an
    # unusual non-contiguous mask remains on the eager path for correctness.
    prefix_mask = torch.arange(n, device=sel.device) < selected_count
    static_mask_is_prefix = bool(torch.equal(sel, prefix_mask))
    sel_slice = slice(0, selected_count)

    def _try_static_correction(xb: torch.Tensor,
                               tb: torch.Tensor) -> Optional[torch.Tensor]:
        """Run the fixed-shape compiled solver when its eager guard passes."""
        if not spec.static_compile or spec._static_compile_failed:
            return None
        if not static_mask_is_prefix:
            return None
        if xb.device.type != "cuda" or not hasattr(torch, "compile") \
                or _torch_func_jacfwd is None:
            return None
        expected = spec.static_window_shape
        if expected is None or tuple(xb.shape) != tuple(expected) \
                or tuple(tb.shape) != tuple(expected):
            return None

        # The static decoder intentionally omits data-dependent endpoint
        # trimming/empty returns.  Check both windows with the general decoder's
        # exact validity conditions before entering the compiled graph.
        try:
            raw_x = spec.unnorm(xb).detach()
            raw_t = spec.unnorm(tb).detach()
            if not bool(spec.static_safe_fn(raw_x)) \
                    or not bool(spec.static_safe_fn(raw_t)):
                return None
        except Exception as exc:  # noqa: BLE001
            if not spec._static_compile_warned:
                _LOGGER.warning(
                    "RTC raw-space static preflight failed; falling back to eager: %s", exc)
                spec._static_compile_warned = True
            return None

        # The solver is tied to the representation, shape, device and selected
        # action prefix.  Build it once per RTCRawSpaceSpec and reuse it for all
        # denoise steps and rollout episodes handled by this process.
        key = (tuple(xb.shape), str(xb.device), str(xb.dtype), selected_count)
        if spec._static_solver is None or spec._static_solver_key != key:
            static_shape = tuple(expected)

            def _static_solver(x_in: torch.Tensor,
                               target_in: torch.Tensor) -> torch.Tensor:
                def _decode_sel(x_flat: torch.Tensor) -> torch.Tensor:
                    return spec.static_decode_fn(
                        x_flat.reshape(static_shape))[sel_slice]

                a_hat = spec.static_decode_fn(x_in)
                a_tgt = spec.static_decode_fn(target_in)
                residual = (a_tgt[:n] - a_hat[:n])[sel_slice] * w_sel
                # Differentiate w.r.t. a flat window so the Jacobian has the
                # same [selected_actions, rows * channels] layout as eager.
                jac = _torch_func_jacfwd(_decode_sel)(x_in.reshape(-1))
                jac = jac.reshape(-1, jac.shape[-1])
                residual = residual.reshape(-1)
                gram = jac @ jac.transpose(0, 1)
                lam = float(spec.lambda_rel) * torch.diagonal(gram).mean()
                lam = lam.clamp_min(1e-12)
                gram = gram + lam * torch.eye(
                    gram.shape[0], device=gram.device, dtype=gram.dtype)
                rhs = torch.cholesky_solve(
                    residual.unsqueeze(-1), torch.linalg.cholesky(gram))
                return (jac.transpose(0, 1) @ rhs).reshape_as(x_in)

            # ``jacfwd`` must be inside the compiled function.  Compiling the
            # decoder separately and wrapping it with jacfwd from eager mode is
            # unsupported by PyTorch and cannot fuse the derivative graph.
            spec._static_solver = torch.compile(
                _static_solver, mode="reduce-overhead", fullgraph=True,
                dynamic=False)
            spec._static_solver_key = key

        try:
            compile_start = time.perf_counter()
            with torch.enable_grad():
                delta = spec._static_solver(xb, tb)
            if spec._static_solver_key == key and not spec._static_compile_warned:
                elapsed_ms = (time.perf_counter() - compile_start) * 1000.0
                # The first call includes compilation; subsequent calls are
                # still cheap, so log only this one-time event.
                _LOGGER.info(
                    "RTC raw-space static path enabled: shape=%s, selected=%d, "
                    "first compile/run %.1f ms", tuple(xb.shape), int(sel.sum()),
                    elapsed_ms)
                spec._static_compile_warned = True
            return delta
        except Exception as exc:  # noqa: BLE001
            # Unsupported operators, old CUDA/toolchain combinations, or a
            # numerical failure must not disable RTC altogether.  Keep the
            # original eager solver for the remainder of this spec.
            spec._static_compile_failed = True
            spec._static_solver = None
            spec._static_solver_key = None
            _LOGGER.warning(
                "RTC raw-space static path unavailable; falling back to eager (will not retry): %s",
                exc)
            return None

    for b in range(B):
        xb = x0_hat[b].detach().to(torch.float32)
        shape = tuple(xb.shape)

        static_delta = _try_static_correction(
            xb, target[b].detach().to(torch.float32))
        if static_delta is not None:
            if bool(torch.isfinite(static_delta).all()):
                out[b] = static_delta.to(dtype=out.dtype)
                continue
            # A compiled numerical result is not trusted; use the general path
            # below, which has the same finite-value guard as before.

        def _decode_sel(x_flat: torch.Tensor, _shape=shape) -> torch.Tensor:
            """``[rows*C] -> [m_steps, D]``, keeping only constrained action steps (for Jacobian)."""
            a = spec.decode_fn(spec.unnorm(x_flat.reshape(_shape)))
            return a[:n][sel]

        with torch.enable_grad():          # Inference runs under no_grad; re-enable locally here
            a_hat = spec.decode_fn(spec.unnorm(xb))
            if a_hat.shape[0] < n:                        # Degenerate window: skip guidance
                continue
            a_tgt = spec.decode_fn(spec.unnorm(
                target[b].detach().to(torch.float32)))
            if a_tgt.shape[0] < n:
                continue

            # r_S = W ⊙ (a_tgt - a_hat), keeping only constrained steps -> [m_steps, D]
            r_s = (a_tgt[:n] - a_hat[:n]).detach()[sel] * w_sel

            # J_S = ∂(constrained actions)/∂x, shape [m_steps, D, rows*C].
            # The output dimension (typically 56) is smaller than the input
            # window dimension (typically 288), so forward-mode jacfwd runs
            # faster on this decoder than generic reverse-mode batching in
            # functional.jacobian. Keep compatibility fallback for older PyTorch
            # without torch.func.
            x_flat = xb.reshape(-1)
            if _torch_func_jacfwd is not None:
                j_s = _torch_func_jacfwd(_decode_sel)(x_flat)
            else:  # pragma: no cover - exercised only on old PyTorch
                j_s = torch.autograd.functional.jacobian(
                    _decode_sel, x_flat, vectorize=True,
                    create_graph=False, strict=False)

        # Weights enter r_S only, NOT J_S. Multiplying both sides by W cancels
        # the weights completely: in the linear case J = diag(s), setting
        # J_S = diag(w·s) yields
        #     δ = diag(ws)·diag((ws)²)^{-1}·[w·s·(target-x)] = target - x
        # where w drops out and the soft region collapses to a hard constraint.
        # W specifies how strongly each step should match the target, so it belongs on the RHS.
        j_s = j_s.reshape(-1, j_s.shape[-1])              # [m_S, n_x]
        r_s = r_s.reshape(-1)                             # [m_S]

        gram = j_s @ j_s.transpose(0, 1)                  # [m_S, m_S]
        m_s = gram.shape[0]
        # Scale λ by the mean diagonal entry of gram: invariant to overall scale
        # of J, acting as a lower bound on the relative condition number.
        lam = float(spec.lambda_rel) * float(
            torch.diagonal(gram).mean().clamp_min(0.0))
        if lam <= 0.0:
            lam = 1e-12
        gram = gram + lam * torch.eye(m_s, device=gram.device, dtype=gram.dtype)

        try:
            # gram is symmetric positive definite (after adding λI); Cholesky is fastest and most stable
            y = torch.cholesky_solve(
                r_s.unsqueeze(-1), torch.linalg.cholesky(gram))
        except Exception:                                 # noqa: BLE001
            # Under extreme conditioning Cholesky may fail; fall back to lstsq
            # (skipping guidance beats wrong values, but lstsq still yields a meaningful solution)
            y = torch.linalg.lstsq(gram, r_s.unsqueeze(-1)).solution

        delta = (j_s.transpose(0, 1) @ y).reshape(shape)
        if not bool(torch.isfinite(delta).all()):
            continue                                      # Numerical blow-up: skip guidance on this step
        out[b] = delta.to(dtype=out.dtype)
    return out


def prefix_weights_from_times(
    times,
    *,
    inference_delay: float,
    execution_horizon: float,
    schedule: Union[str, RTCAttentionSchedule] = RTCAttentionSchedule.EXP,
    dtype: torch.dtype = torch.float32,
    device=None,
) -> torch.Tensor:
    """Compute prefix weights from **time coordinates**, supporting arbitrary (including non-uniform) time grids.

    Args:
        times: ``[rows]`` or ``[B, rows]`` giving the time coordinate of each
            row in action steps / video frames, with 0 = current observation.
            For equally spaced action chunks pass ``[0, 1, ..., rows-1]``; for
            BSP windows pass each knot's time relative to the current
            observation (leading extension knots are negative).
        inference_delay: Rows with time coordinate < this value have weight 1 (hard constraint).
        execution_horizon: Rows with time coordinate >= this value have weight 0 (completely free).
        schedule: Decay shape in the intermediate region; see :class:`RTCAttentionSchedule`.

    Returns:
        Weight tensor of the same shape as ``times`` with values ∈ [0, 1].

    Alignment with lerobot's ``RTCProcessor.get_prefix_weights``: that
    implementation assigns ``linspace(1, 0, n+2)[1:-1]`` (open at both ends) to
    integer rows in ``[start, end)``, which is equivalent to the continuous form:

        w_lin(t) = clamp((end - t) / (end - start + 1), 0, 1)

    matching bit-for-bit on integer grids (including leading 1s for ``t < start``
    and trailing 0s for ``t >= end``, handled naturally by clamping without
    piecewise concatenation). The ``+1`` in the denominator represents the time
    span of one action step, keeping units consistent on continuous time grids.
    ``EXP`` uses the same ``w * expm1(w) / (e - 1)`` transform.

    Rows with ``t < 0`` (leading BSP extension knots) fall in ``t < start`` and
    receive weight 1, which is desired: those control points describe already
    executed motion that the new prediction must stay consistent with.
    """
    schedule = RTCAttentionSchedule.parse(schedule)
    t = torch.as_tensor(times, dtype=dtype, device=device)
    start = float(inference_delay)
    end = float(execution_horizon)
    # Match lerobot: clamp delay to horizon so the hard-constrained region does
    # not override the free region with contradictory semantics.
    start = min(start, end)

    if schedule is RTCAttentionSchedule.ZEROS:
        return (t < start).to(dtype)
    if schedule is RTCAttentionSchedule.ONES:
        return (t < end).to(dtype)

    denom = end - start + 1.0                      # Offset by one action step's time span
    w = ((end - t) / denom).clamp(0.0, 1.0)
    if schedule is RTCAttentionSchedule.EXP:
        w = w * torch.expm1(w) / (math.e - 1.0)
    return w


def shift_prefix_equal_spaced(
    prev_action: torch.Tensor,
    executed_steps: int,
    rows: int,
    *,
    inference_delay: float = 0.0,
    execution_horizon: float = 10.0,
    schedule: Union[str, RTCAttentionSchedule] = RTCAttentionSchedule.EXP,
    n_hard: Optional[int] = None,
    n_soft: Optional[int] = None,
) -> RTCPrefix:
    """Shift prefix for equally spaced action chunks by dropping the first ``executed_steps`` executed steps.

    This is the original RTC setting. The previous prediction gives
    ``prev_action[j]`` = the action j steps after the previous observation; the
    current observation occurs ``executed_steps`` later, so step i now matches
    step ``i + executed_steps`` from the previous chunk. Missing tail rows are
    padded with 0 and assigned weight 0 (no prefix info is available there, so
    the model must stay free rather than treating 0 as a zero target action).

    Current LIBERO / RoboCasa actions are per-step deltas (xyz/axis-angle are
    increments; gripper is absolute open/close), whose semantics do not change
    under time shifts, so simple slicing suffices without re-anchoring the
    coordinate frame. For absolute pose actions, re-anchoring to the new base
    would be required (cf. lerobot's ``reanchor_relative_rtc_prefix``, which
    performs the inverse).

    Args:
        prev_action: ``[T_prev, D]``, previously predicted action sequence (in model output / normalized space).
        executed_steps: Number of action steps actually executed between observations.
        rows: Number of rows in the current denoising tensor (``action_horizon``).
        n_hard / n_soft: When provided, switch to **row-based** weights (first
            ``n_hard`` rows hard-constrained, next ``n_soft`` rows soft-decayed,
            rest 0), ignoring ``inference_delay`` / ``execution_horizon``. On an
            equally spaced grid row index equals step count, so both forms are
            equivalent, but row counts are more direct ("4 hard, 4 soft") and
            avoid off-by-one confusion from the ``+1`` offset in horizon.

    Returns:
        :class:`RTCPrefix` with ``target`` of shape ``[rows, D]``.
    """
    prev_action = torch.as_tensor(prev_action)
    if prev_action.ndim != 2:
        raise ValueError(
            f"prev_action must have shape [T_prev, D], got {tuple(prev_action.shape)}")
    executed_steps = max(int(executed_steps), 0)
    rows = int(rows)
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")

    avail = prev_action[executed_steps:][:rows]                   # [n, D]
    n = int(avail.shape[0])
    target = prev_action.new_zeros((rows, prev_action.shape[-1]))
    if n > 0:
        target[:n] = avail

    if n_hard is not None or n_soft is not None:
        weights = prefix_weights_by_rows(
            rows, n_hard=int(n_hard or 0), n_soft=int(n_soft or 0),
            start_row=0, schedule=schedule)
    else:
        times = torch.arange(rows, dtype=torch.float32)
        weights = prefix_weights_from_times(
            times, inference_delay=inference_delay,
            execution_horizon=execution_horizon, schedule=schedule)
    if n < rows:                                                 # Tail with no prefix information
        weights[n:] = 0.0
    return RTCPrefix(target=target, weights=weights.to(prev_action.dtype),
                     valid_rows=n)


def _bsp_shift_rows(rel_times, executed_steps: float, n_before: int,
                    *, tol: float = 1e-3) -> int:
    """Row shift of a BSP window after advancing the observation by ``executed_steps`` frames.

    A BSP window is a sliding window over a shared global knot sequence, where
    row m corresponds to global knot index ``anchor + m``. When the observation
    advances and the anchor shifts by ``s``, row m of the new window maps to
    row ``m + s`` of the previous window.

    Under the bsp3 span convention ``rel[n_before] <= 0 < rel[n_before + 1]``,
    the window advances by one row for each strictly future knot crossed:

        ``s = #{j >= n_before + 1 : rel[j] <= executed_steps}``

    The episode endpoint is repeated at the tail of the window and does not
    constitute multiple traversable spans. When tail repetition is detected,
    only knots before the endpoint are counted; at the endpoint itself, the
    data side reuses the last span, matching the final-frame special case.

    ``tol`` absorbs numerical noise in predicted knot times: col 0 drifts by
    ~1e-2 across normalization / bf16 round-trips, whereas knot spacing is at
    least 1, so leaving boundary tolerance is more robust than a hard check.

    Returning ``s == rows`` means ``executed_steps`` has moved past the entire
    time span of the old window -- no knots remain beyond the current timestamp,
    so **no prefix is available**. The caller must zero out all weights instead
    of constraining with stale rows. This is not merely theoretical: a BSP
    window covers a finite future (legacy rows=19 windows empirically reach
    ~15 frames), and knot counts saturate before the span is exhausted, so we
    must explicitly check the furthest knot time ``rel[-1]``; otherwise ``d=20``
    would silently reuse the last 3 stale rows (times 13/14/15) as future
    constraints, which empirically drops bit-exact match rate from 98% to 0%.
    """
    rel = torch.as_tensor(rel_times, dtype=torch.float64).reshape(-1)
    rows = int(rel.numel())
    if rows == 0:
        return 0
    b = min(int(n_before), rows - 1)
    d = float(executed_steps)
    # Furthest timestamp covered by the old window; past this, no knots remain in the future.
    if d > float(rel[-1]) + tol:
        return rows
    future = rel[b + 1:]
    if future.numel() == 0:
        return 0

    # Tail padding repeats the episode endpoint. It contributes no extra spans,
    # so remove the whole repeated endpoint block from the shift count.
    last = future[-1]
    trailing_endpoint = int((future >= last - tol).sum().item())
    if trailing_endpoint > 1:
        future = future[:-trailing_endpoint]
    s = int((future <= d + tol).sum().item())
    return min(s, rows)


def _bsp_obs_anchor_row(rel_frames, n_valid: int, degree: int) -> int:
    """Locate the row in the re-anchored window where the observation timestamp (=0) falls.

    ``rel_frames`` contains knot times (in frames) with ``executed_steps``
    **already subtracted**, so the observation timestamp is 0. Picking the row
    minimizing ``|rel|`` is resilient to prediction noise (~1e-2 across
    normalization / bf16 round-trips): a knot that should be 0 but drifts to
    -0.001 would shift a searchsorted boundary off by one row, whereas nearest
    matching is immune to such jitter.

    Falls back to ``degree`` (the canonical obs row in bsp3 layout) when no
    valid rows exist.
    """
    n_valid = int(n_valid)
    if n_valid <= 0:
        return int(degree)
    rel = torch.as_tensor(rel_frames, dtype=torch.float64).reshape(-1)[:n_valid]
    return int(torch.argmin(rel.abs()).item())


def _bsp_hard_rows_for_frames(rel_frames, n_valid: int, degree: int,
                              n_hard_frames: int) -> int:
    """Determine how many leading rows must be hard-constrained to freeze the first ``n_hard_frames`` decoded actions.

    ``rel_frames`` contains **re-anchored** knot times (in frames, obs = 0),
    and ``n_valid`` is the number of valid rows. Returns separate hard row
    counts for the time column and control-point columns (see Returns).

    This follows from B-spline local support. Under bsp3 layout,
    ``decode_action_bsp_legacy_window`` evaluates
    ``BSpline(knots=t, c=coeff[:rows-(degree+1)], k=degree)``. When tau lies in
    the knot span ``knots[i] <= tau < knots[i+1]``:

    - **Control points** only use ``c[i-degree .. i]``, so window rows ``[0, i]`` suffice;
    - **Knot times** require ``knots[i-degree .. i+degree+1]`` because the
      Cox-de Boor denominator for a degree-k basis spans k+1 intervals, making
      basis support ``degree`` knots wider than control-point support.

    Since each window row holds both (col 0 = knot time, col 1: = control
    points), per-row weights cannot freeze only half a row and must take the
    wider span:

        i3   = max{ i : knots[i] <= n_hard_frames - 1 }
        rows = i3 + 1 + degree

    Empirically (real parquet, 490 cases x perturbation 0.05): ``+degree`` gives
    100% bit-exact preservation on the first N steps, ``+degree-1`` drops to
    61%, and ``+0`` drops to 0% (error ~1e-2, same order as perturbation). The
    ``+degree`` term is necessary, not conservative padding.

    tau is sampled at integer offsets from obs (``taus = 0, 1, ...``), so the
    first n actions correspond to ``tau <= n - 1``.

    Returns ``(0, 0)`` when ``n_hard_frames <= 0`` (no hard constraint), and
    falls back to ``(2*degree+1, degree+1)`` (obs row and its support) when no
    valid rows exist.

    Returns:
        ``(n_time_rows, n_ctrl_rows)`` -- numbers of rows to freeze for the time
        column (col 0) and control-point columns (col 1:), respectively.
        Splitting them is a meaningful optimization: control points need only
        ``i3 + 1`` rows (``degree`` fewer than the time column), and the actual
        action degrees of freedom live in the control points. For degree=3 and
        n_hard_frames=4, freezing 8 time rows / 5 control-point rows still keeps
        the first 4 steps bit-exact (490/490) while freeing 3 control-point rows.
    """
    n_hard_frames = int(n_hard_frames)
    degree = int(degree)
    if n_hard_frames <= 0:
        return 0, 0
    n_valid = int(n_valid)
    if n_valid <= 0:
        return 2 * degree + 1, degree + 1
    rel = torch.as_tensor(rel_frames, dtype=torch.float64).reshape(-1)[:n_valid]
    # Predicted knot times may be slightly non-monotonic (matches running-max fix in the decoder)
    rel = torch.cummax(rel, dim=0).values
    tau_last = float(n_hard_frames - 1)
    # i3 = last index with knots[i] <= tau_last; tol absorbs prediction noise (~1e-2)
    le = (rel <= tau_last + 1e-3)
    if not bool(le.any()):
        # Entire window is after tau_last (obs is at the start): freeze at least the obs row's support
        return min(2 * degree + 1, n_valid), min(degree + 1, n_valid)
    i3 = int(torch.nonzero(le, as_tuple=False)[-1].item())
    return min(i3 + 1 + degree, n_valid), min(i3 + 1, n_valid)


def _bsp_per_element_weights(
    rows: int,
    n_cols: int,
    *,
    n_time_rows: int,
    n_ctrl_rows: int,
    n_soft: int,
    schedule: Union[str, RTCAttentionSchedule],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-element BSP prefix weights ``[rows, n_cols]`` with distinct hard widths for time and control points.

    Freezes ``n_time_rows`` rows on col 0 (knot time) and ``n_ctrl_rows`` rows
    on cols 1: (control points); see the support derivation in
    :func:`_bsp_hard_rows_for_frames`. The soft region extends ``n_soft`` rows
    past each hard end using ``schedule`` (same curve family as the per-row
    version).
    """
    time_w = prefix_weights_by_rows(
        rows, n_hard=n_time_rows, n_soft=n_soft, start_row=0,
        schedule=schedule, dtype=dtype)
    ctrl_w = prefix_weights_by_rows(
        rows, n_hard=n_ctrl_rows, n_soft=n_soft, start_row=0,
        schedule=schedule, dtype=dtype)
    w = ctrl_w.unsqueeze(-1).repeat(1, n_cols)
    w[:, 0] = time_w
    return w


def shift_prefix_bsp_abs_time(
    prev_window: torch.Tensor,
    executed_steps: float,
    rows: int,
    *,
    degree: int = 3,
    inference_delay: float = 0.0,
    execution_horizon: float = 10.0,
    schedule: Union[str, RTCAttentionSchedule] = RTCAttentionSchedule.EXP,
    time_col_scale: float = 1.0,
    time_col_offset: float = 0.0,
    n_hard_past: Optional[int] = None,
    n_hard_future: Optional[int] = None,
    n_hard_frames: Optional[int] = None,
    n_soft: Optional[int] = None,
) -> RTCPrefix:
    """Shift prefix for a BSP legacy window by re-anchoring knot times from the previous to the current observation.

    In a legacy window, col 0 stores **absolute knot times relative to the
    observation** (obs = 0, leading extension knots < 0), and cols 1: store
    control points. Conversion has two steps:

    1. **Time re-anchoring**: subtract ``executed_steps`` from col 0 to convert
       from "relative to previous obs" to "relative to current obs". Control
       points themselves stay unchanged -- they describe the same spatial curve
       regardless of observation time (current task actions are per-step deltas,
       whose curves are invariant to time shifts).
    2. **Row re-alignment**: model output rows follow a fixed layout (the first
       ``degree`` rows are extension knots and the observation sits near row
       ``degree``). Once the observation advances, unique knots that now lie
       before the current observation no longer belong to the future part of
       the new window, so rows are shifted left by ``s`` (computed by
       :func:`_bsp_shift_rows` following the dataset chunk advancement rule).
       The ``s`` vacated tail rows carry no prefix info and get weight 0.

    Weights are computed from the re-anchored col 0 (true time coordinates)
    rather than row indices -- because knot spacing is adaptive, the same row
    index can differ by several frames across windows, so row-based decay would
    make the constrained future duration drift with knot density. Leading
    extension knots have negative times and fall in the hard-constrained region
    (weight 1), as desired: they represent already executed motion that the new
    prediction must remain consistent with.

    Args:
        prev_window: ``[rows_prev, C]``, previous model output raw window (in
            **model output space**, i.e., normalized).
        executed_steps: Number of action steps (frames) actually executed between observations.
        rows: Number of rows in the current denoising tensor.
        degree: Spline degree; under bsp3 layout, equals the number of extension
            knots on each side and the observation row index ``n_before``.
        time_col_scale / time_col_offset: Linear coefficients mapping col 0 from
            model output space to frames via ``frames = raw * scale + offset``.
            Normalization compresses the time column to [-1, 1], so
            ``executed_steps`` must be transformed before subtraction; here we
            subtract in frame units and map back (equivalent and needs only scale).
            Defaults 1.0 / 0.0 assume col 0 is already in frames.
        n_hard_past / n_hard_future / n_soft: When provided, switch to
            **row-based weights anchored at the obs knot row**, ignoring
            ``inference_delay`` / ``execution_horizon``:

                j           = row whose re-anchored col 0 is closest to 0 (obs knot row)
                hard region = [j - n_hard_past, j + n_hard_future - 1]
                soft region = the immediately following n_soft rows

            ``n_hard_future`` **includes j itself** (j is the first knot from now), so:

                hard rows   = n_hard_past + n_hard_future
                guided rows = n_hard_past + n_hard_future + n_soft

            Example: ``n_hard_past=3, n_hard_future=7, n_soft=4`` -> 10 hard rows,
            14 guided rows total. Including j in ``n_hard_future`` rather than
            counting j separately matches the natural phrasing "next N knots"
            (j is the first controllable point from now) and avoids off-by-one
            errors at call sites.
        n_hard_frames: When provided, **takes precedence over**
            ``n_hard_past`` / ``n_hard_future`` and defines the hard region by
            how many decoded action steps to freeze (see :func:`_bsp_hard_rows_for_frames`):

                hard region = rows [0, i3], where i3 = max{i : knots[i] <= n_hard_frames - 1}
                soft region = the immediately following n_soft rows

            Guarantees the first ``n_hard_frames`` decoded actions match the
            previous prediction bit-for-bit. Compared to specifying knot row
            counts, this fixes the constrained **time span** rather than row
            count -- since knot spacing is adaptive, the same row count can span
            7-24 frames across windows, and an uncontrolled span can suppress
            new observations over an entire segment.

            Why row-based rather than time-based: because BSP knot spacing is
            adaptive, "next 4 frames" maps to a variable number of rows, whereas
            window rows are the model's native output units; row-based
            specification is both direct and immune to knot-time prediction
            noise. Anchoring j via "closest to 0" instead of a searchsorted
            boundary ensures a knot predicted as -0.001 instead of 0 does not
            shift the entire constrained region off by one row.

    Returns:
        :class:`RTCPrefix` with ``target`` of shape ``[rows, C]`` (including re-anchored col 0).
    """
    prev_window = torch.as_tensor(prev_window)
    if prev_window.ndim != 2:
        raise ValueError(
            f"prev_window must have shape [rows_prev, C], got {tuple(prev_window.shape)}")
    rows = int(rows)
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")
    if abs(float(time_col_scale)) < 1e-12:
        raise ValueError(f"time_col_scale cannot be 0, got {time_col_scale}")
    # col 0 -> frame units
    rel_frames = prev_window[:, 0].to(torch.float64) * float(time_col_scale) \
        + float(time_col_offset)
    s = _bsp_shift_rows(rel_frames, executed_steps, n_before=degree)

    target = prev_window.new_zeros((rows, prev_window.shape[-1]))
    shifted = prev_window[s:][:rows]
    n = int(shifted.shape[0])
    if n == 0:                        # executed_steps moved past the entire previous window; no prefix available
        return RTCPrefix(target=target,
                         weights=target.new_zeros(rows), valid_rows=0)
    target[:n] = shifted

    # Re-anchor col 0: subtract executed_steps in frame units, then map back to model output space
    new_frames = rel_frames[s:][:n] - float(executed_steps)
    target[:n, 0] = ((new_frames - float(time_col_offset)) / float(time_col_scale)
                     ).to(target.dtype)

    by_rows = (n_hard_past is not None or n_hard_future is not None
               or n_hard_frames is not None or n_soft is not None)
    if by_rows:
        if n_hard_frames is not None:
            # Determine hard rows by how many decoded action steps to freeze: from row 0
            # through the knot row covering tau=n_hard_frames-1. start is always 0 because
            # leading extension rows also participate in evaluating those steps. Time and
            # control-point columns need different widths, producing per-element weights.
            n_time_rows, n_ctrl_rows = _bsp_hard_rows_for_frames(
                new_frames, n, degree, int(n_hard_frames))
            weights = _bsp_per_element_weights(
                rows, int(prev_window.shape[-1]),
                n_time_rows=n_time_rows, n_ctrl_rows=n_ctrl_rows,
                n_soft=int(n_soft or 0), schedule=schedule)
        else:
            j = _bsp_obs_anchor_row(new_frames, n, degree)
            n_past = int(n_hard_past or 0)
            n_fut = int(n_hard_future or 0)
            start = max(j - n_past, 0)
            # hard = [j - n_past, j + n_fut - 1], with n_fut including j itself.
            # When start is clamped at 0 (fewer than n_past rows precede j), the hard region shortens accordingly.
            n_hard_rows = max((j + n_fut) - start, 0)
            weights = prefix_weights_by_rows(
                rows, n_hard=n_hard_rows, n_soft=int(n_soft or 0),
                start_row=start, schedule=schedule)
    else:
        times = torch.zeros(rows, dtype=torch.float32)
        times[:n] = new_frames.to(torch.float32)
        weights = prefix_weights_from_times(
            times, inference_delay=inference_delay,
            execution_horizon=execution_horizon, schedule=schedule)
    if n < rows:                                                 # Tail with no prefix information
        weights[n:] = 0.0
    return RTCPrefix(target=target, weights=weights.to(prev_window.dtype),
                     valid_rows=n)


def prefix_weights_by_rows(
    rows: int,
    *,
    n_hard: int,
    n_soft: int,
    start_row: int = 0,
    schedule: Union[str, RTCAttentionSchedule] = RTCAttentionSchedule.EXP,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Specify hard / soft constrained regions directly by **row count**, bypassing time coordinates.

    Complements :func:`prefix_weights_from_times`:

    - ``prefix_weights_from_times`` derives weights from time coordinates (frames),
      suited for physical-time specifications like "constrain the next N frames";
      under BSP, adaptive knot spacing makes the row count for a fixed duration vary.
    - This function explicitly states how many rows are hard vs. soft, suited for
      **representation-structure** specifications such as "hard-constrain a few
      rows before and after the obs knot row". Window rows are the model's native
      output units, making row-based specification more direct and immune to
      knot-time prediction noise.

    Args:
        rows: Length of the weight vector (= number of rows in the denoising tensor).
        n_hard: Number of rows starting at ``start_row`` assigned weight 1 (hard constraint).
        n_soft: Number of immediately following rows with soft decay according to
            ``schedule`` (from near 1 down to near 0).
        start_row: Starting row of the hard region; earlier rows have weight 0.
            Typically ``max(j - n_before, 0)`` for BSP (j = obs knot row) and 0
            for equally spaced grids.
        schedule: Soft-region decay shape. ``ONES`` sets the soft region to 1
            (extending the hard region); ``ZEROS`` omits the soft region.

    Returns:
        Weight tensor of shape ``[rows]`` with values ∈ [0, 1].

    Soft-region values belong to the same curve family as
    ``prefix_weights_from_times``: the i-th soft row (0-indexed) receives
    ``w = (n_soft - i) / (n_soft + 1)``, i.e., the open-ended sequence
    ``linspace(1, 0, n_soft + 2)[1:-1]``, with ``EXP`` additionally applying
    ``w * expm1(w) / (e - 1)``. Thus the schedule semantics are consistent across
    both interfaces.
    """
    schedule = RTCAttentionSchedule.parse(schedule)
    rows = int(rows)
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")
    n_hard = max(int(n_hard), 0)
    n_soft = max(int(n_soft), 0)
    start_row = max(int(start_row), 0)

    w = torch.zeros(rows, dtype=dtype)
    hard_end = min(start_row + n_hard, rows)
    if start_row < rows:
        w[start_row:hard_end] = 1.0

    if schedule is RTCAttentionSchedule.ZEROS or n_soft == 0:
        return w
    soft_end = min(hard_end + n_soft, rows)
    if hard_end >= soft_end:
        return w
    if schedule is RTCAttentionSchedule.ONES:
        w[hard_end:soft_end] = 1.0
        return w
    # Same curve family as prefix_weights_from_times: linspace(1, 0, n_soft+2)[1:-1]
    lin = torch.linspace(1.0, 0.0, n_soft + 2, dtype=dtype)[1:-1]
    lin = lin[: soft_end - hard_end]
    if schedule is RTCAttentionSchedule.EXP:
        lin = lin * torch.expm1(lin) / (math.e - 1.0)
    w[hard_end:soft_end] = lin
    return w


def rtc_guidance_weight(sigma: float, max_guidance_weight: float) -> float:
    """Time-dependent RTC guidance weight ``beta(sigma)`` (sigma = flow-matching noise level).

    Follows the closed form from the reference implementation: with ``tau = 1 - sigma``,

        c        = (1 - tau) / tau            = sigma / (1 - sigma)
        inv_r2   = ((1-tau)^2 + tau^2) / (1-tau)^2
        beta     = min(c * inv_r2, max_guidance_weight)

    Simplifying yields ``beta(sigma) = (sigma^2 + (1-sigma)^2) / (sigma * (1-sigma))``,
    a U-shaped curve with minimum at sigma=0.5 (beta=2): early in denoising
    (sigma -> 1, pure noise) it pulls the trajectory strongly toward the prefix,
    relaxes mid-way to give the model freedom, and tightens again near the end
    (sigma -> 0) to ensure prefix alignment. Both endpoints diverge and are
    clamped by ``max_guidance_weight``.
    """
    s = float(sigma)
    denom = s * (1.0 - s)
    if not math.isfinite(denom) or abs(denom) < 1e-12:
        return float(max_guidance_weight)
    beta = (s * s + (1.0 - s) * (1.0 - s)) / denom
    if not math.isfinite(beta):
        return float(max_guidance_weight)
    return min(beta, float(max_guidance_weight))


def rtc_denoise_step(
    x_t: torch.Tensor,
    sigma: float,
    denoise_fn: Callable[[torch.Tensor], torch.Tensor],
    prefix: Optional[RTCPrefix],
    *,
    max_guidance_weight: float = 10.0,
    raw_space: Optional[RTCRawSpaceSpec] = None,
) -> torch.Tensor:
    """Apply RTC prefix guidance to one flow-matching denoising step and return the guided velocity.

    Args:
        x_t: ``[B, rows, D]``, current noisy action tensor.
        sigma: Noise level ∈ [0, 1] for this step (FastWAM's ``timestep / num_train_timesteps``).
        denoise_fn: Base velocity predictor ``x_t -> v_t`` (model forward pass).
        prefix: Prefix constraint; when ``None``, degrades to unguided denoising and returns ``v_t``.
        max_guidance_weight: Upper bound on guidance weight.
        raw_space: When provided, compute the correction in **raw action space**
            (see :class:`RTCRawSpaceSpec`): differentiably decode both ``x_0hat``
            and ``prefix.target`` into actions, weight in action space, and pull
            back to window space via the Jacobian solve. In this mode
            ``prefix.weights`` is unused (weights come from ``raw_space.n_hard``
            / ``n_soft`` in action steps); only ``prefix.target`` and
            ``is_empty`` are used.

    Returns:
        ``v_guided`` with the same shape and dtype as ``v_t``.

    Implementation note -- why there is no ``autograd.grad`` here:

    The guidance direction is the gradient w.r.t. ``x_t`` of the inpainting
    objective ``0.5 * ||W (target - x_0hat)||^2``, where ``x_0hat = x_t - sigma * v_t``.
    An exact computation requires ``(d x_0hat / d x_t)^T``, including the model
    Jacobian ``-sigma * dv/dx``, which would backpropagate through the entire MoT.
    Here we use the same approximation ``d x_0hat / d x_t = I`` that the reference
    implementation **actually runs with**, so the correction is just the weighted error:

        correction = W * (target - x_0hat)
        v_guided   = v_t + beta(sigma) * correction

    Note: lerobot's ``RTCProcessor.denoise_step`` invokes ``torch.autograd.grad``,
    but it calls ``x_t.requires_grad_(True)`` only after ``v_t = denoiser(x_t)``,
    so ``x_t`` is not a gradient-requiring leaf in ``v_t``'s graph and
    ``d x_0hat / d x_t`` collapses to the identity -- empirically on a nonlinear
    denoiser, ``correction`` matches the weighted error bit-for-bit (max abs diff = 0.0).
    This implementation therefore matches its runtime behavior while avoiding
    unnecessary graph construction and backprop on every step.

    The sign is **minus**, matching the reference implementation. Because
    ``x_0hat = x_t - sigma * v``:

        x_0hat_new = x_t - sigma * (v - beta * corr)
                   = x_0hat + sigma * beta * (target - x_0hat)

    moving the clean-sample estimate toward ``target``. Meanwhile, FastWAM's
    update is ``x <- x + delta * v`` with ``delta = sigma_next - sigma < 0``,
    so ``-delta * beta * corr = |delta| * beta * corr``, also moving the noisy
    tensor toward ``target``. Both directions agree, making the sign unique.
    """
    v_t = denoise_fn(x_t)
    if prefix is None:
        return v_t

    beta = rtc_guidance_weight(sigma, max_guidance_weight)
    if beta == 0.0:
        return v_t

    target = prefix.target
    weights = prefix.weights
    per_element = bool(getattr(prefix, "per_element", False))
    if target.ndim == 2:
        target = target.unsqueeze(0)
    # Add batch axis for both per-row weights [rows] and per-element weights [rows, D]
    if weights.ndim == (2 if per_element else 1):
        weights = weights.unsqueeze(0)
    if target.shape[-2:] != x_t.shape[-2:]:
        raise ValueError(
            f"RTC prefix target shape {tuple(target.shape)} does not match "
            f"denoising tensor {tuple(x_t.shape)} in (rows, D).")

    # Compute the correction in float32: FastWAM inference uses bf16 (7-bit
    # mantissa / 8-bit significand), whereas target and x_0hat are often very
    # close; subtracting directly in bf16 wipes out small differences, and
    # multiplying by beta (up to 10x) amplifies quantization error. The forward
    # pass remains bf16; only this residual step runs in higher precision.
    tgt32 = target.to(device=x_t.device, dtype=torch.float32)
    x32 = x_t.to(torch.float32)
    v32 = v_t.to(torch.float32)

    # x_0hat = x_t - sigma * v_t (clean-sample estimate under FastWAM scheduler)
    x0_hat = x32 - float(sigma) * v32

    if raw_space is not None:
        # Raw action space: minimum-norm solution to J_S δ = W ⊙ (a_tgt - a_hat).
        # prefix.weights is unused on this path (weights are per action step; see RTCRawSpaceSpec).
        correction = _rtc_raw_space_correction(x0_hat, tgt32, raw_space)
    else:
        w32 = weights.to(device=x_t.device, dtype=torch.float32)
        if not per_element:
            w32 = w32.unsqueeze(-1)   # [B, rows] -> [B, rows, 1], broadcast across channels
        correction = (tgt32 - x0_hat) * w32
    return (v32 - beta * correction).to(dtype=v_t.dtype)
