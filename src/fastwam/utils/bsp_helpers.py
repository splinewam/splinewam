"""B-spline trajectory helpers."""

import numpy as np
from scipy.interpolate import BSpline, make_lsq_spline, generate_knots

DEFAULT_DEGREE = 3              # cubic B-spline
SUPPORTED_DEGREES = (3,)
BSPLINE_HORIZON_OFFSET = DEFAULT_DEGREE


def validate_bspline_degree(degree) -> int:
    """Return ``degree`` as an int, or raise if FITPACK cannot fit it."""
    k = int(degree)
    if k not in SUPPORTED_DEGREES:
        raise ValueError(
            f"B-spline degree must be one of {SUPPORTED_DEGREES}, got {degree!r}")
    return k


def bspline_horizon_from_num_frames(num_frames: int,
                                    degree: int = DEFAULT_DEGREE) -> int:
    """Return the fixed window length ``num_frames + degree``.

    The window then holds ``num_frames - 1`` strictly future knots and
    ``num_frames - 1`` control points for every degree; only the ``degree + 1``
    leading boundary-support knots change.
    """
    return int(num_frames) + validate_bspline_degree(degree)


def min_decodable_rows(degree: int = DEFAULT_DEGREE) -> int:
    """Smallest window prefix whose valid domain reaches past the observation.

    The valid domain is ``[t[k], t[rows-k-1]]`` and ``t[k+1]`` is the first
    future knot, so ``rows - k - 1 >= k + 1``. Cubic gives the historical 8.
    """
    return 2 * (validate_bspline_degree(degree) + 1)


def check_bsp_window_layout(knot_times, degree: int = DEFAULT_DEGREE,
                            tolerance: float = 1e-4) -> bool:
    """Whether one window's knot column matches the degree-``degree`` layout.

    A window built for degree k has ``t[0:k+1] <= 0 < t[k+1]``, except at the
    final episode frame where ``t[k+1:] == 0``. A window built for another
    degree violates this (its first future knot sits at a different row), so the
    check catches a column/degree mismatch that the row count alone cannot when
    the stored window is longer than the trained horizon.
    """
    t = np.asarray(knot_times, dtype=np.float64).reshape(-1)
    k = validate_bspline_degree(degree)
    if t.size < k + 2:
        return False
    if t[k] > tolerance:
        return False
    return bool(t[k + 1] > tolerance or np.all(np.abs(t[k + 1:]) <= tolerance))


class ScipyBSplineCompression:
    """Adaptively fit a B-spline to a trajectory.

    Given an array of shape ``[T, D]``, fit a single B-spline (shared knot
    vector across the D dims), iteratively inserting knots where the
    reconstruction error is largest until the error stays within ``max_error``
    (FITPACK-style, paper Sec. 4 / Algorithm 1). Knots end up dense in
    high-curvature regions and sparse in smooth ones.
    """
    def __init__(self, degree=DEFAULT_DEGREE):
        self.degree = validate_bspline_degree(degree)
        self.spline = None
        self.knots = None

    def compress(self, data, max_error=0.01, verbose=False, s=1e-12):
        """Adaptive fit: insert knots where the error is largest until within tolerance.

        Args:
            data: [T, D] trajectory sampled at integer timesteps 0..T-1.
            max_error: max allowed |reconstruction - data| in action units.
            s: smoothing factor handed to scipy's knot generator.
        Returns:
            The chosen knot vector (also stored on self.knots / self.spline).
        """
        data = np.asarray(data, dtype=np.float64)
        t = np.arange(len(data), dtype=np.float64)  # parameterize by timestep index
        last_knots = None
        last_error = None
        for knots in generate_knots(t, data, k=self.degree, s=s):
            spl = make_lsq_spline(t, data, knots, k=self.degree)
            pred_data = spl(t)
            last_error = float(np.abs(pred_data - data).max())
            last_knots = knots
            if last_error < max_error:
                self.knots = knots
                self.spline = spl
                break
        if self.knots is None:
            # No knot vector hit the budget: keep the most accurate one we saw.
            print(
                f'Falling back to minimum-error B-spline. '
                f'max_error={max_error}, achieved_error={last_error}'
            )
            self.knots = last_knots
            self.spline = make_lsq_spline(t, data, self.knots, k=self.degree)
        if verbose:
            unique_knots = max(np.unique(self.knots).size, 1)
            print('compression ratio:', len(t) / unique_knots)
        return self.knots


def bsp_abs_window_frame_offsets(window, degree=DEFAULT_DEGREE):
    """Integer video-frame offsets from a BSP window whose col 0 stores
    obs-relative ABSOLUTE knot times (legacy / abst format).

    For degree k, rows 0..k are non-positive and row k+1 is the first strictly
    future knot (except at the final episode frame, where rows k+1 onward
    repeat zero). We take rows ``[k+1:]``, prepend a 0 for the current frame,
    and therefore return exactly ``num_frames`` offsets for a
    ``num_frames + k`` window (cubic: rows ``[4:]`` of ``num_frames + 3``).
    """
    window = np.asarray(window, dtype=np.float64)
    b = validate_bspline_degree(degree)
    knot_times = window[b + 1:, 0]
    future = np.round(knot_times).astype(np.int64)
    future = np.maximum(future, 0)
    offsets = np.concatenate([[0], future])
    return offsets


def _decode_bsp_window(window, degree=DEFAULT_DEGREE):
    """Decode one degree-``degree`` BSP chunk into ``[M, D]`` spline dimensions.

    ``window`` is ``[rows, 1+D]`` as produced by build_action_bsp.py:
    col 0 is the ABSOLUTE knot time relative to the observation time (obs = 0,
    leading extension knots may be negative), cols 1:1+D are control points for
    ALL D dims (the gripper is a plain spline dim here, no ZOH channel).

    The layout has ``degree`` leading extension knots, same-index
    control-point slicing, and valid domain ``[t[k], t[-(k+1)]]`` (cubic:
    ``[t[3], t[-4]]``).

    The builder guarantees ``t[k] <= 0 < t[k+1]`` for non-final observations,
    so the observation action is inside the valid domain and uses the same local
    basis/control points as the full episode spline. At the final frame,
    ``t[k+1:] == 0`` and evaluation at zero uses the domain's right endpoint.

    Sampling uses integer offsets ``tau = 0, 1, ..., floor(t_max)``. Values are
    clipped into the valid domain as a robustness measure for noisy model
    predictions; correctly built parquet windows require no left clipping.
    The gripper channel is sampled from the spline as-is (continuous, no
    thresholding), matching the old project's execution behavior; downstream
    binarization is the caller's choice. Returns ``[M, D]`` float32; a
    degenerate window yields ``[0, D]``.
    """
    window = np.asarray(window, dtype=np.float64)
    degree = validate_bspline_degree(degree)
    rows, ncol = window.shape
    n_dim = ncol - 1
    # Predicted knot times are not structurally monotone (the legacy layout
    # stores absolute times, unlike the delta layout which clamps deltas >= 0);
    # a slightly non-monotone prediction would make BSpline raise. Repair with
    # a running max -- identity on valid (non-decreasing) inputs.
    t = np.maximum.accumulate(window[:, 0])
    coeff = window[:, 1:]

    knots = t
    ctrl = coeff[: rows - (degree + 1)]

    # Tail chunks pad by repeating the last knot; a multiplicity beyond
    # degree+1 is invalid for scipy's BSpline (it silently evaluates to 0 in
    # the affected span), so trim surplus repeats together with the matching
    # trailing control-point rows (keeps len(knots) - len(ctrl) == degree + 1).
    excess = int(np.sum(knots == knots[-1])) - (degree + 1)
    if excess > 0:
        knots = knots[:-excess]
        ctrl = ctrl[:-excess]
    if len(ctrl) < degree + 1:                 # fully degenerate tail chunk
        return np.zeros((0, n_dim), dtype=np.float32)

    t_min = float(knots[degree])
    t_max = float(knots[-(degree + 1)])
    if not np.isfinite(t_min) or not np.isfinite(t_max) or t_max <= t_min:
        return np.zeros((0, n_dim), dtype=np.float32)
    if t_max < 0:                              # chunk entirely behind the obs time
        return np.zeros((0, n_dim), dtype=np.float32)

    spline = BSpline(knots, ctrl, degree, extrapolate=False)
    n_steps = int(np.floor(t_max + 1e-9)) + 1  # taus 0..floor(t_max)
    taus = np.arange(n_steps, dtype=np.float64)
    taus_eval = np.clip(taus, t_min, t_max)
    out = np.asarray(spline(taus_eval), dtype=np.float32)
    return out


def _decode_cubic_bsp3_window(window):
    """Backward-compatible cubic alias of :func:`_decode_bsp_window`."""
    return _decode_bsp_window(window, DEFAULT_DEGREE)


def decode_action_bsp_legacy_window(window, degree=DEFAULT_DEGREE):
    """Decode one ``[t, control...]`` degree-``degree`` window into raw actions."""
    window = np.asarray(window, dtype=np.float64)
    if window.ndim != 2 or window.shape[1] < 2:
        raise ValueError(
            "BSP window must have shape [rows, 1 + action_dim], "
            f"got {window.shape}"
        )
    return _decode_bsp_window(window, degree)


def _cox_de_boor_basis_torch(knots, taus, degree):
    """Differentiable Cox-de Boor basis matrix ``[N, num_basis]``.

    ``knots`` is a 1-D tensor of length ``K`` (already clamped / monotone),
    ``taus`` the ``N`` evaluation points. ``num_basis = K - degree - 1``.
    Gradients flow to BOTH ``knots`` (they sit in the recursion denominators)
    and, downstream, the control points that this matrix multiplies.

    Zero-length knot intervals give 0/0; they are forced to 0 so repeated
    (clamped) knots behave like scipy's.
    """
    import torch

    K = int(knots.shape[0])
    num_basis = K - degree - 1
    N = int(taus.shape[0])

    # Degree-0 indicator: which interval each tau falls into. searchsorted is a
    # hard assignment (non-differentiable), but every higher-order coefficient
    # below is a smooth function of the knots, so gradients still flow -- same
    # trade-off as the learner's collocation matrix.
    span = torch.searchsorted(knots[:-1].contiguous(), taus.contiguous(),
                              right=True) - 1
    span = span.clamp(degree, num_basis - 1)

    n_intervals = K - 1
    B = torch.zeros(N, n_intervals, device=knots.device, dtype=knots.dtype)
    B[torch.arange(N, device=knots.device), span] = 1.0

    for p in range(1, degree + 1):
        n_basis_p = K - 1 - p
        left_denom = knots[p:p + n_basis_p] - knots[:n_basis_p]          # [n_p]
        right_denom = knots[p + 1:p + 1 + n_basis_p] - knots[1:1 + n_basis_p]

        left_num = taus.unsqueeze(-1) - knots[:n_basis_p].unsqueeze(0)   # [N, n_p]
        right_num = knots[p + 1:p + 1 + n_basis_p].unsqueeze(0) - taus.unsqueeze(-1)

        safe_l = torch.where(left_denom.abs() > 1e-10, left_denom,
                             torch.ones_like(left_denom))
        safe_r = torch.where(right_denom.abs() > 1e-10, right_denom,
                             torch.ones_like(right_denom))
        left_coef = torch.where(left_denom.unsqueeze(0).abs() > 1e-10,
                                left_num / safe_l.unsqueeze(0),
                                torch.zeros_like(left_num))
        right_coef = torch.where(right_denom.unsqueeze(0).abs() > 1e-10,
                                 right_num / safe_r.unsqueeze(0),
                                 torch.zeros_like(right_num))
        B = left_coef * B[:, :n_basis_p] + right_coef * B[:, 1:1 + n_basis_p]

    return B


def decode_action_bsp_legacy_window_torch(window, n_steps=None,
                                          degree=DEFAULT_DEGREE):
    """Differentiable torch port of :func:`decode_action_bsp_legacy_window`.

    Same math, same row/knot conventions, but pure torch so gradients reach both
    the control points and the knot-time column. Used by RTC's raw-action-space
    guidance, where the correction has to be pulled back from raw actions to the
    B-spline window through ``d(raw)/d(window)``.

    Args:
        window: ``[rows, 1+D]`` tensor. col 0 = obs-relative ABSOLUTE knot times
            (frames), cols 1: = control points. Must be a float tensor; pass it
            with ``requires_grad`` set if you want gradients.
        n_steps: how many integer taus to evaluate. ``None`` = the numpy
            function's ``floor(t_max) + 1``. Passing an explicit value keeps the
            output length fixed across denoise steps even as predicted knot times
            move, which matters because the guidance target must line up
            row-for-row with the prediction.
        degree: spline degree of the window layout.

    Returns:
        ``[M, D]`` tensor of decoded actions (M = ``n_steps`` when given), or a
        ``[0, D]`` tensor for a degenerate window. Differentiable w.r.t.
        ``window``.

    Deviations from scipy, both deliberate:
      - the running-max repair of col 0 is done with ``cummax`` (identity on
        monotone input, and its gradient routes to whichever element was the max
        -- so a non-monotone prediction still gets gradient, just re-routed);
      - ``taus`` are clipped into the valid domain exactly like the numpy
        version, INCLUDING the right endpoint ``t_max``. scipy's ``BSpline``
        special-cases ``tau == t_max`` (left limit); ``searchsorted`` would put
        it one interval past the end, so ``span`` is clamped to
        ``num_basis - 1``, which reproduces the same left-limit value.

    Verified against the numpy decoder on real cubic bsp3 windows.

    Gradient accuracy vs. central differences is ~1e-11, EXCEPT when a tau lands
    exactly on a domain endpoint (e.g. integer ``t_min = 2.0`` with ``tau = 2``).
    There ``clamp`` is subgradient-ambiguous -- the function genuinely is not
    differentiable at that point, autograd takes one side while central
    differences average both, giving a factor -2 on that single entry. Harmless
    for guidance (it is one row out of ~36, and the correction is a descent
    direction, not an exact Jacobian), but do not expect ``gradcheck`` to pass on
    windows whose knot times sit on the integer grid.
    """
    import torch

    window = torch.as_tensor(window)
    if window.ndim != 2:
        raise ValueError(f"window must be [rows, 1+D], got {tuple(window.shape)}")
    if not torch.is_floating_point(window):
        raise ValueError(f"window must be a float tensor, got {window.dtype}")
    rows, ncol = int(window.shape[0]), int(window.shape[1])
    if ncol != 8:
        raise ValueError(
            f"BSP window must have shape [rows, 8], got {tuple(window.shape)}"
        )
    n_dim = ncol - 1
    degree = validate_bspline_degree(degree)

    # Match the numpy decoder's running-max repair (predicted knot times are not
    # structurally monotone in the legacy layout).
    t = torch.cummax(window[:, 0], dim=0).values
    coeff = window[:, 1:]

    knots = t
    ctrl = coeff[: rows - (degree + 1)]

    # Trailing-repeat trim: a knot multiplicity beyond degree+1 is invalid, so the
    # numpy version drops the surplus together with the matching control-point
    # rows. Comparing to the last knot needs a tolerance here (predicted times
    # carry ~1e-2 noise) where the numpy path could use exact equality on stored
    # values. `excess` is a plain int -- it only selects a slice, no gradient.
    last = knots[-1].detach()
    excess = int((knots.detach() >= last - 1e-6).sum().item()) - (degree + 1)
    if excess > 0:
        knots = knots[:-excess]
        ctrl = ctrl[:-excess]
    if ctrl.shape[0] < degree + 1:
        return window.new_zeros((0, n_dim))

    t_min = knots[degree]
    t_max = knots[-(degree + 1)]
    tmin_f, tmax_f = float(t_min.detach()), float(t_max.detach())
    if not (np.isfinite(tmin_f) and np.isfinite(tmax_f)) or tmax_f <= tmin_f:
        return window.new_zeros((0, n_dim))
    if tmax_f < 0:                       # chunk entirely behind the obs time
        return window.new_zeros((0, n_dim))

    if n_steps is None:
        n_steps = int(np.floor(tmax_f + 1e-9)) + 1
    n_steps = int(n_steps)
    if n_steps <= 0:
        return window.new_zeros((0, n_dim))

    taus = torch.arange(n_steps, device=window.device, dtype=window.dtype)
    # Clip into the valid domain, keeping the endpoints ATTACHED: for a tau pinned
    # to the boundary the true derivative w.r.t. that knot has two parts -- the
    # sample point moves with it AND the basis denominators change -- and both are
    # needed (verified numerically: d out[0]/d t_min = 0.0280 = -0.0140 basis +
    # 0.0419 sample-point).
    taus = torch.clamp(taus, min=t_min, max=t_max)

    B = _cox_de_boor_basis_torch(knots, taus, degree)     # [n_steps, num_basis]
    return B @ ctrl


def decode_action_bsp_legacy_window_torch_static(window, n_steps,
                                                 degree=DEFAULT_DEGREE):
    """Fixed-shape differentiable BSP decoder for compiled RTC paths.

    This is the normal, non-degenerate branch of
    :func:`decode_action_bsp_legacy_window_torch`.  The caller must validate the
    window with :func:`bsp3_window_static_fastpath_safe` before using it: this
    function deliberately does not trim repeated endpoint knots or return an
    empty tensor based on data-dependent Python conditions.  Keeping the output
    shape fixed lets ``torch.compile`` capture the decoder and its Jacobian.

    Knot values are still dynamic.  ``cummax`` preserves the same monotonicity
    repair as the general decoder, and ``searchsorted`` still selects the span
    for each sample time.  Only the shape-changing validity branches are moved
    to the eager preflight check.
    """
    import torch

    window = torch.as_tensor(window)
    # The compiled caller supplies a fixed [rows, 8] tensor.  These shape checks
    # are intentionally simple and are resolved as constants by Dynamo.
    if window.ndim != 2 or window.shape[1] != 8:
        raise ValueError(
            f"BSP window must have shape [rows, 8], got {tuple(window.shape)}"
        )
    degree = validate_bspline_degree(degree)
    knots = torch.cummax(window[:, 0], dim=0).values
    taus = torch.arange(int(n_steps), device=window.device, dtype=window.dtype)
    taus = torch.clamp(taus, min=knots[degree], max=knots[-(degree + 1)])
    basis = _cox_de_boor_basis_torch(knots, taus, degree)
    # A degree-k window has k+1 trailing knot entries beyond the control-point
    # rows (cubic: four).
    return basis @ window[:-(degree + 1), 1:]


def bsp3_window_static_fastpath_safe(window, *, degree=DEFAULT_DEGREE,
                                     trailing_tol=1e-6):
    """Return whether a window can use the fixed-shape compiled bsp3 decoder.

    The general decoder may dynamically trim a surplus repeated endpoint or
    return an empty action sequence for non-finite/degenerate knots.  Those
    cases are rare but semantically important near episode tails, so the
    compiled RTC path checks them eagerly and falls back when necessary.
    """
    import torch

    window = torch.as_tensor(window)
    if window.ndim != 2 or window.shape[1] != 8 or window.shape[0] < degree + 1:
        return False
    knots = torch.cummax(window[:, 0].detach(), dim=0).values
    if not bool(torch.isfinite(knots).all().item()):
        return False
    last = knots[-1]
    excess = int((knots >= last - float(trailing_tol)).sum().item()) - (degree + 1)
    if excess > 0:
        return False
    t_min = knots[degree]
    t_max = knots[-(degree + 1)]
    return bool((t_max > t_min).item() and (t_max >= 0).item())
