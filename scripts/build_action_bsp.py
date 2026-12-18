"""Build cubic B-spline action windows in LeRobot parquet files.

Both fitting modes (``--max-error`` and ``--ratio``) share one ratio definition::

    ratio = episode length / number of distinct knot positions

Repeated clamped boundary entries in the full knot vector are counted once.

Each non-final observation is assigned to its containing cubic spline span,
giving ``knot[0:4] <= 0 < knot[4]`` in observation-relative time. The final
frame reuses the last span and repeats zero from row 4 onward.

A window has ``chunk_size + 6`` rows; the default ``--chunk-size 30`` yields
36 rows, matching ``num_frames + 3`` when ``num_frames = 33``.
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from types import SimpleNamespace

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.fastwam.utils.bsp_helpers import (  # noqa: E402
    ScipyBSplineCompression,
    decode_action_bsp_legacy_window,
    validate_bspline_degree,
)

FIELD = "action"
DEGREE = 3                      # default degree (cubic bsp3)
EXTENSION_KNOTS = DEGREE        # leading/trailing boundary knots per window side
DEFAULT_CHUNK_SIZE = 30         # cubic default; see default_chunk_size()
DEFAULT_NUM_FRAMES = 33         # trained num_frames the default window fits
MIN_CALIBRATION_ERROR = 1e-12
MAX_CALIBRATION_ERROR = 0.512
LEGACY_ACTION_DIM = 7
LEGACY_CHANNEL_NAMES = ["t", "x", "y", "z", "ax", "ay", "az", "gripper"]
DEFAULT_CHECK_FILES = 20
DEFAULT_CHECK_TIMESTEP_STRIDE = 5


def default_chunk_size(degree):
    """Chunk size giving ``DEFAULT_NUM_FRAMES + degree`` window rows."""
    return DEFAULT_NUM_FRAMES - int(degree)


def _unique_knot_count(knots):
    """Count distinct knot positions, ignoring clamped repetitions."""
    return int(np.unique(np.asarray(knots, dtype=np.float64)).size)


def _compression_ratio(length, knots):
    return float(length) / _unique_knot_count(knots)


def _output_channels(action_dim):
    return int(action_dim) + 1


def fit_adaptive(action, max_error):
    """Fit a cubic B-spline until the requested maximum reconstruction error is met."""
    data = np.asarray(action, dtype=np.float64)
    compression = ScipyBSplineCompression(degree=DEGREE)
    compression.compress(data, max_error=float(max_error))
    return compression


def fit_episode(action, mode, value):
    if mode == "max_error":
        return fit_adaptive(action, value)
    raise ValueError(f"unknown fit mode: {mode}")


def chunk_episode(compression, chunk_size):
    """Slice a fitted spline into fixed span windows of its degree k.

    For a window starting at global knot ``s``, rows k and k+1 delimit the
    spline span represented at the observation time. The corresponding
    control-point slice starts at the same ``s``, so the window reproduces the
    global spline exactly on ``[knot[k], knot[k+1])`` (cubic: rows 3 and 4).
    The window has ``chunk_size + 2k`` rows.
    """
    degree = validate_bspline_degree(compression.degree)
    if int(compression.spline.k) != degree:
        raise ValueError(
            f"spline degree {compression.spline.k} != declared degree {degree}"
        )

    rows = int(chunk_size) + 2 * degree
    knots = np.asarray(compression.spline.t, dtype=np.float64)
    controls = np.asarray(compression.spline.c, dtype=np.float64)
    num_unique_spans = len(knots) - 2 * degree
    starts = range(0, max(num_unique_spans - 1, 1))

    chunks = []
    right_boundaries = []
    for start in starts:
        end = start + rows
        chunk_knots = knots[start:end]
        chunk_controls = controls[start:min(end, len(controls))]
        if len(chunk_knots) < rows:
            chunk_knots = np.concatenate(
                [
                    chunk_knots,
                    np.full(rows - len(chunk_knots), chunk_knots[-1]),
                ]
            )
        if len(chunk_controls) < rows:
            chunk_controls = np.concatenate(
                [
                    chunk_controls,
                    np.repeat(
                        chunk_controls[-1:], rows - len(chunk_controls), axis=0
                    ),
                ]
            )
        chunks.append(
            np.concatenate([chunk_knots[:, None], chunk_controls], axis=1)
        )
        right_boundaries.append(chunk_knots[degree + 1])

    return np.stack(chunks), np.asarray(right_boundaries)


def assign_per_timestep(chunks, right_boundaries, length):
    """Assign each frame to the spline span containing its observation time.

    Every non-final frame receives the unique chunk satisfying
    ``knot[k] <= timestep < knot[k+1]``. After making knot times observation
    relative, rows 0..k are therefore non-positive and row k+1 is strictly
    positive. The final frame has no strictly future knot, so it reuses the
    last span: rows 0..k remain non-positive and rows k+1 onward repeat zero.
    """
    rows, channels = chunks.shape[1:]
    output = np.zeros((length, rows, channels), dtype=np.float32)
    timestep = 0
    for chunk, boundary in zip(chunks, right_boundaries):
        while timestep < length and timestep < boundary:
            window = chunk.copy()
            window[:, 0] -= timestep
            output[timestep] = window
            timestep += 1
    while timestep < length:
        window = chunks[-1].copy()
        window[:, 0] -= timestep
        output[timestep] = window
        timestep += 1
    return output


def _validate_bsp3_layout(windows, tolerance=1e-6, degree=DEGREE):
    """Validate the observation-containing span convention on built windows."""
    degree = validate_bspline_degree(degree)
    knot_times = np.asarray(windows, dtype=np.float64)[..., 0]
    if knot_times.ndim != 2 or knot_times.shape[1] <= degree + 1:
        raise ValueError(
            f"invalid degree-{degree} knot window shape {knot_times.shape}")

    leading = knot_times[:, :degree + 1]
    bad_leading = np.argwhere(leading > tolerance)
    if len(bad_leading):
        frame, row = bad_leading[0]
        raise ValueError(
            f"degree-{degree} layout requires rows 0..{degree} to be "
            f"non-positive; frame {frame}, row {row} is {leading[frame, row]}"
        )

    if len(knot_times) > 1:
        right = knot_times[:-1, degree + 1]
        bad_right = np.flatnonzero(right <= tolerance)
        if len(bad_right):
            frame = int(bad_right[0])
            raise ValueError(
                f"degree-{degree} layout requires row {degree + 1} to be "
                "strictly positive before the final frame; "
                f"frame {frame} has {right[frame]}"
            )

    final_future = knot_times[-1, degree + 1:]
    if not np.all(np.abs(final_future) <= tolerance):
        raise ValueError(
            f"the final degree-{degree} frame must repeat zero from row "
            f"{degree + 1} onward; "
            f"got range [{final_future.min()}, {final_future.max()}]"
        )


def build_file(
    path,
    *,
    mode,
    value,
    chunk_size,
    output_column,
):
    temporary_path = None
    try:
        frame = pd.read_parquet(path)
        action = np.stack(frame[FIELD].to_numpy()).astype(np.float64)
        if action.ndim != 2 or action.shape[1] < 1:
            return {"path": path, "error": f"unexpected action shape {action.shape}"}
        if len(action) < DEGREE + 1:
            return {"path": path, "error": f"episode too short: T={len(action)}"}

        compression = fit_episode(action, mode, value)
        chunks, right_boundaries = chunk_episode(compression, chunk_size)
        per_timestep = assign_per_timestep(chunks, right_boundaries, len(action))
        _validate_bsp3_layout(per_timestep, degree=DEGREE)
        flat = per_timestep.reshape(len(action), -1).astype(np.float32)
        frame[output_column] = list(flat)
        # Never truncate the source parquet before the replacement is ready.
        # This keeps an interrupted worker from leaving a zero-byte/corrupt file.
        fd, temporary_path = tempfile.mkstemp(
            dir=os.path.dirname(path),
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
        )
        os.close(fd)
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, path)
        temporary_path = None

        unique_knots = _unique_knot_count(compression.spline.t)
        return {
            "path": path,
            "length": len(action),
            "unique_knots": unique_knots,
            "ratio": len(action) / unique_knots,
            "full_knots": len(compression.spline.t),
            "control_points": len(compression.spline.c),
            "dim": flat.shape[1],
            "action_dim": action.shape[1],
            "channels": chunks.shape[2],
        }
    except Exception as exc:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass
        return {"path": path, "error": repr(exc)}


def _calibration_ratio(path, max_error):
    action = np.stack(
        pd.read_parquet(path, columns=[FIELD])[FIELD].to_numpy()
    ).astype(np.float64)
    compression = fit_adaptive(action, max_error)
    return _compression_ratio(len(action), compression.spline.t)


def calibrate_max_error(
    paths,
    target_ratio,
    executor,
    *,
    low=0.001,
    high=0.064,
    rounds=5,
):
    """Search one max error whose sampled mean ``T / unique_knots`` is target."""
    evaluations = []

    def evaluate(max_error):
        ratios = list(
            executor.map(
                partial(_calibration_ratio, max_error=max_error),
                paths,
                chunksize=4,
            )
        )
        mean_ratio = float(np.mean(ratios))
        evaluations.append((max_error, mean_ratio))
        print(
            f"  [calibration] max_error={max_error:.6g} -> "
            f"mean T/unique_knots={mean_ratio:.5f}",
            flush=True,
        )
        return mean_ratio

    ratio_low = evaluate(low)
    ratio_high = None
    while ratio_low > target_ratio and low > MIN_CALIBRATION_ERROR:
        high, ratio_high = low, ratio_low
        low = max(low / 10.0, MIN_CALIBRATION_ERROR)
        ratio_low = evaluate(low)

    if ratio_low > target_ratio:
        print(
            "  [calibration] target is below the ratio reachable at the "
            f"minimum max_error={MIN_CALIBRATION_ERROR:.6g}; using the "
            "closest evaluated value (use --interp for exact ratio 1.0)",
            flush=True,
        )
        return min(evaluations, key=lambda item: abs(item[1] - target_ratio))

    if ratio_high is None:
        ratio_high = evaluate(high)
        while ratio_high < target_ratio and high < MAX_CALIBRATION_ERROR:
            low, ratio_low = high, ratio_high
            high = min(high * 2.0, MAX_CALIBRATION_ERROR)
            ratio_high = evaluate(high)

    if ratio_high < target_ratio:
        print(
            "  [calibration] target exceeds the search range; using the closest "
            "evaluated value",
            flush=True,
        )
        return min(evaluations, key=lambda item: abs(item[1] - target_ratio))

    for _ in range(rounds):
        midpoint = float(np.sqrt(low * high))
        ratio_midpoint = evaluate(midpoint)
        if ratio_midpoint < target_ratio:
            low, ratio_low = midpoint, ratio_midpoint
        else:
            high, ratio_high = midpoint, ratio_midpoint

    return min(evaluations, key=lambda item: abs(item[1] - target_ratio))


def _decode_window(window):
    return decode_action_bsp_legacy_window(window, degree=DEGREE)


def _rotation_geodesic(predicted, target):
    if len(predicted) == 0:
        return np.zeros(0)
    try:
        return (R.from_rotvec(predicted) * R.from_rotvec(target).inv()).magnitude()
    except ValueError:
        output = np.zeros(len(predicted))
        for index in range(len(predicted)):
            try:
                pred_rotation = R.from_rotvec(predicted[index:index + 1])
                target_rotation = R.from_rotvec(target[index:index + 1])
                output[index] = (pred_rotation * target_rotation.inv()).magnitude()[0]
            except ValueError:
                output[index] = np.nan
        return output


def _check_roundtrip_file(path, output_column, timestep_stride):
    frame = pd.read_parquet(path, columns=[FIELD, output_column])
    target = np.stack(frame[FIELD].to_numpy()).astype(np.float64)
    flat = np.stack(frame[output_column].to_numpy()).astype(np.float64)
    if target.ndim != 2:
        raise ValueError(f"{path}: action has invalid shape {target.shape}")
    channels = _output_channels(target.shape[1])
    if flat.ndim != 2 or flat.shape[1] % channels:
        raise ValueError(
            f"{path}: {output_column} has invalid flat shape {flat.shape}"
        )
    rows = flat.shape[1] // channels
    windows = flat.reshape(len(target), rows, channels)
    _validate_bsp3_layout(windows, degree=DEGREE)

    absolute_error = []
    xyz_error = [] if target.shape[1] == LEGACY_ACTION_DIM else None
    rotation_error = [] if target.shape[1] == LEGACY_ACTION_DIM else None
    gripper_error = [] if target.shape[1] == LEGACY_ACTION_DIM else None
    steps = []
    gripper_hits = 0
    gripper_count = 0
    for timestep in range(0, len(target), timestep_stride):
        window = windows[timestep]
        decoded = _decode_window(window)
        length = min(len(decoded), len(target) - timestep)
        if length <= 0:
            continue
        predicted = decoded[:length].astype(np.float64)
        expected = target[timestep:timestep + length]
        absolute_error.append(np.abs(predicted - expected))
        if target.shape[1] == LEGACY_ACTION_DIM:
            xyz_error.append(
                np.abs(predicted[:, :3] - expected[:, :3]).max(axis=1)
            )
            rotation_error.append(
                _rotation_geodesic(predicted[:, 3:6], expected[:, 3:6])
            )
            gripper_error.append(np.abs(predicted[:, 6] - expected[:, 6]))
            gripper_hits += int(
                ((predicted[:, 6] > 0.5) == (expected[:, 6] > 0.5)).sum()
            )
            gripper_count += length
        steps.append(len(decoded))

    if not absolute_error:
        raise ValueError(f"{path}: no decodable windows in {output_column}")
    result = {
        "absolute": np.concatenate(absolute_error),
        "steps": np.asarray(steps),
        "gripper_hits": gripper_hits,
        "gripper_count": gripper_count,
        "action_dim": target.shape[1],
    }
    if target.shape[1] == LEGACY_ACTION_DIM:
        result.update(
            xyz=np.concatenate(xyz_error),
            rotation=np.concatenate(rotation_error),
            gripper=np.concatenate(gripper_error),
        )
    return result


def _format_quantiles(values):
    if len(values) == 0:
        return "n=0"
    nan_count = int(np.isnan(values).sum())
    suffix = f" ({nan_count} nan)" if nan_count else ""
    return (
        f"p50={np.nanpercentile(values, 50):.5f} "
        f"p99={np.nanpercentile(values, 99):.5f} "
        f"max={np.nanmax(values):.5f}{suffix}"
    )


def check_roundtrip(
    paths,
    output_column,
    *,
    max_files,
    timestep_stride,
):
    """Decode a deterministic sample of the column built by this invocation."""
    rng = np.random.default_rng(0)
    sampled_paths = list(
        rng.choice(paths, size=min(max_files, len(paths)), replace=False)
    )
    aggregate = {name: [] for name in ("absolute", "steps")}
    action_dim = None
    gripper_hits = 0
    gripper_count = 0
    for path in sampled_paths:
        result = _check_roundtrip_file(path, output_column, timestep_stride)
        if action_dim is None:
            action_dim = result["action_dim"]
            if action_dim == LEGACY_ACTION_DIM:
                aggregate.update(xyz=[], rotation=[], gripper=[])
        elif action_dim != result["action_dim"]:
            raise ValueError(
                f"mixed action dimensions in roundtrip sample: "
                f"{action_dim} and {result['action_dim']}"
            )
        for name in aggregate:
            aggregate[name].append(result[name])
        gripper_hits += result["gripper_hits"]
        gripper_count += result["gripper_count"]

    values = {name: np.concatenate(parts) for name, parts in aggregate.items()}
    print(
        f"[roundtrip] checked {len(sampled_paths)} files for {output_column}; "
        f"timestep_stride={timestep_stride}",
        flush=True,
    )
    if action_dim == LEGACY_ACTION_DIM:
        print(f"  xyz  (raw): {_format_quantiles(values['xyz'])}", flush=True)
        print(
            f"  rot  (raw): {_format_quantiles(values['rotation'])} "
            "(x0.5 -> physical rad)",
            flush=True,
        )
        print(
            f"  grip      : {_format_quantiles(values['gripper'])} "
            f"acc@0.5={gripper_hits / max(gripper_count, 1):.4f}",
            flush=True,
        )
    else:
        print(
            f"  abs  (raw): {_format_quantiles(values['absolute'].reshape(-1))}",
            flush=True,
        )
        per_dim_max = np.nanmax(values["absolute"], axis=0)
        print(
            "  per-dim max: "
            + ", ".join(f"{value:.5f}" for value in per_dim_max),
            flush=True,
        )
    print(
        f"  steps     : p50={np.percentile(values['steps'], 50):.0f} "
        f"min={values['steps'].min()} max={values['steps'].max()}",
        flush=True,
    )


def _find_metadata_root(path):
    current = Path(path).resolve().parent
    for candidate in (current, *current.parents):
        meta_dir = candidate / "meta"
        if (
            (meta_dir / "info.json").is_file()
            and (meta_dir / "episodes_stats.jsonl").is_file()
        ):
            return candidate
    return None


def _column_episode_stats(path, output_column, rows, channels):
    frame = pd.read_parquet(path, columns=["episode_index", output_column])
    episode_indices = np.unique(frame["episode_index"].to_numpy())
    if len(episode_indices) != 1:
        raise ValueError(
            f"{path}: expected one episode_index, got {episode_indices.tolist()}"
        )
    flat = np.stack(frame[output_column].to_numpy()).astype(np.float64)
    expected_dim = rows * channels
    if flat.ndim != 2 or flat.shape[1] != expected_dim:
        raise ValueError(
            f"{path}: {output_column} has shape {flat.shape}, expected "
            f"[T, {expected_dim}]"
        )
    length = len(flat)
    values = flat.reshape(length * rows, channels)
    return int(episode_indices[0]), {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [length],
    }


def _feature_channel_names(info, action_dim):
    if action_dim == LEGACY_ACTION_DIM:
        return LEGACY_CHANNEL_NAMES

    names = info.get("features", {}).get(FIELD, {}).get("names")
    while isinstance(names, list) and len(names) == 1 and isinstance(names[0], list):
        names = names[0]
    if not isinstance(names, list) or len(names) != action_dim:
        names = [f"action_{index}" for index in range(action_dim)]
    return ["t", *[str(name) for name in names]]


def _atomic_write(path, writer):
    temporary_path = None
    try:
        fd, temporary_path = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        with os.fdopen(fd, "w") as handle:
            writer(handle)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass


def update_metadata(paths, output_column, *, rows, channels, workers):
    """Register and compute stats for only the column built by this invocation."""
    paths_by_root = {}
    missing_roots = []
    for path in paths:
        metadata_root = _find_metadata_root(path)
        if metadata_root is None:
            missing_roots.append(path)
            continue
        paths_by_root.setdefault(metadata_root, []).append(path)
    if missing_roots:
        preview = ", ".join(str(path) for path in missing_roots[:3])
        raise RuntimeError(
            "could not locate meta/info.json and meta/episodes_stats.jsonl "
            f"above {len(missing_roots)} built parquet files; first: {preview}"
        )

    prepared_updates = []
    worker = partial(
        _column_episode_stats,
        output_column=output_column,
        rows=rows,
        channels=channels,
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
    ) as executor:
        for metadata_root, root_paths in sorted(
            paths_by_root.items(), key=lambda item: str(item[0])
        ):
            stats_items = list(executor.map(worker, root_paths, chunksize=8))
            stats_by_episode = dict(stats_items)
            if len(stats_by_episode) != len(stats_items):
                raise ValueError(f"{metadata_root}: duplicate episode_index values")

            info_path = metadata_root / "meta" / "info.json"
            stats_path = metadata_root / "meta" / "episodes_stats.jsonl"
            with info_path.open() as handle:
                info = json.load(handle)
            with stats_path.open() as handle:
                records = [json.loads(line) for line in handle if line.strip()]

            recorded_indices = {int(record["episode_index"]) for record in records}
            computed_indices = set(stats_by_episode)
            missing = sorted(recorded_indices - computed_indices)
            extra = sorted(computed_indices - recorded_indices)
            if missing or extra:
                raise ValueError(
                    f"{metadata_root}: metadata/parquet episode mismatch; "
                    f"missing built episodes={missing[:10]}, "
                    f"unregistered episodes={extra[:10]}"
                )

            info["features"][output_column] = {
                "dtype": "float32",
                "shape": [rows, channels],
                "names": {
                    "chunks": list(range(rows)),
                    "motors": _feature_channel_names(info, channels - 1),
                },
            }
            for record in records:
                episode_index = int(record["episode_index"])
                record.setdefault("stats", {})[output_column] = stats_by_episode[
                    episode_index
                ]
            prepared_updates.append(
                (metadata_root, info_path, stats_path, info, records)
            )

    for metadata_root, info_path, stats_path, info, records in prepared_updates:
        _atomic_write(info_path, lambda handle: json.dump(info, handle, indent=4))

        def write_records(handle):
            for record in records:
                handle.write(json.dumps(record) + "\n")

        _atomic_write(stats_path, write_records)
        print(
            f"[metadata] {metadata_root}: registered {output_column} "
            f"[{rows}x{channels}] and updated {len(records)} episode stats",
            flush=True,
        )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Build a cubic B-spline action column in LeRobot parquet files."
    )
    parser.add_argument("--root", default="data/libero")
    parser.add_argument("--output-column", required=True)
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="window rows = chunk_size + 6 (default 30 -> 36 rows for num_frames=33)",
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count())

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--max-error", type=float)
    mode.add_argument("--ratio", type=float)

    parser.add_argument("--calib-files", type=int, default=128)
    parser.add_argument("--calib-rounds", type=int, default=5)
    parser.add_argument("--calib-lo", type=float, default=0.001)
    parser.add_argument("--calib-hi", type=float, default=0.064)
    parser.add_argument(
        "--check-files",
        type=int,
        default=DEFAULT_CHECK_FILES,
        help="number of built episodes sampled by the automatic roundtrip check",
    )
    parser.add_argument(
        "--check-t-stride",
        type=int,
        default=DEFAULT_CHECK_TIMESTEP_STRIDE,
        help="timestep stride used by the automatic roundtrip check",
    )
    args = parser.parse_args()

    if args.max_error is not None and args.max_error <= 0:
        parser.error("--max-error must be positive")
    if args.ratio is not None and args.ratio < 1.0:
        parser.error("--ratio must be at least 1.0")
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if args.workers is None or args.workers <= 0:
        parser.error("--workers must be positive")
    if args.calib_files <= 0 or args.calib_rounds < 0:
        parser.error("--calib-files must be positive and --calib-rounds non-negative")
    if args.calib_lo <= 0 or args.calib_hi <= args.calib_lo:
        parser.error("calibration bounds require 0 < --calib-lo < --calib-hi")
    if args.check_files <= 0 or args.check_t_stride <= 0:
        parser.error("--check-files and --check-t-stride must be positive")
    return args


def main():
    args = _parse_args()
    paths = sorted(
        glob.glob(os.path.join(args.root, "**", "*.parquet"), recursive=True)
    )
    if not paths:
        raise SystemExit(f"no parquet files found under {args.root}")

    if args.max_error is not None:
        requested_mode = "max_error"
        fit_mode = "max_error"
        fit_value = args.max_error
        mode_description = f"max_error={fit_value}"
    else:
        requested_mode = "ratio"
        fit_mode = "max_error"
        fit_value = None
        mode_description = f"target mean ratio={args.ratio}"

    print(f"found {len(paths)} parquet files; writing {args.output_column}", flush=True)
    print(
        f"  cubic B-spline (degree=3), {mode_description}, chunk_size={args.chunk_size} "
        f"({args.chunk_size + 2 * DEGREE} window rows)",
        flush=True,
    )

    start_time = time.time()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),
    ) as executor:
        if requested_mode == "ratio":
            rng = np.random.default_rng(0)
            calibration_paths = list(
                rng.choice(
                    paths,
                    size=min(args.calib_files, len(paths)),
                    replace=False,
                )
            )
            fit_value, sampled_ratio = calibrate_max_error(
                calibration_paths,
                args.ratio,
                executor,
                low=args.calib_lo,
                high=args.calib_hi,
                rounds=args.calib_rounds,
            )
            print(
                f"  [calibration] selected max_error={fit_value:.6g}, "
                f"sample mean ratio={sampled_ratio:.5f}",
                flush=True,
            )

        worker = partial(
            build_file,
            mode=fit_mode,
            value=fit_value,
            chunk_size=args.chunk_size,
            output_column=args.output_column,
        )
        futures = [executor.submit(worker, path) for path in paths]
        results = []
        for completed, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if completed % 200 == 0 or completed == len(paths):
                print(f"  processed {completed}/{len(paths)}", flush=True)

    successful = [result for result in results if "error" not in result]
    failed = [result for result in results if "error" in result]
    if successful:
        ratios = np.asarray([result["ratio"] for result in successful])
        unique_knots = np.asarray(
            [result["unique_knots"] for result in successful]
        )
        print(
            f"updated {len(successful)} files in "
            f"{(time.time() - start_time) / 60:.1f} min",
            flush=True,
        )
        print(
            f"  ratio T/unique_knots: mean={ratios.mean():.5f}, "
            f"range=[{ratios.min():.5f}, {ratios.max():.5f}]",
            flush=True,
        )
        print(
            f"  distinct knots: mean={unique_knots.mean():.1f}, "
            f"range=[{unique_knots.min()}, {unique_knots.max()}]",
            flush=True,
        )
    if failed:
        print(f"[!] {len(failed)} files failed; first few:", flush=True)
        for result in failed[:10]:
            print(f"    {result['path']}: {result['error']}", flush=True)
        raise SystemExit(1)

    built_paths = [result["path"] for result in successful]
    channels_set = {result["channels"] for result in successful}
    if len(channels_set) != 1:
        raise ValueError(f"mixed BSP channel counts: {sorted(channels_set)}")
    channels = channels_set.pop()
    rows = successful[0]["dim"] // channels
    check_roundtrip(
        built_paths,
        args.output_column,
        max_files=args.check_files,
        timestep_stride=args.check_t_stride,
    )
    update_metadata(
        built_paths,
        args.output_column,
        rows=rows,
        channels=channels,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
