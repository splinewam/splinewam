#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Precompute dataset_stats.json (offline normalization statistics).

Given a task YAML (composed via Hydra into cfg.data.train), this script reads
the configured LeRobot dataset paths and transform pipeline, traverses all
episodes in parallel, and maintains running (incremental) mean / std / min /
max -- skipping q01 / q99 (currently unused by any normalization mode).

Design highlights:
  - Each episode only reads parquet files (no video decoding) and applies
    processor.action_state_transform to compute local statistics in the
    transformed space, matching on-the-fly training semantics.
  - Running aggregation accumulates count / sum(f64) / sumsq(f64) and tracks
    element-wise min / max with O(1) memory, caching no per-episode buffers.
  - mean/std are frame-weighted (true population statistics). This differs
    slightly from the legacy per-episode equal-weight aggregation in
    get_dataset_stats under z-score mode, while min/max (default mode) is
    identical.
  - Output schema is fully compatible with save_dataset_stats_to_json and can
    be used directly as pretrained_norm_stats.

Usage:
  python -u scripts/precompute_dataset_stats.py \
      --task robocasa_mg_uncond_horizontal_256_bsp_legacy_r20_exact_1e-4 \
      --output ./data/robocasa_mg_lerobot/dataset_stats.json \
      --workers 16
"""
import os
import sys
import time
import argparse
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from omegaconf import OmegaConf
from hydra import initialize_config_dir, compose
from hydra.utils import instantiate

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO_ROOT, "configs")

from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.datasets.lerobot.utils.normalizer import save_dataset_stats_to_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("precompute_stats")

class RunningStat:
    """Running statistics accumulator for a single key (state or action).

    Maintains element-wise statistics at each stepwise position. Tensor shape [P, D]:
      - state: P = 1 (current frame only), D = state_dim
      - action: P = window/horizon length, D = action_dim
    Reduces axis 0 (frame dimension T) locally per episode before merging into
    the running totals.

    global_* further reduces stepwise_* over axis P.
    """

    def __init__(self):
        self.count = 0            # total frames accumulated (sum of T across episodes)
        self.sum = None           # [P, D] float64, Σx
        self.sumsq = None         # [P, D] float64, Σx^2
        self.min = None           # [P, D]
        self.max = None           # [P, D]

    def update(self, x: torch.Tensor):
        """x: [T, P, D], from a single episode (in transformed space)."""
        x = x.to(torch.float64)
        n = x.shape[0]
        if n == 0:
            return
        s = x.sum(0)              # [P, D]
        ss = (x * x).sum(0)       # [P, D]
        mn = x.amin(0)            # [P, D]
        mx = x.amax(0)            # [P, D]
        if self.sum is None:
            self.sum = s
            self.sumsq = ss
            self.min = mn
            self.max = mx
        else:
            self.sum += s
            self.sumsq += ss
            self.min = torch.minimum(self.min, mn)
            self.max = torch.maximum(self.max, mx)
        self.count += n

    def merge(self, other: "RunningStat"):
        """Merge another accumulator (for multi-worker / multi-dataset aggregation)."""
        if other.count == 0:
            return
        if self.sum is None:
            self.count = other.count
            self.sum = other.sum.clone()
            self.sumsq = other.sumsq.clone()
            self.min = other.min.clone()
            self.max = other.max.clone()
        else:
            self.count += other.count
            self.sum += other.sum
            self.sumsq += other.sumsq
            self.min = torch.minimum(self.min, other.min)
            self.max = torch.maximum(self.max, other.max)

    def finalize(self) -> dict:
        """Produce float32 stepwise_* / global_* stats matching on-the-fly training computation."""
        assert self.count > 0, "no data accumulated"
        mean = self.sum / self.count                       # [P, D]
        # Population variance E[x^2] - E[x]^2; clamp negative zero from floating-point rounding
        var = (self.sumsq / self.count) - mean * mean
        var = var.clamp_min(0.0)
        std = var.sqrt()

        stepwise_min = self.min
        stepwise_max = self.max
        stepwise_mean = mean
        stepwise_std = std

        # global: further reduce over axis P. Recompute mean/std as true global
        # population statistics weighted by (frames x positions) rather than
        # averaging stepwise statistics.
        global_min = stepwise_min.amin(0)
        global_max = stepwise_max.amax(0)
        P = self.sum.shape[0]
        g_count = self.count * P
        g_mean = self.sum.sum(0) / g_count
        g_var = (self.sumsq.sum(0) / g_count) - g_mean * g_mean
        g_var = g_var.clamp_min(0.0)
        g_std = g_var.sqrt()

        f32 = lambda t: t.to(torch.float32)
        return {
            "stepwise_min": f32(stepwise_min),
            "stepwise_max": f32(stepwise_max),
            "stepwise_mean": f32(stepwise_mean),
            "stepwise_std": f32(stepwise_std),
            "global_min": f32(global_min),
            "global_max": f32(global_max),
            "global_mean": f32(g_mean),
            "global_std": f32(g_std),
        }


def load_data_cfg(task: str, split: str = "train"):
    """Compose task config via Hydra and return cfg.data.<split> (DictConfig)."""
    register_default_resolvers()
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={task}"])
    if "data" not in cfg or split not in cfg.data:
        raise ValueError(f"Composed config for task={task} is missing data.{split}")
    return cfg.data[split]


def build_dataset_and_processor(split_cfg, force_full_train: bool = True):
    """Instantiate the underlying LeRobot dataset and processor without triggering on-the-fly stats.

    Key idea: pass processor=None to RobotVideoDataset to bypass stats computation
    and normalizer initialization in __init__, building only self.lerobot_dataset.
    The processor is instantiated separately and used solely for
    action_state_transform (shape validation + optional transforms, no normalizer).

    force_full_train: recommended for the train split; forces is_training_set=True
    and val_set_proportion=0.0 so stats are computed over the full training set
    regardless of the config's validation split settings. Should be disabled for
    the val split to respect the original is_training_set / val_set_proportion
    and reproduce the validation episode selection.
    """
    split_cfg = OmegaConf.create(OmegaConf.to_container(split_cfg, resolve=True))
    proc_cfg = split_cfg.get("processor", None)
    if proc_cfg is None:
        raise ValueError("Missing data.<split>.processor; cannot determine transform pipeline")

    # Strip processor to prevent RobotVideoDataset from computing stats on the fly
    cfg_noproc = OmegaConf.create(OmegaConf.to_container(split_cfg, resolve=True))
    cfg_noproc.processor = None
    if force_full_train:
        # Compute stats over the full training set
        cfg_noproc.is_training_set = True
        cfg_noproc.val_set_proportion = 0.0

    logger.info(
        "Instantiating dataset (no video loading, no on-the-fly stats) is_training_set=%s val_set_proportion=%s ...",
        cfg_noproc.get("is_training_set"), cfg_noproc.get("val_set_proportion"),
    )
    rvd = instantiate(cfg_noproc)
    base = rvd.lerobot_dataset  # BaseLerobotDataset

    logger.info("Instantiating processor (only for action_state_transform)...")
    processor = instantiate(proc_cfg)

    return base, processor


def process_one_episode(base, processor, episode_idx):
    """Read state/action for one episode (in transformed space) and return
    ({state_key: [T,P,D]}, {action_key: [T,P,D]})."""
    batch = base._get_episode_data(episode_idx)
    batch = processor.action_state_transform(batch)
    states = {m["key"]: batch["state"][m["key"]] for m in base.state_meta}
    actions = {m["key"]: batch["action"][m["key"]] for m in base.action_meta}
    return states, actions


def compute_stats(base, processor, workers: int, log_every: int = 200, max_episodes=None):
    """Traverse all episodes in parallel and aggregate running mean/std/min/max for state/action."""
    num_episodes = base.multi_dataset.num_episodes
    if max_episodes is not None:
        num_episodes = min(num_episodes, max_episodes)
    num_frames = base.multi_dataset.num_frames
    state_keys = [m["key"] for m in base.state_meta]
    action_keys = [m["key"] for m in base.action_meta]

    logger.info(
        "Starting computation: %d episodes / %d frames, state_keys=%s, action_keys=%s, workers=%d",
        num_episodes, num_frames, state_keys, action_keys, workers,
    )

    state_stat = {k: RunningStat() for k in state_keys}
    action_stat = {k: RunningStat() for k in action_keys}

    done = 0
    t0 = time.time()

    def _consume(states, actions):
        for k in state_keys:
            state_stat[k].update(states[k])
        for k in action_keys:
            action_stat[k].update(actions[k])

    if workers <= 1:
        # Serial path (useful for debugging)
        for ep in range(num_episodes):
            states, actions = process_one_episode(base, processor, ep)
            _consume(states, actions)
            done += 1
            if done % log_every == 0 or done == num_episodes:
                rate = done / max(time.time() - t0, 1e-6)
                logger.info("Progress %d/%d (%.1f eps/s)", done, num_episodes, rate)
    else:
        # Merge running stats serially on the main thread (RunningStat is not
        # thread-safe); workers only read parquet files and run transforms
        # (I/O and NumPy operations release the GIL).
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(process_one_episode, base, processor, ep): ep
                for ep in range(num_episodes)
            }
            for fut in as_completed(futures):
                ep = futures[fut]
                try:
                    states, actions = fut.result()
                except Exception as e:
                    logger.error("Failed to process episode %d: %s", ep, e)
                    raise
                _consume(states, actions)
                done += 1
                if done % log_every == 0 or done == num_episodes:
                    rate = done / max(time.time() - t0, 1e-6)
                    logger.info("Progress %d/%d (%.1f eps/s)", done, num_episodes, rate)

    logger.info("Aggregation complete in %.1fs; building stats dict", time.time() - t0)

    stats = {
        "state": {k: state_stat[k].finalize() for k in state_keys},
        "action": {k: action_stat[k].finalize() for k in action_keys},
        "num_episodes": num_episodes,
        "num_transition": num_frames,
    }
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Precompute dataset_stats.json (mean/std/min/max via running aggregation)"
    )
    parser.add_argument("--task", required=True, help="Task config name (configs/task/<name>.yaml, without .yaml)")
    parser.add_argument("--split", default="train", choices=["train", "val"],
                        help="Dataset split to compute stats for (default: train)")
    parser.add_argument("--output", required=True, help="Output path for dataset_stats.json")
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel reader workers (default: 16)")
    parser.add_argument("--log-every", type=int, default=200, help="Log progress every N episodes")
    parser.add_argument("--max-episodes", type=int, default=None,
                        help="For debugging: only process the first N episodes (default: all)")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output file; refused by default to prevent clobbering different action stats",
    )
    args = parser.parse_args()

    output_path = os.path.abspath(args.output)
    if os.path.exists(output_path) and not args.overwrite:
        raise FileExistsError(
            f"Output already exists and overwrite is disabled by default: {output_path}; "
            "pass --overwrite explicitly to replace it"
        )

    logger.info("Loading task config: %s (split=%s)", args.task, args.split)
    split_cfg = load_data_cfg(args.task, split=args.split)

    # Respect the config's episode selection for val; force full training set for train
    base, processor = build_dataset_and_processor(
        split_cfg, force_full_train=(args.split == "train")
    )
    stats = compute_stats(base, processor, workers=args.workers,
                          log_every=args.log_every, max_episodes=args.max_episodes)

    out_dir = os.path.dirname(output_path)
    os.makedirs(out_dir, exist_ok=True)
    temporary_path = None
    try:
        fd, temporary_path = tempfile.mkstemp(
            dir=out_dir,
            prefix=f".{os.path.basename(output_path)}.",
            suffix=".tmp",
        )
        os.close(fd)
        save_dataset_stats_to_json(stats, temporary_path)
        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass
    logger.info("Atomically wrote: %s", output_path)

    # Print a brief summary of global stats per key for manual verification
    for domain in ("state", "action"):
        for k, s in stats[domain].items():
            logger.info(
                "[%s/%s] global_min=%s global_max=%s global_mean=%s global_std=%s",
                domain, k,
                s["global_min"].tolist(), s["global_max"].tolist(),
                [round(v, 4) for v in s["global_mean"].tolist()],
                [round(v, 4) for v in s["global_std"].tolist()],
            )


if __name__ == "__main__":
    main()
