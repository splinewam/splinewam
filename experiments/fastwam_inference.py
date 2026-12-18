"""FastWAM model inference wrapper.

Decouples the FastWAM model from specific simulation environments: loads the
config, checkpoint weights, and denormalization statistics at initialization,
and exposes a single :meth:`FastWAMInference.inference` interface that takes
multi-view raw images, a text instruction, and a raw proprioception vector,
returning a denormalized action sequence in dataset space.

Boundaries (decoupled from LIBERO evaluation environments and adapters):
- This class depends only on FastWAM and its config, not on simulation
  environment plugins.
- Inputs are generic ``np.ndarray`` / ``str`` values and never a LIBERO obs dict.
- Outputs are raw actions after ``normalizer.backward`` (gripper remains in
  dataset space, e.g., 0~1). Gripper convention conversions (``*2-1`` / invert /
  binarize) belong in the adapter connecting the model and environment, not in
  this class or in the environment class.
"""

from __future__ import annotations

import logging
import json
import math
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.utils.bsp_helpers import (
    DEFAULT_DEGREE,
    bspline_horizon_from_num_frames,
    decode_action_bsp_legacy_window_torch,
    decode_action_bsp_legacy_window_torch_static,
    bsp3_window_static_fastpath_safe,
)
from fastwam.utils.rtc import (
    RTCConfig,
    RTCPrefix,
    RTCRawSpaceSpec,
    shift_prefix_bsp_abs_time,
    shift_prefix_equal_spaced,
)

logger = logging.getLogger(__name__)


def _normalize_mixed_precision(mixed_precision: str) -> torch.dtype:
    key = str(mixed_precision).strip().lower()
    mapping = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    if key not in mapping:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}; expected one of ['no', 'fp16', 'bf16']."
        )
    return mapping[key]


def _resolve_dataset_stats_path(ckpt: str, explicit: Optional[str]) -> Path:
    """Locate dataset_stats.json: prefer explicit path, otherwise search up from ckpt parents."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(os.path.expanduser(os.path.expandvars(str(explicit)))))

    ckpt_path = Path(os.path.expanduser(os.path.expandvars(str(ckpt))))
    for parent in list(ckpt_path.parents)[:4]:
        candidates.append(parent / "dataset_stats.json")

    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved

    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Checked explicit dataset_stats_path "
        "and parent directories of ckpt. "
        "Please pass dataset_stats_path=./dataset_stats.json explicitly."
    )


def _center_crop_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Aspect-preserving resize followed by center crop to target size (matches training preprocessing)."""
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize(
        (round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR
    )
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    cropped = resized.crop((left, top, left + width, top + height))
    return np.asarray(cropped, dtype=np.uint8)


class FastWAMInference:
    """FastWAM inference wrapper: loads config and weights, and runs denormalized action inference."""

    def __init__(
        self,
        config: DictConfig,
        ckpt: str,
        *,
        dataset_stats_path: Optional[str] = None,
        device: Optional[str] = None,
        mixed_precision: str = "bf16",
    ) -> None:
        self.ckpt = str(ckpt)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = _normalize_mixed_precision(mixed_precision)

        # This class takes prompt text as input and therefore requires a text
        # encoder. Training configs often disable it (using cached embeddings
        # instead), so we force-enable it on a copy to avoid mutating the input
        # config. We also match evaluation overrides by skipping Wan2.2 /
        # ActionDiT pretrained backbone loading (load_checkpoint immediately
        # overwrites them with the trained ckpt, avoiding redundant load time).
        config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        if not bool(config.model.get("load_text_encoder", False)):
            logger.info(
                "config.model.load_text_encoder is false; forcing true because inference requires text encoding."
            )
            config.model.load_text_encoder = True
        if not bool(config.model.get("skip_dit_load_from_pretrain", False)):
            logger.info(
                "Setting skip_dit_load_from_pretrain=true to skip pretrained backbone loading (restored from ckpt)."
            )
            config.model.skip_dit_load_from_pretrain = True
        if config.model.get("action_dit_pretrained_path", None) is not None:
            logger.info("Clearing action_dit_pretrained_path (restored from ckpt).")
            config.model.action_dit_pretrained_path = None
        # Training can use redirect_common_files=false (text encoder is not
        # loaded and VAE uses the original .pth). Eval must force true because
        # the cluster model cache only contains DiffSynth-converted safetensors,
        # so the original models_t5_umt5-xxl-enc-bf16.pth is absent and hash
        # matching would fail.
        if not bool(config.model.get("redirect_common_files", True)):
            logger.info(
                "Forcing redirect_common_files=true (eval environment only has converted safetensors cache)."
            )
            config.model.redirect_common_files = True
        self.config = config

        # 1. Instantiate model and load weights
        logger.info("Instantiating FastWAM model (device=%s, dtype=%s)", self.device, self.torch_dtype)
        self.model: torch.nn.Module = instantiate(
            config.model, model_dtype=self.torch_dtype, device=self.device
        )
        self.model.load_checkpoint(self.ckpt)
        self.model = self.model.to(self.device).eval()
        logger.info("Loaded checkpoint: %s", self.ckpt)

        # 2. Locate and load dataset_stats, and build processor
        stats_path = _resolve_dataset_stats_path(self.ckpt, dataset_stats_path)
        dataset_stats = load_dataset_stats_from_json(str(stats_path))
        self.processor: FastWAMProcessor = instantiate(config.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(dataset_stats)
        logger.info("Loaded dataset stats: %s", stats_path)

        # 3. Cache shapes and default inference hyperparameters from config
        video_size = config.data.train.get("video_size", [224, 224])
        if len(video_size) != 2:
            raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
        self.input_h = int(video_size[0])
        self.input_w = int(video_size[1])
        self.concat_multi_camera = config.data.train.get("concat_multi_camera", "horizontal")
        self.num_output_cameras = int(self.processor.num_output_cameras)

        action_horizon_cfg = config.data.train.get("num_frames")
        if action_horizon_cfg is None:
            raise ValueError(
                "Cannot infer action_horizon from config: missing data.train.num_frames."
            )

        configured_representation = config.data.train.get("action_representation", None)
        if configured_representation is None:
            configured_representation = (
                "bsp3" if bool(config.data.train.get("use_bspline_action", False)) else "raw"
            )
        self.action_representation = str(configured_representation).strip().lower()
        if self.action_representation not in {"raw", "bsp3"}:
            raise ValueError(
                "data.train.action_representation must be raw or bsp3; "
                f"got {self.action_representation!r}"
            )
        if (bool(config.data.train.get("use_bspline_action", False))
                and self.action_representation != "bsp3"):
            raise ValueError(
                "use_bspline_action=true is only compatible with "
                "data.train.action_representation=bsp3"
            )
        self.use_bspline_action = self.action_representation == "bsp3"
        self.bspline_action_key = str(
            config.data.train.get("bspline_action_key", "action_bsp"))
        self.bspline_degree = DEFAULT_DEGREE
        self.bspline_horizon = bspline_horizon_from_num_frames(
            int(action_horizon_cfg), self.bspline_degree)
        if self.use_bspline_action:
            action_dim = int(config.data.train.processor.get("action_output_dim", 0))
            if action_dim != 8:
                raise ValueError(
                    f"Cubic B-spline requires action_output_dim=8, got: {action_dim}"
                )
            self.default_action_horizon = self.bspline_horizon
        else:
            self.default_action_horizon = int(action_horizon_cfg) - 1
        self.default_num_inference_steps = int(config.get("eval_num_inference_steps", 20))

        # RTC (real-time chunking) config: disabled by default, explicitly enabled during eval.
        self.rtc_config: Optional[RTCConfig] = None
        # Spec for raw-action-space guidance (built from config in configure_rtc);
        # None uses default model-output-space guidance.
        self.rtc_raw_space: Optional[RTCRawSpaceSpec] = None
        # BSP uses obs-relative absolute time.
        self.has_bsp_time_col = self.use_bspline_action

        # For future video prediction (infer_joint): num frames = (num_frames-1)//action_video_freq_ratio + 1
        self.action_video_freq_ratio = int(config.data.train.get("action_video_freq_ratio", 1))
        self.default_num_video_frames = (
            int(action_horizon_cfg) - 1
        ) // self.action_video_freq_ratio + 1

    # ------------------------------------------------------------------
    # RTC (real-time chunking) support
    # ------------------------------------------------------------------
    def configure_rtc(self, rtc_config: Optional[RTCConfig]) -> None:
        """Enable or disable RTC. Both ``None`` and ``enabled=False`` disable it."""
        if rtc_config is not None and not rtc_config.enabled:
            rtc_config = None
        self.rtc_config = rtc_config
        if rtc_config is None:
            logger.info("RTC disabled.")
            self.rtc_raw_space = None
            return
        # Raw-space spec depends only on config and normalizer; build once and reuse at every denoising step.
        self.rtc_raw_space = self.build_rtc_raw_space()
        if self.rtc_raw_space is not None:
            logger.info(
                "RTC enabled (raw action space guidance, min-norm Gauss-Newton): schedule=%s "
                "max_guidance_weight=%.2f | hard=%d action steps + soft=%d action steps "
                "(%d steps total, weights applied directly to actions) | lambda_rel=%g | "
                "differentiable decode degree=%d",
                rtc_config.prefix_attention_schedule.value,
                rtc_config.max_guidance_weight,
                self.rtc_raw_space.n_hard, self.rtc_raw_space.n_soft,
                self.rtc_raw_space.n_steps, self.rtc_raw_space.lambda_rel,
                self.bspline_degree,
            )
            return
        if rtc_config.by_rows:
            if not self.has_bsp_time_col:
                span = (f"by rows: hard={rtc_config.n_hard} soft={rtc_config.n_soft} "
                        f"({int(rtc_config.n_hard or 0) + int(rtc_config.n_soft or 0)} rows total)")
            elif (rtc_config.n_hard_past is not None
                  or rtc_config.n_hard_future is not None):
                n_h = int(rtc_config.n_hard_past or 0) + int(rtc_config.n_hard_future or 0)
                span = (f"by rows (anchored at obs knot): past={rtc_config.n_hard_past} "
                        f"future={rtc_config.n_hard_future}(inclusive) soft={rtc_config.n_soft} "
                        f"-> {n_h} hard rows, {n_h + int(rtc_config.n_soft or 0)} rows total")
            else:
                span = (f"by decoded steps (anchored at tau=0): hard=freeze first "
                        f"{rtc_config.n_hard_frames} action steps "
                        f"(row count looked up per window via knot times) soft={rtc_config.n_soft} rows")
        else:
            span = (f"by time: execution_horizon={rtc_config.execution_horizon:g} "
                    f"inference_delay={rtc_config.inference_delay:g}")
        logger.info(
            "RTC enabled: schedule=%s max_guidance_weight=%.2f | %s | "
            "action representation=%s",
            rtc_config.prefix_attention_schedule.value, rtc_config.max_guidance_weight,
            span, "bspline" if self.use_bspline_action else "raw chunk",
        )

    @property
    def rtc_enabled(self) -> bool:
        return self.rtc_config is not None and self.rtc_config.enabled

    def _time_col_affine(self) -> tuple[float, float]:
        """Affine coefficients ``(a, b)`` mapping col 0 from normalized model-output
        space back to frame units: ``frame = norm_val * a + b``.

        The normalizer is per-dimension linear (``SingleFieldLinearNormalizer``):

            norm = raw * scale + offset   =>   raw = norm * (1/scale) + (-offset/scale)

        Therefore ``a = 1/scale[0]`` and ``b = -offset[0]/scale[0]``.

        ``b`` cannot be omitted. The raw BSP time column spans roughly
        ``[-degree, chunk_span]`` (about -3 to +32 frames under legacy layout);
        after min-max normalization to [-1, 1], ``offset`` corresponds to a shift
        of over ten frames. Omitting it shifts all row time coordinates negative,
        placing every row into the hard-constraint region with constant weight 1--
        empirically causing exp, linear, and ones schedules to produce nearly
        identical results with decay completely broken.

        Note that re-encoding col 0 cancels ``b`` (``(norm*a + b - d - b)/a = norm - d/a``),
        while row shifting and weights depend on it. Thus this bug does not show
        up in the output window's time column values and only manifests in the
        weight curve.
        """
        action_meta = self.processor.shape_meta["action"]
        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        scale = torch.as_tensor(normalizer.scale, dtype=torch.float64)
        offset = torch.as_tensor(normalizer.offset, dtype=torch.float64)
        # When use_stepwise_action_norm=true, stats are per-row ([rows, D]) with
        # separate scale/offset per row, which cannot be represented by a single
        # scalar affine transform. All current BSP configs use false ([D]), so
        # fail explicitly rather than silently picking one row.
        if scale.ndim != 1:
            raise NotImplementedError(
                f"RTC BSP time-column conversion requires a per-dim action normalizer, "
                f"but got scale.shape={tuple(scale.shape)} (use_stepwise_action_norm=true "
                f"produces per-row stats). Use a checkpoint with use_stepwise_action_norm=false, "
                f"or extend this to support per-row affine coefficients."
            )
        s0 = float(scale[0])
        if abs(s0) < 1e-12:
            raise ValueError(
                f"action normalizer scale[0] is near zero (={s0}); cannot convert time "
                "column back to frame units. Check min/max of action dim 0 (knot time) "
                "in dataset_stats.json."
            )
        return 1.0 / s0, -float(offset.reshape(-1)[0]) / s0

    def build_rtc_raw_space(self) -> Optional[RTCRawSpaceSpec]:
        """Build the raw-action-space guidance spec (when ``rtc_config.raw_space=True``).

        Unlike :meth:`_time_col_affine`, this requires full-dimensional
        denormalization (all columns, not just the time column) via differentiable
        torch ops since it lies on the gradient path.

        Supports arbitrary-degree BSP window layouts (degree taken from training
        config) with a per-dim normalizer.
        """
        cfg = self.rtc_config
        if cfg is None or not cfg.raw_space:
            return None
        if not self.use_bspline_action:
            raise ValueError(
                "JP-RTC (raw_space) is only used for B-spline action models.")

        action_meta = self.processor.shape_meta["action"]
        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        scale = torch.as_tensor(normalizer.scale, dtype=torch.float32).reshape(-1)
        offset = torch.as_tensor(normalizer.offset, dtype=torch.float32).reshape(-1)
        if torch.as_tensor(normalizer.scale).ndim != 1:
            raise NotImplementedError(
                "RTC raw_space requires a per-dim normalizer (use_stepwise_action_norm=false).")
        if bool((scale.abs() < 1e-12).any()):
            raise ValueError(
                "action normalizer has a near-zero scale; cannot denormalize.")

        by_time = not cfg.by_rows
        if by_time:
            # Decode through the requested time horizon. The raw-space action
            # weights then come from the same continuous time rule as BSP
            # window-space RTC, instead of a fixed 4+4 row split.
            n_hard = max(0, int(math.ceil(cfg.inference_delay)))
            n_steps = max(
                1,
                int(math.ceil(max(cfg.execution_horizon, cfg.inference_delay))),
            )
            n_soft = max(n_steps - n_hard, 0)
        else:
            n_hard = int(cfg.n_hard if cfg.n_hard is not None else 4)
            n_soft = int(cfg.n_soft if cfg.n_soft is not None else 4)
            n_steps = n_hard + n_soft

        def _unnorm(win: torch.Tensor) -> torch.Tensor:
            # raw = (norm - offset) / scale, per-dim; differentiable (scale/offset are constants)
            s = scale.to(device=win.device, dtype=win.dtype)
            o = offset.to(device=win.device, dtype=win.dtype)
            return (win - o) / s

        degree = self.bspline_degree

        def _decode(win: torch.Tensor) -> torch.Tensor:
            return decode_action_bsp_legacy_window_torch(
                win, n_steps=n_hard + n_soft, degree=degree)

        def _decode_static(win: torch.Tensor) -> torch.Tensor:
            return decode_action_bsp_legacy_window_torch_static(
                _unnorm(win), n_steps=n_steps, degree=degree)

        def _static_safe(raw_win: torch.Tensor) -> bool:
            return bsp3_window_static_fastpath_safe(raw_win, degree=degree)

        return RTCRawSpaceSpec(
            decode_fn=_decode, unnorm=_unnorm,
            n_hard=n_hard, n_soft=n_soft,
            schedule=cfg.prefix_attention_schedule,
            n_steps=n_steps,
            lambda_rel=float(cfg.raw_space_lambda_rel),
            static_decode_fn=_decode_static,
            static_safe_fn=_static_safe,
            static_window_shape=(self.bspline_horizon, 8),
            inference_delay=(cfg.inference_delay if by_time else None),
            execution_horizon=(cfg.execution_horizon if by_time else None),
        )

    def build_rtc_prefix(
        self,
        prev_model_output: Optional[np.ndarray],
        executed_steps: int,
        *,
        rows: Optional[int] = None,
    ) -> Optional[RTCPrefix]:
        """Build the RTC prefix for the current step from the previous raw model output.

        Args:
            prev_model_output: ``model_output`` returned by the previous
                :meth:`inference` call (``[rows, C]`` in normalized space; raw
                window in BSP mode, or ``[T, D]`` action sequence in standard
                mode). ``None`` indicates the first inference of an episode.
            executed_steps: Number of action steps (frames) actually executed in
                the environment since the previous inference.
            rows: Row count of the current denoising tensor; defaults to
                ``default_action_horizon``.

        Returns:
            An :class:`RTCPrefix`, or ``None`` if RTC is disabled or no prefix
            is available.

        Why normalized space instead of denormalized actions: guidance operates
        in model output space, so ``x_0hat`` and ``target`` must share that
        space. Denormalizing and re-normalizing is mathematically equivalent in
        principle, but non-delta dimensions such as gripper and ``clamp(-5, 5)``
        would introduce unnecessary numerical error.
        """
        if not self.rtc_enabled or prev_model_output is None:
            return None
        cfg = self.rtc_config
        if rows is None:
            rows = self.default_action_horizon
        prev = torch.as_tensor(np.asarray(prev_model_output), dtype=torch.float32)
        if prev.ndim != 2:
            raise ValueError(
                f"prev_model_output must have shape [rows, C], got {tuple(prev.shape)}")

        common = dict(
            executed_steps=int(executed_steps),
            rows=int(rows),
            inference_delay=cfg.inference_delay,
            execution_horizon=cfg.execution_horizon,
            schedule=cfg.prefix_attention_schedule,
        )
        # Row-based mode: forward hard/soft row counts; the shift helper ignores
        # the two time parameters above. The two branches use different argument
        # names (equal-spaced uses steps; BSP anchors at the obs knot row).
        if cfg.by_rows:
            if not self.has_bsp_time_col:
                common.update(n_hard=cfg.n_hard, n_soft=cfg.n_soft)
            elif cfg.n_hard_past is not None or cfg.n_hard_future is not None:
                # Explicit knot-row range given: respect it and ignore n_hard_frames.
                common.update(n_hard_past=cfg.n_hard_past,
                              n_hard_future=cfg.n_hard_future,
                              n_soft=cfg.n_soft)
            else:
                # Default: specify by decoded steps; hard row count is looked up
                # per window via knot times (fixed span, variable row count).
                common.update(n_hard_frames=cfg.n_hard_frames, n_soft=cfg.n_soft)
        if not self.has_bsp_time_col:
            # Equal-spaced action chunk: LIBERO / RoboCasa actions are deltas
            # relative to the previous step and invariant to observation time,
            # so simply drop the executed_steps already taken.
            prefix = shift_prefix_equal_spaced(prev, **common)
        else:
            # With time column: convert col 0 back to frame units before time arithmetic.
            time_scale, time_offset = self._time_col_affine()
            prefix = shift_prefix_bsp_abs_time(
                prev, degree=self.bspline_degree, time_col_scale=time_scale,
                time_col_offset=time_offset, **common)
        if prefix.is_empty:
            # Previous prediction has completely expired (executed_steps exceeded
            # its covered time span); any prefix constraint would be invalid, so
            # fall back to unguided inference.
            return None
        return prefix

    # ------------------------------------------------------------------
    # Internal preprocessing / postprocessing
    # ------------------------------------------------------------------
    def _meta_to_hw(self, meta: dict, camera_idx: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(
                f"shape_meta.images[{camera_idx}].shape must be [C,H,W], got {shape}"
            )
        return int(shape[1]), int(shape[2])

    def _images_to_tensor_tensorcat(self, images: list[np.ndarray]) -> torch.Tensor:
        """Multi-camera tensor concatenation (pixel-exact match to RobotVideoDataset._get) -> [1,3,H,W] in [-1,1].

        Used for 3-camera setups with ``concat_multi_camera in {"robocasa", "horizontal", "vertical"}``.
        Matches training-side ``RobotVideoDataset._get`` strictly: keep each
        camera frame as **uint8** [C,H,W], resize inside concatenation using
        ``transforms_F.resize`` (BILINEAR+antialias), then apply
        ResizeSmallestSideAspectPreserving (BICUBIC) -> CenterCrop -> Normalize(0.5,0.5).

        IMPORTANT: Must stay uint8 until Normalize. Training pixel_values are
        uint8, and ``Normalize`` only divides by 255 when ``dtype==uint8``.
        Converting to float32 early skips the /255 division and produces values
        in [-1, 509] instead of [-1, 1] (~255x out of distribution), severely
        degrading predicted actions (previously observed as sluggish arm motion).
        """
        import torchvision.transforms.functional as transforms_F

        from fastwam.datasets.dataset_utils import (
            CenterCrop,
            Normalize,
            ResizeSmallestSideAspectPreserving,
        )

        n = self.num_output_cameras
        if len(images) < n:
            raise ValueError(f"Received {len(images)} camera images, but num_output_cameras={n}.")

        # Convert each camera HWC uint8 -> [C,H,W] uint8 (keep uint8 so Normalize divides by 255, matching training)
        cams = [
            torch.from_numpy(np.ascontiguousarray(img).copy()).permute(2, 0, 1).contiguous()
            for img in images[:n]
        ]

        def _resize(t: torch.Tensor, h: int, w: int) -> torch.Tensor:
            return transforms_F.resize(
                t, size=[h, w],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )

        if self.concat_multi_camera == "robocasa":
            if n != 3:
                raise ValueError(f"concat_multi_camera='robocasa' requires 3 cameras, got {n}")
            main_cam = cams[2]
            H, W = main_cam.shape[-2], main_cam.shape[-1]
            half_h, half_w = H // 2, W // 2
            cam0 = _resize(cams[0], half_h, half_w)
            cam1 = _resize(cams[1], H - half_h, half_w)
            left_col = torch.cat([cam0, cam1], dim=-2)      # [C, H, W/2]
            merged = torch.cat([left_col, main_cam], dim=-1)  # [C, H, 1.5W]
        elif self.concat_multi_camera == "horizontal":
            merged = torch.cat(cams, dim=-1)  # [C, H, n*W]
        elif self.concat_multi_camera == "vertical":
            merged = torch.cat(cams, dim=-2)  # [C, n*H, W]
        else:
            raise ValueError(
                f"Tensor concatenation does not support concat_multi_camera={self.concat_multi_camera}"
            )

        # Apply the same resize/crop/normalize pipeline as training after concatenation
        merged = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.input_w, "img_h": self.input_h}
        )(merged)
        merged = CenterCrop(args={"img_w": self.input_w, "img_h": self.input_h})(merged)
        merged = Normalize(args={"mean": 0.5, "std": 0.5})(merged)  # [C,H,W] in [-1,1]

        actual_h, actual_w = int(merged.shape[-2]), int(merged.shape[-1])
        assert actual_h == self.input_h and actual_w == self.input_w, (
            "Concatenated image size does not match video_size: "
            f"got (H,W)=({actual_h},{actual_w}), expected ({self.input_h},{self.input_w})."
        )
        return merged.unsqueeze(0).to(device=self.device, dtype=self.torch_dtype)

    def _images_to_tensor(self, images: list[np.ndarray]) -> torch.Tensor:
        """Convert multi-view raw images -> model input tensor [1, 3, H, W] in [-1, 1]."""
        image_meta = self.processor.shape_meta["images"]
        if len(images) < self.num_output_cameras:
            raise ValueError(
                f"Received {len(images)} camera images, but num_output_cameras={self.num_output_cameras}."
            )
        if len(image_meta) < self.num_output_cameras:
            raise ValueError(
                f"shape_meta.images has {len(image_meta)} entries, "
                f"fewer than num_output_cameras={self.num_output_cameras}."
            )

        # Use tensor concatenation for 3+ cameras (or explicit robocasa layout), matching training dataset logic
        if self.num_output_cameras >= 3 or self.concat_multi_camera == "robocasa":
            return self._images_to_tensor_tensorcat(images)

        if self.num_output_cameras == 1:
            h, w = self._meta_to_hw(image_meta[0], 0)
            rgb = _center_crop_resize(images[0], width=w, height=h)
        elif self.num_output_cameras == 2:
            h0, w0 = self._meta_to_hw(image_meta[0], 0)
            h1, w1 = self._meta_to_hw(image_meta[1], 1)
            primary = _center_crop_resize(images[0], width=w0, height=h0)
            wrist = _center_crop_resize(images[1], width=w1, height=h1)
            if self.concat_multi_camera == "horizontal":
                rgb = np.concatenate([primary, wrist], axis=1)
            elif self.concat_multi_camera == "vertical":
                rgb = np.concatenate([primary, wrist], axis=0)
            else:
                raise ValueError(f"Invalid concat_multi_camera: {self.concat_multi_camera}")
        else:
            raise ValueError(
                f"Currently only num_output_cameras in [1, 2] is supported here, got {self.num_output_cameras}."
            )

        actual_h, actual_w = int(rgb.shape[0]), int(rgb.shape[1])
        assert actual_h == self.input_h and actual_w == self.input_w, (
            "Concatenated image size does not match video_size: "
            f"got (H,W)=({actual_h},{actual_w}), expected ({self.input_h},{self.input_w})."
        )

        x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).to(
            device=self.device, dtype=self.torch_dtype
        )
        x = x * (2.0 / 255.0) - 1.0
        return x

    def _normalize_proprio(self, proprio: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Currently only a single merged state key in shape_meta['state'] is supported.")
        state_key = state_meta[0]["key"]

        state_batch = {
            "state": {state_key: torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)}
        }
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim == 2:
            action = action.unsqueeze(0)
        if action.ndim != 3:
            raise ValueError(f"Expected action tensor [B, T, D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Currently only a single merged action key in shape_meta['action'] is supported.")
        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        action = action.to(dtype=torch.float32, device="cpu")
        denorm = normalizer.backward(action)
        return denorm.numpy()

    # ------------------------------------------------------------------
    # Inference interface
    # ------------------------------------------------------------------
    @torch.no_grad()
    def inference(
        self,
        images: list[np.ndarray],
        text: str,
        proprio: np.ndarray,
        *,
        action_horizon: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        negative_prompt: str = "",
        text_cfg_scale: float = 1.0,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        infer_video: bool = False,
        num_video_frames: Optional[int] = None,
        rtc_prefix: Optional[RTCPrefix] = None,
    ) -> dict[str, Any]:
        """Run a single inference pass on one observation frame.

        Args:
            images: List of multi-view raw images, each an HWC uint8 array in
                the order of ``shape_meta.images`` (e.g., [agentview, wrist] for
                LIBERO).
            text: Task instruction text; formatted internally with
                ``DEFAULT_PROMPT``.
            proprio: Raw proprioception vector (unnormalized, in dataset raw
                space).
            action_horizon: Action sequence length; ``None`` uses the config
                default (``num_frames - 1``).
            num_inference_steps: Number of diffusion denoising steps; ``None``
                uses the config default.
            infer_video: If True, runs ``infer_joint`` to also predict future
                video frames (requires ``video_dit_config.action_conditioned=false``);
                otherwise runs ``infer_action`` for actions only.
            num_video_frames: Number of video frames when ``infer_video=True``;
                ``None`` uses the config default
                (``(num_frames-1)//action_video_freq_ratio + 1``). Must satisfy
                ``T % 4 == 1``.
            rtc_prefix: RTC prefix constraint (constructed by
                :meth:`build_rtc_prefix`). ``None`` disables guidance and
                preserves bit-exact unguided behavior. Not supported when
                ``infer_video=True`` (``infer_joint``); raises an error if set.
            Other arguments are inference hyperparameters with sensible defaults.

        Returns:
            ``dict`` with keys:
            - ``action``: Denormalized raw action sequence ``np.ndarray`` of
              shape ``[T, action_dim]`` in dataset space (LIBERO gripper in 0/1,
              RoboCasa in -1/+1; prior to environment execution convention
              conversion).
            - ``model_output``: Raw normalized model output ``np.ndarray`` of
              shape ``[T, C]`` before denormalization, used by RTC to build the
              next-round prefix (guidance must run in model output space).
            - ``video``: Present only when ``infer_video=True``;
              ``list[PIL.Image]`` of predicted future frames.
        """
        if action_horizon is None:
            action_horizon = self.default_action_horizon
        if action_horizon <= 0:
            raise ValueError(f"action_horizon must be positive, got {action_horizon}")
        if num_inference_steps is None:
            num_inference_steps = self.default_num_inference_steps

        image_tensor = self._images_to_tensor(images)
        proprio_tensor = self._normalize_proprio(np.asarray(proprio))
        prompt = DEFAULT_PROMPT.format(task=text)

        if infer_video:
            if rtc_prefix is not None:
                raise ValueError(
                    "infer_video=True uses infer_joint, which does not support RTC guidance yet. "
                    "Use infer_video=false (infer_action path) for RTC evaluation."
                )
            if num_video_frames is None:
                num_video_frames = self.default_num_video_frames
            pred = self.model.infer_joint(
                prompt=prompt,
                input_image=image_tensor,
                num_video_frames=int(num_video_frames),
                action_horizon=int(action_horizon),
                negative_prompt=negative_prompt,
                text_cfg_scale=float(text_cfg_scale),
                num_inference_steps=int(num_inference_steps),
                proprio=proprio_tensor,
                sigma_shift=None if sigma_shift is None else float(sigma_shift),
                seed=seed,
                rand_device=rand_device,
                tiled=bool(tiled),
            )
            action = self._denormalize_action(pred["action"])[0]
            model_output = pred["action"].to(dtype=torch.float32).numpy()
            return {"action": action, "model_output": model_output,
                    "video": pred["video"]}

        pred = self.model.infer_action(
            prompt=prompt,
            input_image=image_tensor,
            action_horizon=int(action_horizon),
            negative_prompt=negative_prompt,
            text_cfg_scale=float(text_cfg_scale),
            num_inference_steps=int(num_inference_steps),
            proprio=proprio_tensor,
            sigma_shift=None if sigma_shift is None else float(sigma_shift),
            seed=seed,
            rand_device=rand_device,
            tiled=bool(tiled),
            rtc_prefix=rtc_prefix,
            rtc_max_guidance_weight=(
                10.0 if self.rtc_config is None else self.rtc_config.max_guidance_weight
            ),
            rtc_raw_space=self.rtc_raw_space,
        )
        action = self._denormalize_action(pred["action"])[0]
        # Raw output in normalized space: next round's RTC prefix must be built in this space.
        model_output = pred["action"].to(dtype=torch.float32).numpy()
        return {"action": action, "model_output": model_output}
