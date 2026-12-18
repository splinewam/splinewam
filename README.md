# SplineWAM

Official codebase for **SplineWAM: Adaptive Action Horizons for World Action Models via B-Spline Representations** (**ICLR 2027**).

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://arxiv.org/abs/2609.39873)
[![arXiv](https://img.shields.io/badge/arXiv-2609.39873-b31b1b.svg)](https://arxiv.org/abs/2609.39873)
[![Project Page](https://img.shields.io/badge/Project_Page-SplineWAM-2ea44f.svg)](https://splinewam.github.io/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-ffd21e.svg)](https://huggingface.co/sharinka0715/splinewam)

Built on top of [FastWAM](https://github.com/yuantianyuan01/FastWAM), this repository implements **SplineWAM**:
- Adaptive cubic B-spline action representation (`scripts/build_action_bsp.py`, `src/fastwam/utils/bsp_helpers.py`),
- Knot-aligned video–action supervision (`bspline_video_action_align: true`),
- Distributed evaluation on LIBERO, LIBERO-Plus, and RoboCasa.

## Contents

- [Installation](#installation)
- [Model Preparation](#model-preparation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Pretrained Checkpoints](#pretrained-checkpoints)
- [Evaluation](#evaluation)
- [Acknowledgements](#acknowledgements)
- [BibTeX](#bibtex)

## Installation

```bash
conda create -n splinewam python=3.10 -y
conda activate splinewam
pip install -U pip
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install torchcodec==0.6.0
pip install -e .
```

## Model Preparation

This step is required before training or inference.

First, set the directory where Wan2.2 backbone checkpoints are cached (optional, defaults to `./checkpoints`; required files are downloaded automatically on first use):

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
```

Second, initialize the ActionDiT backbone weights interpolated from Wan2.2 DiT:

```bash
python -u scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda \
  --dtype bfloat16
```

## Dataset Preparation

### 1) Download Datasets

#### LIBERO

We use the preprocessed LeRobot-format LIBERO dataset released by FastWAM:

- https://huggingface.co/datasets/yuanty/LIBERO-fastwam

Download the four `.tar.gz` archives and extract them into `data/libero/`:

```bash
mkdir -p data/libero
cd data/libero

# Download the 4 archives from Hugging Face, then extract:
for f in *.tar.gz; do
  tar -xzf "$f"
done
```

After extraction, the directory should look like:

```text
data/libero/
├── libero_10_no_noops_lerobot/
├── libero_goal_no_noops_lerobot/
├── libero_object_no_noops_lerobot/
└── libero_spatial_no_noops_lerobot/
```

#### RoboCasa

Download the 24-task MimicGen demonstration dataset (300 demonstrations per task) using the official [RoboCasa](https://github.com/robocasa/robocasa) dataset script and convert it to LeRobot format under `data/robocasa_mg_lerobot/` with three cameras (`base1`, `base2`, `wrist`), 7-D proprioception, and 7-D delta EEF + gripper actions.

### 2) Build Cubic B-Spline Action Columns

Run `scripts/build_action_bsp.py` to adaptively fit cubic B-splines and write the `action_bsp` column (`36 × 8`: `[t, x, y, z, ax, ay, az, gripper]`) into the LeRobot parquet files in place:

```bash
# LIBERO (target mean compression ratio 1.5; or pass --max-error 0.01)
python -u scripts/build_action_bsp.py \
  --root data/libero \
  --output-column action_bsp \
  --chunk-size 30 \
  --ratio 1.5

# RoboCasa (target mean compression ratio 1.5; or pass --max-error 0.08)
python -u scripts/build_action_bsp.py \
  --root data/robocasa_mg_lerobot \
  --output-column action_bsp \
  --chunk-size 30 \
  --ratio 1.5
```

## Training

### 1) Precompute T5 Text Embedding Cache

```bash
# LIBERO
python -u scripts/precompute_text_embeds.py task=libero_splinewam

# RoboCasa
python -u scripts/precompute_text_embeds.py task=robocasa_splinewam
```

Multi-GPU precomputation is also supported via `torchrun`:

```bash
torchrun --standalone --nproc_per_node=8 scripts/precompute_text_embeds.py task=libero_splinewam
```

### 2) Train SplineWAM

Both `libero_splinewam` and `robocasa_splinewam` enable cubic B-spline actions (`use_bspline_action: true`), knot-aligned video supervision (`bspline_video_action_align: true`), and joint video–action training (`model.loss.lambda_video: 1.0`) by default.

```bash
# LIBERO (single-node 8 GPUs, global batch size 128, 10 epochs)
bash scripts/train_zero1.sh 8 task=libero_splinewam

# RoboCasa (ZeRO-1 or ZeRO-2, 4 epochs)
bash scripts/train_zero1.sh 8 task=robocasa_splinewam
# bash scripts/train_zero2.sh 8 task=robocasa_splinewam
```

Training outputs (resolved `config.yaml`, `dataset_stats.json`, logs, and `checkpoints/weights/step_*.pt`) are saved to `runs/<task>/<run-id>/`. For multi-node training, set `WORLD_SIZE`, `RANK`, `MASTER_ADDR`, and `MASTER_PORT`.

Standard action-chunking FastWAM configs (`task=libero_fastwam`, `task=robocasa_fastwam`) are also included for reference.

## Pretrained Checkpoints

Pretrained SplineWAM checkpoints for LIBERO and RoboCasa are available on Hugging Face:

- https://huggingface.co/sharinka0715/splinewam

| Checkpoint | Benchmark | Subdirectory | Weights |
| --- | --- | --- | --- |
| `splinewam_libero` | LIBERO / LIBERO-Plus | `splinewam_libero/` | `step_021700.pt` |
| `splinewam_robocasa` | RoboCasa (24 tasks) | `splinewam_robocasa/` | `step_032152.pt` |

Download all released checkpoints with the Hugging Face CLI:

```bash
hf download sharinka0715/splinewam --local-dir checkpoints/splinewam_release
```

Each subdirectory contains `config.yaml`, `dataset_stats.json`, and `checkpoints/weights/step_*.pt`, and can be passed directly to `--run-dir` in [Evaluation](#evaluation) (e.g., `--run-dir checkpoints/splinewam_release/splinewam_libero` or `--run-dir checkpoints/splinewam_release/splinewam_robocasa`). Inference only requires the Wan2.2 backbone files (downloaded automatically on first use); `preprocess_action_dit_backbone.py` is only needed when training from scratch.

## Evaluation

Evaluation uses a decoupled server–client architecture so the simulator (`simulation/run.py`) and the policy (`experiments/fastwam_model_client.py`) can run in separate conda environments or across machines.

### 1) Prepare Simulation Environments

- **LIBERO / LIBERO-Plus**: Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) or [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) with `pip install mujoco==3.3.2` (matching the dataset MuJoCo version), and fill in your local paths in `configs/libero/config.yaml` or `configs/libero_plus/config.yaml`. For LIBERO-Plus, export `LIBERO_PLUS_ROOT=<LIBERO-plus-dir>` if not installed in editable mode.
- **RoboCasa**: Install [RoboCasa](https://github.com/robocasa/robocasa) and `robosuite`.

### 2) Launch Simulation Workers

```bash
# LIBERO-Plus (10,030 tasks across 4 suites)
python -u simulation/run.py --env libero_plus \
  --output-dir evaluate_results/libero_plus/splinewam \
  --workers-per-node 8 \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --num-trials 1 \
  --model-port 5558 \
  --resume

# RoboCasa (24 kitchen tasks)
python -u simulation/run.py --env robocasa \
  --output-dir evaluate_results/robocasa/splinewam \
  --workers-per-node 8 \
  --env-names all \
  --num-rollouts 50 \
  --model-port 5558 \
  --resume
```

### 3) Launch Model Client

Run the model client with an adaptive row budget (`--exec-bsp-steps`):

```bash
# LIBERO-Plus (row budget H = 12)
python -u experiments/fastwam_model_client.py \
  --env libero_plus \
  --run-dir runs/libero_splinewam/<run-id> \
  --master-addr-file evaluate_results/libero_plus/splinewam/master_addr.txt \
  --model-port 5558 \
  --exec-bsp-steps 12 \
  --min-delay 0 --max-delay 0

# RoboCasa (row budget H = 20)
python -u experiments/fastwam_model_client.py \
  --env robocasa \
  --run-dir runs/robocasa_splinewam/<run-id> \
  --master-addr-file evaluate_results/robocasa/splinewam/master_addr.txt \
  --model-port 5558 \
  --exec-bsp-steps 20 \
  --min-delay 0 --max-delay 0
```

See [`simulation/README.md`](simulation/README.md) for standard LIBERO evaluation, multi-node workers, and full CLI options.

## Acknowledgements

This codebase is built upon [FastWAM](https://github.com/yuantianyuan01/FastWAM) and [Wan2.2](https://github.com/Wan-Video/Wan2.2). Simulation evaluation uses [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), and [RoboCasa](https://github.com/robocasa/robocasa).

## BibTeX

If you find this work useful, please cite:

```bibtex
@inproceedings{guo2027splinewam,
  title     = {SplineWAM: Adaptive Action Horizons for World Action Models via B-Spline Representations},
  author    = {Guo, Jun and Han, Xiaoshen and Li, Qiwei and Sun, Nan and Li, Peiyan and Wang, Heyun and Lai, Hang and Zhang, Weinan and Li, Xinghang and Liu, Huaping},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
