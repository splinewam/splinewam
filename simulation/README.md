# Distributed Simulation Evaluation

`simulation/run.py` is the unified simulation launcher supporting **LIBERO**, **LIBERO-Plus**, and **RoboCasa**. It starts a Master and environment workers, dispatches episodes, sends observations to model clients over ZMQ, receives action chunks, and records videos, per-round chunk statistics, and episode results.

Model inference is served separately by `experiments/fastwam_model_client.py`. The simulation Master listens on `--model-port`, and one or more GPU model clients connect to it. The `simulation/` package is completely model-agnostic and does not depend on `src/fastwam/`.

## Directory Structure

```text
simulation/
├── run.py
├── common/
│   ├── environment.py
│   ├── launcher.py
│   ├── master.py
│   ├── protocol.py
│   └── worker.py
└── environments/
    ├── libero.py
    ├── libero_plus.py
    └── robocasa.py
```

## Environment Setup

### LIBERO / LIBERO-Plus

1. Install LIBERO (or LIBERO-Plus), MuJoCo, `numpy`, `pyzmq`, `msgpack`, and `imageio`.
2. Fill in your local paths in `configs/libero/config.yaml` (for LIBERO) or `configs/libero_plus/config.yaml` (for LIBERO-Plus).
3. For LIBERO-Plus, if the package is not installed in editable mode, also export `LIBERO_PLUS_ROOT=<LIBERO-plus-dir>`.

### RoboCasa

Install RoboCasa, robosuite, MuJoCo, `numpy`, `scipy`, `pyzmq`, `msgpack`, and `imageio`. Set the offscreen rendering backend as needed:

```bash
export MUJOCO_GL=egl     # GPU offscreen rendering
# export MUJOCO_GL=osmesa  # CPU software rendering
```

## Launching Simulation Workers

### LIBERO-Plus (10,030 perturbation tasks across 4 suites)

```bash
python -u simulation/run.py --env libero_plus \
  --output-dir evaluate_results/libero_plus/splinewam \
  --workers-per-node 8 \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --num-trials 1 \
  --model-port 5558 \
  --resume
```

### LIBERO (standard 4 suites)

```bash
python -u simulation/run.py --env libero \
  --output-dir evaluate_results/libero/splinewam \
  --workers-per-node 8 \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --model-port 5558 \
  --resume
```

### RoboCasa (24 kitchen tasks)

```bash
python -u simulation/run.py --env robocasa \
  --output-dir evaluate_results/robocasa/splinewam \
  --workers-per-node 8 \
  --env-names all \
  --num-rollouts 50 \
  --model-port 5558 \
  --resume
```

Multi-node simulation uses standard distributed environment variables (`WORLD_SIZE`, `RANK`, `MASTER_ADDR`, `MASTER_PORT`) with identical CLI arguments on each node.

## Launching the Model Client

In the SplineWAM model environment, launch `experiments/fastwam_model_client.py` pointing to the simulation Master:

### Adaptive Row Budget Evaluation (`--exec-bsp-steps`)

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

For standard action-chunking (FastWAM) checkpoints, use `--exec-steps N`.

Use `--help` on any entry point for all options:

```bash
python -u simulation/run.py --env libero_plus --help
python -u simulation/run.py --env robocasa --help
python -u experiments/fastwam_model_client.py --help
```

## Outputs

```text
<output-dir>/
├── logs/
│   ├── master.log
│   ├── episode_specs.json
│   └── r0-w0.log
├── videos/
├── chunks/
├── results.jsonl
└── master_addr.txt
```

Each completed episode appends a line to `results.jsonl` (supporting `--resume` across restarts).
