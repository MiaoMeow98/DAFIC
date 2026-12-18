#!/bin/bash
# Example runner for most datasets (not tieredImageNet — use tiered_runner.sh).
# 1) Edit paths in config/*.yaml (data_root, depth_npy_path, pretrain_path, result_root)
# 2) Activate your environment
# 3) Run from the DAFIC repo root (or copy this repo to $TMPDIR first)


# Optional: run from a local SSD / job scratch
# cp -r "$(dirname "$0")" "$TMPDIR/DAFIC"
# cd "$TMPDIR"
# REPO="$TMPDIR/DAFIC"
REPO="$(cd "$(dirname "$0")" && pwd)"

# source /path/to/your_virtual_env/bin/activate

python3 "$REPO/run_trainer.py" \
    --model_yaml cifarfs_DAFIC_1shot.yaml

# python3 "$REPO/run_trainer.py" --model_yaml mini_DAFIC_1shot.yaml
# python3 "$REPO/run_trainer.py" --model_yaml fc100_DAFIC_1shot.yaml
# python3 "$REPO/run_trainer.py" --model_yaml CUB_DAFIC_1shot.yaml
# python3 "$REPO/run_trainer.py" --model_yaml stanfordcars_DAFIC_1shot.yaml
