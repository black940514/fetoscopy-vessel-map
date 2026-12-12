#!/bin/bash
cd /path/to/fetreg/src
export HF_HOME=/path/to/fetreg/cache/hf TORCH_HOME=/path/to/fetreg/cache/torch TMPDIR=/path/to/fetreg/cache/tmp HF_HUB_DISABLE_XET=1 PIP_CACHE_DIR=/path/to/fetreg/cache/pip
rm -f ../runs/week1.done ../runs/week1.failed
for m in unet_r34 dinov2_b; do
  ../.venv/bin/python train.py --model $m --seed 0 || { touch ../runs/week1.failed; exit 1; }
done
touch ../runs/week1.done
