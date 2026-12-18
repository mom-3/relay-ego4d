#!/usr/bin/env bash
# Qwen3-VL BF16 on H200. Match the original FP32 reduction, do not contract operations.
set -eu
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_90 -Xcompiler=-fPIC -shared --fmad=false norm.cu -o norm.so
