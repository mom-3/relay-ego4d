set -eu
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
source env/bin/activate
python -u "$@"
