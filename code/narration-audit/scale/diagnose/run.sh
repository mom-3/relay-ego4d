set -eu
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
source env/bin/activate
python -u probe.py 448x256
