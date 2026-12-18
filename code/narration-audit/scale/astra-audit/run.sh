#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=${PY:-$HOME/abl-eval/.venv/bin/python}
for script in mathcheck chronology pair_signal secondpass timeslots writer_pairs calibrated; do
  out=${script/pair_signal/pair}
  "$PY" -u "$script.py" > "$out.log"
  echo "$out.log"
done
# Optional W&B metadata pull, read-only. Use ../.report/bin/python get_wb.py > get_wb.log
