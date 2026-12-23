#!/bin/bash
# Run five seeds of one study at the same time, 2 threads each, then merge them.
# SEEDS="10 11 12 13 14" picks other seeds (default 0 to 4).
# Usage: scripts/run_seeds.sh OUT SCRIPT [study arguments without --out, --seeds, --threads]
set -u
OUT=$1; SCRIPT=$2; shift 2
mkdir -p "$(dirname "$OUT")"
export OMP_NUM_THREADS=2 PYTHONPATH=.
pids=()
SEEDS=${SEEDS:-0 1 2 3 4}
runs=()
for s in $SEEDS; do
  runs+=("${OUT}_seed$s")
  ${PYTHON:-python} "$SCRIPT" "$@" --seeds $s --threads 2 --out "${OUT}_seed$s" > "${OUT}_seed$s.txt" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ $fail -eq 0 ] || { echo "FAILED: a seed of $OUT"; exit 1; }
${PYTHON:-python} scripts/merge_seeds.py --out "$OUT" "${runs[@]}"
