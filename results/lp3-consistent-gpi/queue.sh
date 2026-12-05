#!/bin/bash
# SPDX-License-Identifier: BSL-1.0
# usage: queue.sh OUTDIR < plan ; starts each "name args..." line only while fewer than 4 pvb_rl_loop python
# workers run machine-wide (nice 19, single-threaded BLAS); gzips each finished log.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(realpath "$1"); cd "$(dirname "$0")/../../training"
workers() { pgrep -f "^python pvb_rl_loop.py" | wc -l; }
while read -r name args; do
  [ -z "$name" ] && continue
  while [ "$(workers)" -ge 4 ]; do sleep 20; done
  (nice -n 19 python pvb_rl_loop.py $args --out "$OUT/$name" > "$OUT/$name.out" 2>&1; gzip -f "$OUT/$name/log.jsonl") &
  sleep 5
done
wait
