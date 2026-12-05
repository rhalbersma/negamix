#!/bin/bash
# SPDX-License-Identifier: BSL-1.0
# usage: run_batch.sh OUTDIR < plan ; each plan line is "name args...". At most 4 concurrent python workers,
# nice 19, single-threaded BLAS. Each finished run's log is gzipped (disk budget).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(realpath "$1"); cd "$(dirname "$0")/../../training"
while read -r name args; do
  [ -z "$name" ] && continue
  echo "nice -n 19 python pvb_rl_loop.py $args --out $OUT/$name > $OUT/$name.out 2>&1; gzip -f $OUT/$name/log.jsonl"
done | xargs -P 4 -I{} bash -c "{}"
