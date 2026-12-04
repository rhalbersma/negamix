#!/bin/bash
# SPDX-License-Identifier: BSL-1.0
# Reproduces every archived run (nice 19, single-threaded, up to 4 at a time); each run resumes from its
# <label>.state.pt.gz. jobs.txt = first wave (incl. the failed Adam-only K3/K4 arms), jobs2.txt = remedied arms.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH=training
R=results/calibration/autonomous-kp3
for j in ${@:-jobs.txt jobs2.txt}; do
  xargs -P 4 -L 1 bash -c 'nice -n 19 python training/autonomous_kp3.py '$R'/$0 --arm $1 --seed $2 > '$R'/logs/$1-$2.log 2>&1' < $R/$j
done
