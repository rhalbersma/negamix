#!/bin/bash
# SPDX-License-Identifier: BSL-1.0
# Runs the job list (one job per line: <subdir> <arm> <seed> <extra flags>) one at a time per call, starting a job
# only while the machine-wide count of autonomous_kp3* python processes is below CAP (shared machine).
# Each run resumes from its <label>.state.pt.gz.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH=training
R=results/calibration/autonomous-kp3-vr
CAP=${CAP:-4}
while read -r sub arm seed rest; do
  [ -z "$sub" ] && continue
  while [ "$(pgrep -fc '^python training/autonomous_kp3')" -ge "$CAP" ]; do sleep 20; done
  tag=$(echo "$arm $seed $rest" | tr ' -' '_' | tr -s '_')
  nice -n 19 python training/autonomous_kp3_vr.py $R/$sub --arm $arm --seed $seed $rest > $R/logs/$sub-$tag.log 2>&1 &
  sleep 5
done < "$1"
wait
