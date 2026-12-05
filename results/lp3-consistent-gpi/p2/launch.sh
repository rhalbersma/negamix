#!/bin/bash
# SPDX-License-Identifier: BSL-1.0
# Starts the Phase-2 batch once Phase 1 and the SL diagnostics have finished (machine-wide limit of 4 workers).
cd "$(dirname "$0")/.."
while [ ! -f p1/batch.end ] || pgrep -f lp3_target_contract_sl >/dev/null; do sleep 20; done
date +%s > p2/batch.start; ./run_batch.sh p2 < p2/plan.txt; date +%s > p2/batch.end
