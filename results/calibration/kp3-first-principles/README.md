# KP3 first principles archive

Report: `docs/kp3-first-principles.md`. Each `*.json.gz` is a list of runs `{summary, trace}`. The summary holds
first and sustained crossings per unit (iterations, games, terminals, seconds) for current, average and, for neural
runs, deploy (Polyak). The trace is thinned geometrically to about 400 points.

- `audit/audit.json`: A1–A6 (`training/kp3_fp_audit.py`)
- `s0-ceiling/`: full-width tabular rules (`kp3_fp_experiments.py s0 --iters 20000`)
- `sampling-ladder/`: S1–S4 tabular (`sampling --games 1000000 --batch 256`; `--games 16000000 --batch 1024`;
  `growth`; diminishing-step arms)
- `representation-ladder/`: R1–R4 full width and strict S3 (`rep ...`)
- `maintenance/`: warm starts from the LP equilibrium (`maint --iters 2000`)
- `*.png`: log-log curves (`training/kp3_fp_report.py`)

Commands run from `training/` with
`nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
