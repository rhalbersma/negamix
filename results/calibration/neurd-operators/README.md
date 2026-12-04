<!-- SPDX-License-Identifier: BSL-1.0 -->
# NeuRD operators archive

Report: `docs/neurd-operators.md`. Producer: `training/neurd_ops_experiments.py <stage>`; tables/plots:
`training/neurd_ops_report.py`. Each `*.json.gz` is a list of runs `{job, summary, trace}`; `summary.reloaded`
holds the independent best-response exploitability of the serialised and reloaded artefact; `trace` is thinned
to ~400 geometrically spaced checkpoints of the 1024 recorded.

| file | content | contract |
|---|---|---|
| exact-tune-* / exact-main-* / exact-warm-* | full-width exact, 2000 iterations, seed 1 tuning, seeds 0/42, warm start | diagnostic, outside (0,0) |
| sampled-tune-B64-* | seed-1 tuning, 100k games (its imit column is imitation v1; tuning reads current/average only) | (0,0) |
| sampled-main-B64-1000000-* / sampled-warm-B64-* | strict outcome sampling, seeds 0/42, cold 1M, warm 100k | (0,0) |
| batch-tune-* / batch-main-B1024-* / batch-main-B16384-* | lower-variance signals, retuned per batch | (0,0) |
| adam-check | KP3 exact, operator B, optimiser variants | diagnostic |
| artefacts/*.pt | NNUE deployables (current, Polyak, imitation, statistic S) of sampled-main B64 | — |
| archive-v0-no-threshold/ | recipe v0 (no logit threshold): failed on the KP3 NNUE | archived failure |
| archive-imit-v2/ | imitation v1/v2 runs (imitation network stalled/collapsed) | archived failure |
| *.png | log-log exploitability vs games / seconds / iterations, seed 0 | — |

Recipe tag in each summary: `v1` (threshold 8) or `v1-imit3` (threshold 8, imitation v3).
