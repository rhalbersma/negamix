# KP3 and KP13 native root S0 certification

The 128/32 Phase E checkpoint pairs pass sustained native root deployment on
KP3 and KP13. The certified configuration uses the #108 root-mode nested
PDCFR+ search at horizon d1, native incremental C++ NNUE inference and explicit
ranges. It serves the complete deployed policy from a persistent root search.
It runs 256 outer rounds per invocation, 256 nested rounds when correction is
needed, checks every 16 local rounds, and uses a 0.0002 local certificate
tolerance in native payoff units.

Each seed starts cold. All 64 invocations are retained and charged. The
consecutive certification window covers invocations 33–64. Both seeds must
remain strictly below 1 mBB/hand at every point in that window. The version-1
per-decision budgets are 2 s for KP3 and 5 s for KP13. They are measured limits
for this protocol. The driver audits observed invocation times and has no
hard deadline interrupt. Offline best-response scoring is charged separately
from root search and policy readout. The report retains the total wall time
including setup, network export and audit.

The source Phase E checkpoints scored 0.0476/0.0513 mBB on KP3 and
0.0432/0.0257 mBB on KP13 (seeds 0/42) in the exact own-strategy Bayesian
context recorded at the end of their windows. The certified root solve has
higher exploitability than those direct policies. This calibration establishes
the native deployment gate and its cost.

## Measured certified window and cost

| Game | Seed | Worst / median / final mBB | Median / max invocation ms | Wall s for all 64 invocations | Histories | Regret rows | NNUE evaluations | Peak engine MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KP3 | 0 | 0.793 / 0.639 / 0.567 | 57.96 / 110.81 | 3.876 | 90,444,560 | 7,864,992 | 98,304 | 0.124 |
| KP3 | 42 | 0.788 / 0.646 / 0.566 | 58.01 / 92.56 | 3.783 | 90,411,512 | 7,862,400 | 98,304 | 0.124 |
| KP13 | 0 | 0.696 / 0.575 / 0.502 | 116.12 / 236.35 | 7.767 | 660,290,912 | 7,522,944 | 98,304 | 0.662 |
| KP13 | 42 | 0.693 / 0.573 / 0.462 | 131.61 / 230.92 | 9.048 | 670,718,576 | 7,686,848 | 98,304 | 0.662 |

Move timing includes root search and stitched readout. The machine-readable summary also
reports process peak RSS and overall calibration wall time.

## Counter and deployment checks

The audit differences cumulative native counters at successive invocations.
It verifies visits, regret rows, NNUE evaluations, boundary requests,
interventions and the root timing identity. #108’s history aggregate omits
boundary histories. The raw report preserves that field and the audit records
the omitted count explicitly. The certified total includes root, nested,
provisional, deployment and boundary histories. The driver's
`public_expansions` counter in this root configuration counts boundary
requests. The active root horizon is fixed.

The deployed profile returned by the native stitched-average readout is scored
by the native evaluator and independently by the Python best response.
Phase E checkpoints and paired source windows are verified by SHA-256 and exact
certificate identity. The driver is pinned at `0fa825fd`. Its core source tree
matches `78c19ed`. The reports retain compiler and interpreter versions and
SHA-256 provenance for the built search and inference extensions. They also
contain native versus PyTorch policy/value checks and incremental accumulator
parity.

## Scope and integration

This is the #108 root-mode endpoint for the PDCFR+ checkpoint lineage. It
certifies one root invocation per row and the resulting complete strategy.
Per-public-state continual resolving remains a distinct path. After the counter review, #108 commit `6438ee6` added entry-range timing and
resolver-local regret-row accounting. The paired resolve-mode audit for that
revision is pending. Uniform B/BH search and #112’s adaptive controller
require their own measured deployments.
The audits and checkpoint pairs are reusable for those configurations.

The existing automated controller does not yet emit the version-1
`decision_budget` in its S0 request or enforce the full counter
reconciliation. The sidecar ties this certification to the exact Phase E
identity and preserves the raw driver result. It leaves the neural dependency
fingerprints intact.

## Reproduction and artifacts

Use the #108 checkout at `0fa825fd` and build `negamix_search` in `cpp` and
`negamix_search_ext` and `negamix_ext_cpp` in `cpp-ext` (GCC Release). Set
`NEGAMIX_CONTROLLER_ROOT` to the #105 checkout. Expose both build directories
and the controller `training` directory on `PYTHONPATH`. Extract
`kuhn-resume.zip` and `kuhn13-resume.zip` from the primary calibration report
into `RUNS`. Use the config from the certified trace archive for
`NEGAMIX_S0_CONFIG`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python training/certify_native_root_s0.py RUNS \
  results/calibration/report/matrix.json OUTPUT \
  --game kuhn --driver-training S8_CHECKOUT/training \
  --move-budget-ns 2000000000 --local-gap 0.0002
```

For KP13 use `--game kuhn13 --move-budget-ns 5000000000`. Archives contain
the plans, configs, full per-decision metrics and counter reconciliations.
The eight- and 32-round settings are preserved as failed-gate controls.
