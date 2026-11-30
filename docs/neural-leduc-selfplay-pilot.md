# Width-64 neural-only self-play pilot

This is a controlled cold-start comparison on the capped 8 BB
Leduc game in PR #17. The 16-chip stack includes the one-chip ante.
The tree has 10,797 public nodes and 2,812 decision histories.
The standard fixed-limit game in PRs #18 and #19 is a distinct fixture.
All exploitability values use exact two-seat best responses,
half NashConv, and two chips per BB.

## Review and implementation

PR #18 supplies the original Numba CFR+, trust optimism and IREG
experiments. The new code adapts its trust readout and direct
active-prefix norm-preserving predictor to the capped game. It reuses
the existing sequence-form CFR+ baseline and adds a counterfactual
value extraction using the same bottom-up continuation sum. A test
compares the resulting capped regret updates with the existing CFR+
primitive, and three other tests cover optimism and the active-prefix
projection against bisection, ties, zero and extreme norms.

PR #19 documents the Kuhn neutral mode and numerical Leduc equilibrium
dimensions and postflop block structure. The archived block ranks
sum to 14 and 43 with 6 and 14 on-path. These experiments remain
diagnostics. Their matrices, supports and equilibrium data are absent
from the online solver.

PR #20 requires fitting one seat's target and re-enumerating the
other seat under the updated network for the alternating methods.
The IREG control uses the archived simultaneous two-critic
predictor/corrector. Both rounds of the IREG target are transient.
The optimism head explicitly carries the optimistic readout forward.
The regret head retains cardinal magnitude in BB, scaled by one
fixed global unit of 0.05 BB. Adding a regret head gives
64,801 parameters. The width-64 shared trunk and its existing
value, CFV, belief and policy readouts are inherited. Online fitting
supervises the regret and policy heads in all three arms. CFR+ and
IREG play regret matching, while optimism plays the explicitly
fitted policy head. Value, CFV and belief outputs are unused in the
online updates. The legacy trainer keeps its default uniform floor.
The new pilot uses 1e-7 uniform legal mass, preregistered from PR #17's
readout sensitivity control.

Every online run starts at uniform behavior with .01 BB for legal
regrets, including the positive IREG initializer. The matched tabular
control uses the same positive regrets and linear realization averaging.
The established zero-regret reference remains in PR #17. The online
checkpoint persists the network, AdamW, RNG state, configuration and
scalar histories. No per-information-set regret, strategy average,
or oracle targets persist. Each epoch's exact targets and rollout
features are discarded after use. Neural current policies are scored
independently. No neural realization-average tracker was used.

[Tabular archive](https://github.com/rhalbersma/negamix/pull/18) · [Geometry archive](https://github.com/rhalbersma/negamix/pull/19) · [Restart specification](https://github.com/rhalbersma/negamix/pull/20) · [Capped evaluator, checkpoint recovery and earlier neural history](https://github.com/rhalbersma/negamix/pull/17) · [IREG update and transient](https://github.com/rhalbersma/negamix/pull/14) · [IREG spectral diagnostics](https://github.com/rhalbersma/negamix/pull/15)

## Archived standard-Leduc replay

Only the reference and trust arms of PR #18 were replayed, using the
archived Python modules at commit `4176288`. The archive's historical
script applies the gate to the minimum of current and averaged gaps.
This replay holds its 100-update cadence, seeds and optimizer settings
and tracks the two strict sub-micro streaks independently.
Training time excludes evaluation and the separately reported 6.48 s
compilation warm-up. This is a diagnostic of the archive, separate
from the capped neural comparison.

| Seed | CFR+ average gate update | Trust current gate update | Trust average gate update |
| ---: | ---: | ---: | ---: |
| 0 | 37,400 | 29,900 | 32,500 |
| 42 | 49,600 | 26,000 | 36,000 |
| 43 | 62,600 | 20,900 | 31,800 |

CFR+ current missed the gate in all three runs. Relative to CFR+
average gate time, trust average was about 11% slower for seed 0,
2% faster for seed 42 and 37% faster for seed 43. The same-metric
replay thus gives mixed wall-clock results. The archive contains
the exact checkpoint series and separate gate timings.

## Fixed-target diagnostics

The equilibrium control uses the external LP plan only in this
diagnostic. Its readout-floor teacher measures .3423 micro-BB/hand.
The optimistic teacher uses a fixed target from 64 alternating
tabular CFR+ updates, followed by an optimistic readout calculation.
It measures 194.93 milli-BB/hand. Each fit uses 32 AdamW steps on
all 2,812 histories, with three seeds in float32 and float64.
The existing feature encoder emits float32. The float64 trial
casts those inputs and uses float64 weights and fitting.

At this budget, independently rolled-out equilibrium fits measured
1,798–1,847 milli-BB/hand, with mean policy TV .164–.174 on fixed
teacher features. The frozen optimistic targets produced relative
regret-norm errors around .80 and regret RMSE around .0146 BB.
Teacher-feature versus independently rolled-out exploitability is
recorded for both controls. Float64 made no material difference
at this accuracy. These are joint-loss, short-budget failures.
They leave open the achievable fixed-target accuracy with a stronger
fit or different loss formulation.

## Three-seed online comparison

Each method ran 12 evaluated epochs with seeds 0, 42 and 43.
One epoch visits both seats and consumes 11,248 fitting examples
across four full-projection optimizer passes. The two alternating
methods fit one seat per batch, so they take eight optimizer steps
per epoch. IREG fits both together in one batch, taking four.
All runs therefore use 134,976 training examples. Each run starts
in its own CPU process. The reported wall time combines game/setup
and measured run duration, including JIT work, exact target
generation, fitting, scoring and checkpoint writes. Common Python
module import time is outside that timer. Work counters distinguish
critic seat passes, exact BR passes, public-history forwards,
projection/diagnostic forwards, backward calls, and optimizer
examples. Both seats' realization plans are formed for a sequence
critic call. Its actual overhead is included in wall time.

| Neural method | Final current (milli-BB/hand) | Best current over all starts | Cold elapsed (s) | Target critic seat passes |
| --- | ---: | ---: | ---: | ---: |
| Alternating CFR+ | 1,403.12–1,406.14 | 1,288.62 | 6.06–6.56 | 24 |
| Alternating adaptive optimism | 1,366.20–1,373.88 | 1,296.16 | 5.79–6.52 | 24 |
| Simultaneous IREG | 1,249.15–1,251.78 | 1,249.15 | 8.33–9.45 | 48 |

At the latest tabular checkpoint within each neural wall-clock
budget, the tabular **current** policy scored 1.58–5.21 milli-BB/hand
and its **realization average** scored 6.78–13.18 micro-BB/hand.
None of the neural methods approached the 1 micro-BB threshold.
The 12-epoch budget is also shorter than the 100-checkpoint
confirmation window. IREG produced the best neural score in this
pilot while requiring more time than either alternating method.
The raw eight-epoch smoke pilot is preserved separately.

A one-seat CFR+ fit changed the other seat's prediction by median
TV .013–.016 per seed with the input features held fixed. For
optimism the corresponding range was .011–.013. The median
projected regret-norm error was roughly .16–.17 for CFR+,
.11–.12 for optimism, and .21–.22 for IREG. These measurements
confirm shared-weight interference. They do not establish whether
each affected information set worsened strategically.

An optimistic seed-42 run split at epoch 6 reproduced the
uninterrupted epoch-12 model tensors, AdamW moments, RNG state and
all exact exploitability values. The experiment stores the final
checkpoints and the machine-readable evidence. The historic
epoch-1030 checkpoint remains separate and was never loaded by
these cold runs.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
PYTHONPATH=training python -m unittest test_neural_strategic
python training/neural_restart_capacity.py --nash "$TRUSTED_NASH_PLAN"
for seed in 0 42 43
do
  for method in cfr+ optimism ireg
  do
    python training/neural_selfplay_restart.py --epochs 12 --fit-steps 4 \
      --seeds "$seed" --methods "$method" --output "$OUT/$method-$seed"
  done
done
python training/neural_restart_audit.py --baseline-only --initial-regret-bb .01 \
  --iterations 40000 --report-every 100 --curves "$OUT/cfr-matched.csv"
```

Resume with the same method, seed, output path and fit-steps,
an increased epoch limit and `--resume`. Hardware and dependencies
match PR #17. Peak process RSS and a network-encoded realization
average remain open. The recorded optimizer tensor size excludes Python
object overhead and temporary training tensors. A wider network, longer online run, or new
strategic optimizer is not supported by these results on its own.
