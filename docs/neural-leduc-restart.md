# Neural Leduc restart and reproducibility

This first restart PR verifies the archived width-64 model and establishes
the cold capped-Leduc tabular control. It adds no model heads or training
changes. The fixed-target capacity work and the three online neural-only
pilots belong in subsequent experiments, after this evaluation contract
is in place.

## Recovered implementations and state

| Implementation | Checkpoint and evidence |
| --- | --- |
| Historical width-32 neural-only | `training/neural_only.py`; same capped tree, with value, CFV and policy outputs. |
| Historical width-64 neural-only | `training/neural_wide.py`; original width-ablation, restart, and Nash-reference continuation in PRs #1, #2 and #4. The legacy stack shares an 83-to-256 transformer across two perspectives, concatenates them for a 512-to-64 layer and a second width-64 layer. Its 25-output head contains value, six CFVs and 18 action logits. A separate 54-output head estimates action-conditional beliefs. There are 63,631 parameters. |
| R-NaD and Ataraxos-style pilots | `training/rnad_leduc.py` and `training/ataraxos_leduc.py`, PR #5. Existing local archives under `/workspace/work/rnad`. |
| Negamix B and exact projection diagnostics | PR #6. Existing archives under `/workspace/work/negamix-b` and `/workspace/work/mmd-refocus`. The 4,096-feature transformer, explicit nine-output joint-belief head and optional policy residual define a separate checkpoint format. |
| Kuhn neural projection controls | PR #9. Existing archives under `/workspace/work/neural-kuhn`. The exact per-information-set residual correction is an oracle control. |

The newest verified legacy width-64 archive is
`/workspace/work/negamix-w64-nash`, epoch **1030**, seed **42**.
The original epoch-220 run is under `/workspace/work/negamix-w64`.
The continuation contains a 14,781,389-byte resume file with the model,
magnet, five-epoch replay buffer, NumPy RNG and configuration. The audit
checks strict model and magnet loading, equality with the epoch-1030
snapshot, realization agreement with the archived league file, and
exact exploitability against the original log. The manifest includes
SHA-256 digests. The historical trainer recreates AdamW at every epoch.
Its checkpoint therefore carries no optimizer moments.

Two temporary continuations using the existing CLI started at 1030.
One proceeded directly to 1032 and the other stopped at 1031 before
resuming to 1032. Model and magnet tensors, replay tensors, RNG state
and exact evaluation fields matched bit-for-bit. Source archive hashes
were unchanged. These transitions exercise the historical MMD trainer.

[Width-64 continuation](https://github.com/rhalbersma/negamix/pull/4) · [Negamix B and projection](https://github.com/rhalbersma/negamix/pull/6) · [Kuhn controls](https://github.com/rhalbersma/negamix/pull/9)

## Game and metric

This run uses the full enumerated **capped 8 BB Leduc** tree
`Game(16)`. Two players hold one private card from a six-card deck
with two copies of each of three ranks. A single board card is dealt
after the first betting round. One chip is the ante and two chips
make one BB. The 16-chip stack includes the ante. Seat 0 opens both
streets. The implementation permits at most four bets per street
and sizes full raises by eligible powers of two, with all-in as a
separate available size when legal. A pair with the board outranks
unpaired hands at showdown. The tree has 10,797 public nodes, 2,812
decision histories and 11,949 sequence entries per seat.
The earlier standard OpenSpiel-style fixture has different betting
rules and remains a separate benchmark.

The reported quantity is half NashConv, with exact best responses
for both seats. For the sum of seat BR values in chips the multiplier
is 250,000 to obtain micro-BB/hand. The Python and compiled BR
implementations agree to within 1e-12 chips on the audited profiles.
The external equilibrium value is -0.0671377547 chips for seat 0.
It evaluates near numerical zero, and the CFR+ update uses no LP
plans or equilibrium information.

The recovered model scores **251,813.484 micro-BB/hand**. The one-forward
inference and enumerated policies agree within 2.63e-7 on 30 audited
public histories. The logged Nash-reference loss, 3.5216 milli-BB/hand,
measures a fixed opponent. Keep it separate from exact exploitability.

The legacy neural readout mixes 1e-5 uniform mass into each legal
policy row so that Bayesian reach updates remain defined. As an
offline control, applying this readout floor to the external
equilibrium behavior raises exploitability to **34.229 micro-BB/hand**.
Uniform mixing of 1e-6 and 1e-7 gives 3.423 and .342 micro-BB/hand
respectively on that same reference. This is a sensitivity measurement
for one equilibrium completion. It motivates testing the readout
floor and unreachable-history handling before interpreting a
micro-BB neural projection failure.

## Cold alternating CFR+ control

The uniform cold start uses zero regrets and linear realization
averaging. Each iteration performs two alternating seat updates.
Current and averaged exploitabilities are evaluated independently
every 100 updates. Confirmation requires 100 consecutive evaluated
checkpoints strictly below 1 micro-BB/hand.

| Updates | Current (micro-BB/hand) | Realization average (micro-BB/hand) |
| ---: | ---: | ---: |
| 0 | 1,947,712.099 | 1,947,712.099 |
| 10,000 | 2,413.262 | 15.028 |
| 100,000 | 1,070.238 | 1.134 |
| 150,000 | 643.045 | .836 |
| 200,000 | 911.555 | 1.002 |

The 10,000-update point reproduces the prior capped CFR+ trace.
The 200,000-update run used 400,000 seat updates and 8,004 BR seat
passes. Training and evaluation took 65.86 and .85 seconds respectively,
excluding JIT compilation. Current and average ran on the same orbit.
The average reached a minimum of .622 at 197,000 updates, with a
maximum streak of 34 checkpoints across the run. The 100-checkpoint
gate remained open. The stored policy, regrets and averaging
accumulators use 573,552 bytes. Timings are from a CPU-only AMD
EPYC 9V74 cloud VM with a two-CPU quota and should be remeasured on
the target Xeon and GTX 1050 Ti.

## Reproduce

The archived state is a trusted local input. The PR carries its
fingerprints and measured logs, while the existing checkpoint
directory retains the weights and replay archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python training/neural_restart_audit.py --archive "$ARCHIVE" \
  --iterations 200000 --report-every 100 --curves "$CURVES"
python training/test_legacy_width64_resume.py --archive "$ARCHIVE" \
  --temp-base "$SCRATCH"
```

Recorded versions are Python 3.12.14, NumPy 2.5.5, PyTorch 2.15.0+cpu,
SciPy 1.18.1 and Numba 0.68.1. The compiled helpers use the existing
`@njit` defaults. PyTorch uses two threads and BLAS one. No native
C++ program or GPU was used. The replay test requires transient space
for two run directories.

## Open work

Validate fixed-target regret, magnitude, CFV and optimistic-readout
representation and compare precisions before online training. Then
use the recovered capacity as the starting architecture for
three-seed **cold** pilots, with transient exact targets and a
checkpointed network as the persistent strategic state. The recovered
historical model is an evaluator and compatibility fixture for these
pilots. The adaptive CFR+ speedup and the IREG scale and spectral
claims still require independent reproduction on their stated games.
The existing IREG PRs are research notes and do not supply an
implementation or raw runs to this PR.

[IREG scale transient notes](https://github.com/rhalbersma/negamix/pull/14) · [IREG spectral notes](https://github.com/rhalbersma/negamix/pull/15)
