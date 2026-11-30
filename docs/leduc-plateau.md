# Capped 8 BB Leduc plateau audit

The seed-42 width-64 self-play run completed 220 epochs. Its best exact Ivey
exploitability was 428.01 mbb/hand at epoch 218. The baseline archive remains
available in the original workspace. This PR contains offline diagnostics and
independent tabular self-play. The original learner configuration is unchanged.

## Correctness

An independent enumeration of the 120 ordered physical-card deals reproduces
the sequence-form payoff matrix. For the LP equilibrium and the epoch-220
network, SciPy LP best-response values agree with the recursive evaluator to
within 4.75e-10 half-big-blinds. The root equilibrium value to seat 0 is
−0.03356888 BB. The zero-sum best-response sum is measured in half-big-blinds.
Multiplying by 250 converts it to seat-averaged mbb/hand.

Across the epoch-220 on-policy public tree, physical-card Bayesian posteriors
matched to 4.45e-16 and the one-history inference API matched the batched
enumeration to 9.59e-7. The inference interface takes the public state and
internal range factors. This audit does not validate an external opponent
integration. The acting rank selects a row only after inference. Illegal
actions and incompatible deals have zero probability. All 2,812 decision
histories had distinct float32 feature-and-mask inputs in this snapshot.
That observation leaves open near-collisions and collisions under other
range assignments.

The independently implemented conditional critic and local MMD update match
the baseline target to 3.34e-16. Conditional action values divide out compatible
opponent and chance reach, convert half-BB to BB and flip signs by seat.
Direct single-history policy interventions agreed with the counterfactual reach and payoff derivative to 2.78e-16 half-big-blinds.
The baseline refreshes the magnet before updates 0, 5, 10, and so on.
The tabular baseline starts from uniform legal actions. It omits the neural
player's explicit exploratory mixture and replay fitting.

## Tabular learning

| Run | Updates | Last iterate | Realization-plan average |
| --- | ---: | ---: | ---: |
| Alternating CFR+ | 10,000 | 2.4133 | 0.0150 |
| MMD, refresh every 5 | 4,000 | 1662.70 | 147.07 |
| MMD, fixed magnet | 4,000 | 784.73 | 97.54 |
| MMD, annealed regularization | 4,000 | 1223.31 | 143.15 |
| MMD, alternating seats | 4,000 | 817.16 | 77.44 |
| MMD, stale critic by 4 updates | 4,000 | 2055.90 | 243.57 |
| MMD, fixed and annealed | 4,000 | 1186.46 | 95.02 |
| MMD, predictor and annealing | 8,000 | 109.16 | 12.61 |

All scores are exact Ivey mbb/hand. CFR+ uses a linear average, MMD a uniform
average of realization plans. Each alternating MMD step updates one seat.
Each CFR+ iteration updates both. The four-step stale critic is a controlled
lag proxy for replay. Actual neural replay also mixes five feature/target
generations and does not implement one stale critic.

CFR+ establishes independent convergence below 1. MMD supplies labels for the policy head in the neural learner. The tabular
control applies those labels directly as the next policy. Its regression
shows that exact adoption under this schedule can fail. The fitted network
may take a different update because of shared weights, feature changes and
replay. The [matched MMD target audit](mmd-target-audit.md) tests these effects on saved checkpoints. The predictor evaluates a provisional
policy only during offline training.

## LP capacity and gradients

The supervised arms use conditional policies from the LP on positive
own-reach information sets. They update using their own endogenous range
features and evaluate exact Ivey. These weights are separate diagnostic
models. They have never initialized the self-play baseline.

A one-hot public-history linear policy with 50,616 weights reaches 0.99488
mbb/hand at optimizer step 1,200, using a single lookup/softmax with the same
exploration mixture. This is a small-game representational control. The stock
64-wide dense model reached 52.77 by epoch 70 and regressed to 138.84 at
epoch 80, while Nash loss continued to improve. Dense fitting still leaves
feature sharing, target selection, and optimization confounded.

On 16 replay batches from the baseline epoch-220 state, weighted mean
backbone gradient norms for value, CFV, policy and belief were 0.00227,
0.00399, 0.00124 and 0.00146. Mean policy cosine with each other objective
was positive and small (0.014 to 0.123). This snapshot shows CFV gradient
dominance and little alignment. It does not establish persistent destructive
interference or isolate its impact on exploitability.

## Reproduce

Use the dependencies from the width-64 run and NumPy-compatible
`numba==0.68.1` with `llvmlite==0.50.0`. Run with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Set `RUN` to the trusted baseline
directory and `OUT` to a fresh writable directory. Outputs include per-arm CSV
and tabular realization plans or evaluated neural checkpoints.

```sh
python training/audit_leduc.py "$RUN"
python training/gradient_leduc.py "$RUN/resume.pt"
python training/tabular_leduc.py cfr+ --nash "$RUN/nash_16.npz" --output "$OUT/cfr.csv" --iterations 10000 --report 250
python training/tabular_leduc.py mmd --nash "$RUN/nash_16.npz" --output "$OUT/refreshed.csv" --iterations 4000
python training/supervised_leduc.py --nash "$RUN/nash_16.npz" --output "$OUT/dense64" --epochs 80
python training/history_policy_leduc.py --nash "$RUN/nash_16.npz" --output "$OUT/history_logits"
```

For the MMD controls, add one of `--refresh 0`, `--anneal 100`,
`--alternating`, `--lag 4`, or combine fixed and annealed. The predictor
uses `--predictor --anneal 100 --iterations 8000 --report 200`.

## CFR+ self-play distilled into a neural policy

Distilling the CFR+ realization average into the same one-hot history
architecture reached **0.871 mbb/hand** at step 1,000. The training labels were
generated entirely by CFR+ self-play. The LP plan was used only to report
Nash-reference loss. The exported logits are indexed by the public decision
history order `Game(16).ids`. Given that public history and legal action
mask, the model uses one embedding lookup and softmax. The player selects the
row for its actual rank. Exported weights were loaded and independently
re-evaluated at 0.87088 mbb/hand exact Ivey.

```sh
python training/history_policy_leduc.py --nash "$RUN/nash_16.npz" --cfr-average "$OUT/cfr.npz" --output "$OUT/cfr_history" --iterations 6000
python training/history_policy_leduc.py --nash "$RUN/nash_16.npz" --verify-weights results/leduc-plateau/cfr_history_weights.npz
```

This satisfies the numerical target for the history-indexed diagnostic agent.
It does not establish a sub-1 result for the shared-feature architecture
or the epoch-220 MMD self-play baseline. Training a CFR+ tabular teacher is
specific to this small benchmark.

## Structured features and auxiliary objectives

The sparse arms use learned embedding tables keyed by discrete public
combinations of street, board, actor, pot, remaining stack, and betting
state. The richer variant adds ordered betting suffixes and separate
street sequences. These inputs change with public actions. Continuously
changing belief inputs remain in the original dense transformer. The
experiment does not claim incremental inference speedups from these tables.

The original structured arm (706,639 parameters) reached 42.83 mbb/hand at
epoch 70 and regressed to 97.03 at epoch 80. The 1,048,399-parameter richer
arm reached 58.50 by epoch 50. A 304,719-parameter deep dense model reached
52.36 at epoch 60. The 247,695-parameter history-embedding model reached
61.08 at epoch 80. Adding shared layers on top of history embeddings
therefore did not recover the accuracy of direct history logits under
this optimizer and budget.

| Width-64 control | Exact Ivey at epoch 30 |
| --- | ---: |
| Policy only, reach floor 0.05 and policy coefficient 0.12 | 180.73 |
| Add shared value | 242.14 |
| Add shared value and CFV | 265.41 |
| Add shared value, CFV and belief | 258.19 |
| All objectives with independent auxiliary backbone | 141.49 |
| Policy only, uniform positive LP own-reach rows | 290.38 |
| Policy only, conditional action-value spread weighting | 389.56 |

The multi-task and separate-backbone configurations share the policy
coefficient and optimizer settings. The independent auxiliary backbone
adds parameters but removes auxiliary gradients from the policy path.
Uniform weights use the default policy coefficient of 1.0, matching the original 64-wide capacity arm. The strategic weighting arm matches the 0.12 policy-only control. Strategic weights multiply reach-based weights
by the exact current critic's legal action-value spread plus 0.1. The
short runs support keeping policy-only training as a control. They do not
isolate long-run multi-task effects.

A separate exact tabular predictor run with zero regularization and a
delayed realization average reached 7.70 mbb/hand at update 12,000.
Its last iterate measured 32.67. The validation used
`--predictor --tau 0 --average-start 2000 --iterations 12000 --report 250`.

The two-CPU budget went to the diagnostic controls. The saved baseline
was neither extended nor overwritten.

Tabular five-generation replay uses the exact minimizer of the
per-history policy cross-entropy of the cached targets. The fixed weights
mix half expected public visits and half uniform generation/history coverage.
At update 4,000 this control measured 568.82 for the current iterate
and 96.96 for the realization-plan average. It improved on the no-replay
control at that endpoint without demonstrating convergence. This differs
from the stale-critic-only proxy, which worsened the average to 243.57.
Reproduce the five-generation control with `--replay 5`.

For the capacity sweep, append the indicated flags to the supervised
command above. Auxiliary and weighting comparisons use 30 epochs.

| Arm | Flags |
| --- | --- |
| Dense 32 | `--width 32` |
| Deep dense | `--width 256 --depth 3` |
| History embedding | `--encoding history --embedding-width 64` |
| Structured 0.71M | `--encoding structured --width 256 --embedding-width 768` |
| Structured 1.05M | `--encoding structured-rich --width 256 --embedding-width 512 --epochs 50` |
| Structured 9.95M | `--encoding structured-rich --width 256 --embedding-width 6144 --epochs 20` |
| Matched policy only | `--policy-weight .12` |
| Progressive shared auxiliary losses | `--aux 1`, `--aux 2`, `--aux 3` |
| Separate auxiliary backbone | `--aux 3 --separate-auxiliary` |
| Uniform policy labels | `--reach-floor 1` |
| Strategic policy weights | `--policy-weight .12 --strategic` |


The 9,952,591-parameter rich sparse arm reached 89.11 mbb/hand
at epoch 20. This short run matches the smaller rich encoder's first 20 epochs.
The tested smaller sparse models provided no evidence that scaling toward
90M parameters would fix the remaining gap, so the conditional 90M arm was
skipped.

The longer predictor trial (`--predictor --eta .15 --tau 0 --average-start
10000 --iterations 40000 --report 1000`) ended at 21.82 mbb/hand on its
average. The step-size and averaging window differ from the faster
predictor run. The best sampled average across the tested MMD variants
was 7.37 mbb/hand at update 10,000 of the zero-regularization predictor
with step size 0.25. None of the sampled MMD variants reached 1.

All 221 epoch-indexed baseline policy and Ivey archive pairs were verified
present. Re-evaluating epoch 220 reproduced its exact Ivey score and all
four saved realization arrays exactly. A second independent CFR+ history
distillation reproduced the 0.87088 mbb/hand export at step 1,000.
