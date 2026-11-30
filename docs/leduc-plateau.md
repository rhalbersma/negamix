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

CFR+ establishes independent convergence below 1. Baseline MMD regresses
without approximation, so widening alone cannot resolve the learning-rule
failure observed in this control. The predictor evaluates a provisional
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
