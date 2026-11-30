# Generic neural self-play regression ladder

License: Boost Software License 1.0.

## Scope and reproducibility

This milestone uses one explicit-history solver for Matching Pennies, RPS, perturbed RPS, Kuhn and standard fixed-limit Leduc. It builds on the tabular reference in PR #11, strategic controls in PRs #18–19, and frozen-feature experiments in PRs #23–24. PRs #25–26 remain the unsafe and safe search baselines. No frozen strategic checkpoint or search implementation changed.

The experiment compares alternating CFR+ and signed alternating DCFR with identical tree and payoff semantics in the tabular and neural arms. Seeds 0, 42 and 43 use the same initial strategic states in the two arms. Matrices use seeded independent Dirichlet rows with starting regret mass 0.1. Poker starts with zero regrets. There are no equilibrium labels. Matrix utility units are the literal payoff-table units. Kuhn uses one ante chip as a BB-equivalent. Leduc uses two native chips per BB and the same standard fixed-limit public tree and physical deal model as PR #24. Every metric reports half NashConv, scaled by a million.

## Recursive implementation

The adapter supplies explicit states, ordered legal edges, chance probabilities, signed seat-0 terminal payoff, and each player's public-observation and private-channel IDs. Compilation checks each repeated information set for identical own parent sequence, action count and observation/channel. Preorder propagates each player's own action reach. Reverse preorder is the recursive value backup. A target information set pools the seat's counterfactual action values across histories using chance times opponent action reach. The target's own reach is excluded from regret updates. Terminal histories under exact chance provide an independent sequence recursion for the best response. At each own information set this evaluator maximizes only after pooling compatible histories.

The strategy traversal runs before each seat update, so seat 1 sees the newly updated seat 0 policy. The weighted average uses the policy at the start of the outer iteration. Its contribution for a row is the player's own realization reach times behavioral action probabilities, sampled once at the information set. A zero average row has a masked uniform completion. CFR+ adds instantaneous regret then takes the positive part. With DCFR, iteration `t` starts at one, adds instantaneous regret, then multiplies the resulting positive and negative accumulators by `t^alpha/(1+t^alpha)` and `t^beta/(1+t^beta)` respectively. The signed accumulator persists. Only its positive part participates in regret matching. Discounting all strategy contributions at the end of iteration `t` by `(t/(t+1))^gamma` is equivalent after normalization to weights `t^gamma`. The two variants use `gamma=1` and `gamma=2` respectively. Regret discount and average weighting are independent configuration inputs. The DCFR experiment uses the requested `(1.5, 0.5, 2)`. [Brown and Sandholm, §4 and Theorem 2](https://arxiv.org/abs/1809.04040)

The neural arms fit both heads using FP64 SVD least squares on fixed shared random ReLU features and a bias, with dimensionality checked for full public-row rank. The rank's channel selects its legal action outputs. The two persistent trainable arrays contain the signed or CFR+ regret readout and the normalized realization-mass readout. Temporary decoded values are discarded after the training batch. No tabular strategic state crosses the batch boundary in this arm. The roundoff guard erases magnitudes within 2 × 10⁻¹³ of the greater of one and the decoded head's maximum size. Both arms use the same canonicalization convention. Projection residuals are computed before that guard. This tests interpolating neural memory at full row rank. Generalization and compression remain separate questions.

At deployment, a single observation is transformed and its legal private channel is read directly from the selected head. The scalar roundoff cutoff is derived from the frozen head at export. Inference requires no traversal, search or repair. The current and realization-average readouts stay separate. Full-depth exact evaluation belongs to training and measurement.

## Structural gate and convergence protocol

The tests compare recursive values against literal matrix multiplication, the archived Kuhn tree, and the independent Leduc conditional critic with counterfactual mass restored. Matrix best responses and all 64 pure Kuhn policies per seat are enumerated directly. Leduc best responses are checked against the sequence-form evaluator. Random, pure and near-zero policies exercise zero-action reach. Separate checks cover signed regrets, numerical zero activation, legal masks, closed-form averaging, FP64 updates and bitwise resumption. Small long-horizon differences between the two arms are possible even when the per-projection residual is tiny.

The primary sustained threshold is strictly below 1 micro-unit on **100 consecutive scheduled realization-average evaluations**. The first sub-target evaluation and the confirmation are recorded separately. The current policy has its own full trajectory. A short MP smoke and a preliminary cadence-100 run established that the matrix gates needed longer than two million updates. The primary protocol used cadence 1,000 for matrix games, 200 for Kuhn, and 100 for Leduc in both arms. Primary budgets were 12 million, one million, and 200,000 respectively with early stop on confirmation. Lifecycle checkpoints are written atomically every 100 evaluation intervals, with a final checkpoint for each run. Setup, training and exact metric wall time are separate. The first call can include Numba compilation; snapshot I/O is outside update timing.

From the repo root in the archived Python/Numba/SciPy environment:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python training/test_generic_neural_ladder.py -v
for game in pennies rps perturbed kuhn leduc; do
  python training/generic_ladder_run.py --game "$game" --output ladder
done
python training/generic_ladder_report.py --runs ladder --output ladder-report --require-pass
```

With a saved state, select one seed, optimizer and arm and pass `--resume` together with a larger `--limit`. The report command checks all 60 combinations and returns failure for any censored primary run when `--require-pass` is set. This provides a long-run gate separate from the structural tests and excludes the approximation probes.

## Primary results

All 60 runs passed. Confirmation updates are listed in seed order 0, 42, 43. The matrix and Kuhn tabular and neural arms matched the confirmation update for every seed.

| Game | CFR+ tabular: confirmations | CFR+ neural: confirmations | DCFR tabular: confirmations | DCFR neural: confirmations |
| --- | --- | --- | --- | --- |
| Matching Pennies | 3,581k / 3,593k / 3,839k | 3,581k / 3,593k / 3,839k | 1,166k / 1,154k / 1,104k | 1,166k / 1,154k / 1,104k |
| RPS | 1,922k / 3,109k / 2,983k | 1,922k / 3,109k / 2,983k | 1,086k / 1,000k / 1,386k | 1,086k / 1,000k / 1,386k |
| Perturbed RPS | 507k / 759k / 475k | 507k / 759k / 475k | 484k / 585k / 451k | 484k / 585k / 451k |
| Kuhn | 482k / 482k / 482k | 482k / 482k / 482k | 537.8k / 537.8k / 537.8k | 537.8k / 537.8k / 537.8k |
| Standard Leduc | 36,300 / 36,300 / 36,300 | 34,100 / 61,100 / 33,400 | 92,600 / 92,600 / 92,600 | 84,700 / 90,300 / 101,500 |

| Standard Leduc seed | Neural CFR+ average (µBB/hand) | Neural DCFR average (µBB/hand) |
| --- | ---: | ---: |
| 0 | 0.661515 | 0.841874 |
| 42 | 0.829726 | 0.867402 |
| 43 | 0.559164 | 0.879943 |

Neural Leduc uses 128 frozen features, with rank 96 at every seed. The largest condition number was 516.3. The largest FP64 absolute projection residual anywhere in the primary runs was 5.12 × 10⁻¹³. Small reconstruction differences still altered long Leduc trajectories. Early matched updates agreed to 10⁻¹⁰ in signed regret and realization masses. The current policies at confirmation remain more exploitable than the realization averages. The criterion requires convergence of the realization average.

![Realization-average exploitability against updates](../results/generic-neural-ladder/average-exploitability.png)

Machine-readable per-game trace archives and checkpoint ZIPs accompany the [regression table](../results/generic-neural-ladder/regression.csv) and the [current-policy plot](../results/generic-neural-ladder/current-exploitability.png). The short Matching Pennies pilot missed the CFR+ gate by two million steps at every seed in both arms. Its traces are archived separately. The test environment ran Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1 and Numba 0.68.1.

## Separate approximation probes

The following seed-42 Leduc stress tests ran for 10,000 updates with a matched exact-projection run for each optimizer. They were excluded from the primary gate. Perturbations modify the projection targets and use deterministic per-step seeds. Absolute Gaussian noise, mostly row-correlated multiplicative noise, directional perturbation with fixed row norm, one positive multiplier per row, positive zero-action bias, noise restricted to negative regrets, and noise on realization-average targets were tested independently.

| Perturbation | Size | CFR+ average (µBB/hand) | DCFR average (µBB/hand) |
| --- | ---: | ---: | ---: |
| Exact projection | — | 2.720 | 12.874 |
| Independent absolute regret error | 10⁻⁶ | 12.728 | 12.961 |
| Correlated relative regret error | 10⁻³ | 13.205 | 35.859 |
| Norm-preserving regret-direction error | 10⁻³ | 576.928 | 1,162.322 |
| Row regret-magnitude error | 10⁻³ | 3.722 | 15.961 |
| Positive bias on zero regrets | 10⁻⁶ | 20.349 | 14.942 |
| Negative-regret error | 10⁻³ | 2.720 | 57.261 |
| Realization-average projection error | 10⁻⁷ | 27.658 | 32.174 |

At these amplitudes, DCFR was less sensitive to absolute noise and zero-action bias relative to each optimizer's own clean baseline. The comparison changes regret discount and averaging together, so it does not isolate a signed-margin effect. Directional noise caused the largest deterioration in both arms. Average-only perturbation left each current-policy trajectory unchanged. The negative-only probe is a null control for CFR+, which stores no negative regrets. These single-seed comparisons establish sensitivity patterns at the tested doses. They do not establish that one optimizer is generally more robust.

Reproduce with `python training/generic_ladder_robustness.py --output ladder-robustness`. Two independent seed-0 neural Leduc reruns reproduced final weights and confirmation updates bitwise for both optimizers. The disk-resume test also reproduced the heads bitwise after an off-cadence interruption.

All 30 final neural checkpoints were also evaluated through the single-observation deployment function for both heads. The largest difference from the batch metric was 3.86 × 10⁻⁸ micro-units.

## Relationship to the handoff and parallel pilot

This experimental PR is stacked on the written handoff in PR #27. PR #28 contains a parallel implementation and pilot protocol. It discounts the old signed regret before adding the current regret, while this implementation discounts the post-add accumulator for the current index. The primary confirmation steps here are tied to the latter convention and to the documented initial masses and cadences. They should be kept with those choices when selecting the canonical gate.

ReBeL also uses separate sign discounts on the post-add accumulator. Its positive smoothing, explicit initial uniform strategy and strategy-buffer indexing differ from this regression. [Pinned ReBeL reference implementation](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/csrc/liars_dice/subgame_solving.cc#L564-L665)
