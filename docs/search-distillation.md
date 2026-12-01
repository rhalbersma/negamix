# Search-distillation self-play

## Result

Search distillation bootstraps from random initialization on all six ladder games. On Leduc a warm-started teacher with K strategic updates per call improves the unsearched W64 network well beyond what that teacher reaches alone from scratch. Leduc settles reproducibly at **1.4–1.6 mBB/hand** across K = 16–256, two seeds and 512–1,024 rounds, so the 1 mBB/hand gate is **not** met.

The limiting mechanism is identified and reproduced in the exact tabular control. The warm start multiplies the student's imitation error by the warm-start weight W, which must grow with training. Injecting a mixing error of 10⁻⁴ into the exact student reproduces a floor of about 0.8 mBB/hand, and an error of 10⁻³ gives about 3.5 mBB/hand. The W64 student tracks its target to an average TV of 4 × 10⁻⁵ and a worst-row TV of about 8 × 10⁻⁴. More Adam steps do not move it: 20,000 extra steps on the final target change nothing. Capping W costs more than it saves.

Leduc results are in BB/hand. MP, RPS, RPS*, KP-3 and KP-13 use native units.

## Paradigm

The loop follows the policy-network pipeline of ReBeL, read from the paper text (Brown et al. 2020, Sec. 5.3, App. E, J). Search is warm-started from the network's policy. An exact best response gives instantaneous regrets, "scaled up by a factor of 15 to imitate 15 CFR iterations"; "the average policy effectively assumes that the warm start policy was played for the first 15 iterations". The policy network is trained on the search's average policy with MSE over probabilities, using Adam at 3 × 10⁻⁴ with step halving. Student of Games uses the same target (GT-CFR output policies, KL loss), a sliding-window buffer and Adam at 10⁻⁴ for poker. DeepNash's R-NaD iterates a regularized fixed point and does not map onto CFR, so it was not adopted.

Each round of `training/distill.py`:

1. **Student.** Read the unsearched policy σ of the W64 NNUE. It uses Codex's Gaussian initialization and is evaluated at the zero range context, so it is a range-independent global blueprint.
2. **Teacher.** Run temporary exact predictive DCFR+ on the whole game. It is warm-started as in ReBeL App. J: regrets W·(q_BR − v_σ)⁺, with the clock starting at W. Then run K strategic updates. Realization averaging happens inside the solver.
3. **Targets.** The teacher's average policy and its values. The regrets, predictions and accumulators are then dropped (`test_teacher_memory_is_temporary`).
4. **Training.** Weighted examples train the network with Adam.

There are no Nash labels and no learned beliefs, since the teacher uses exact belief propagation. Range-conditioned local search is a separate, later step.

Two design results are general:

- **W must equal the elapsed strategic updates.** In the tabular control on Leduc at 512 rounds:

  | W | K = 16 | K = 64 |
  | --- | --- | --- |
  | ReBeL's fixed 15 | 8.3e-2 | 3.0e-2 |
  | elapsed updates × 0.03 | 8.6e-3 | 2.7e-3 |
  | elapsed updates × 0.1 | 3.5e-3 | 1.1e-3 |
  | elapsed updates × 0.3 | 1.6e-3 | 4.4e-4 |
  | **elapsed updates × 1** | **8.0e-4** | **2.2e-4** |
  | elapsed updates × 3 | 3.4e-2 | 8.2e-3 |
  | elapsed updates × 10 | 1.9e-1 | 5.7e-2 |

  A fixed W carries too little history forward. For a global blueprint, the warm start that continues the solver's clock is the one that bootstraps. ReBeL itself bootstraps through its value network and depth-limited subgames instead.
- **Averaging in the buffer, not in the student.** In "solver" mode the teacher's average is seeded with W copies of σ, so the student's own error returns as its next target. In "buffer" mode the teacher averages only its K new iterates, and the replay buffer combines rounds by their realization masses with uniform round weights, as in Deep CFR and ReBeL. Algorithmically the two modes are equivalent in the tabular control: Leduc K = 16 gives 1.0e-3 against 8.0e-4, and K = 64 gives 2.9e-4 against 2.2e-4. Buffer mode is more robust for the network: Leduc K = 64 gives 1.5e-3 against 2.9e-3. In this fully enumerated game the buffer is a complete record of past targets; in large games it would be a sample.

## Ladder (`curves-tabular.png`, `curves-neural.png`)

Final exploitability after 512 rounds:

| Game | K | Cold teacher (search only) | Fixed W = 15 | Tabular, cumulative W | Neural, seeds 0 / 42 |
| --- | --- | --- | --- | --- | --- |
| MP | 4 / 16 / 64 | — | 4.6e-2 / 1.0e-2 / 3.0e-5 | 3.0e-4 / 1.2e-4 / 3.1e-5 | 3.0e-4 / 3.0e-4, 1.2e-4 / 1.5e-4, 3.0e-5 / 3.4e-5 |
| RPS | 4 / 16 / 64 | — | 3.5e-2 / 6.0e-3 / 3.9e-5 | 5.2e-4 / 6.5e-5 / 1.7e-5 | 2.0e-4 / 2.1e-4, 7.4e-5 / 6.9e-5, 1.6e-5 / 1.5e-5 |
| RPS* | 4 / 16 / 64 | 4.7e-2 / 4.3e-3 / 7.3e-7 | 2.0e-2 / 4.6e-3 / 2.5e-5 | 1.7e-4 / 4.7e-5 / 1.2e-5 | 1.9e-4 / 1.9e-4, 4.4e-5 / 4.5e-5, 1.2e-5 / 1.2e-5 |
| KP-3 | 4 / 16 / 64 | 1.1e-1 / 4.8e-3 / 1.6e-6 | 2.2e-2 / 4.8e-3 / 3.3e-5 | 1.4e-3 / 1.6e-4 / 2.6e-5 | 1.0e-3 / 1.1e-3, 2.7e-4 / 2.9e-4, 1.2e-4 / 1.0e-4 |
| KP-13 | 4 / 16 / 64 | 5.8e-2 / 3.8e-3 / 9.3e-7 | 2.0e-2 / 7.0e-3 / 4.7e-5 | 1.5e-3 / 3.2e-4 / 8.1e-5 | 1.4e-3 / 1.8e-3, 3.6e-4 / 8.5e-4, 3.6e-4 / 7.5e-4 |
| Leduc | 4 / 16 / 64 | 9.1e-1 / 1.0e-1 / 1.5e-2 | 7.9e-2 / 8.3e-2 / 3.0e-2 | 5.1e-3 / 8.0e-4 / 2.2e-4 | 5.5e-3 / 7.4e-3, 3.9e-3 / 4.4e-3, 2.9e-3 / 3.1e-3 |

The neural rows use solver mode, learning rate 3 × 10⁻⁴ halved every 128 rounds, and 64 Adam steps per round. Matrix games start from a seeded random policy in the tabular control and from the network's random head bias in the neural runs. A cold teacher on MP and RPS starts at their uniform equilibrium, so it is not informative there.

- **Neural tracks tabular.** In MP, RPS and RPS* the network matches its tabular control to within seed noise at every K.
- **Bootstrapping, not a solved teacher.** In small games a 64-update cold teacher already nearly solves the game (KP-3: 1.6e-6). That regime is the "distilled from a solved game" diagnostic. The evidence for bootstrapping is the rows where the cold teacher is far worse than the distilled student: K ≤ 16 everywhere, and every K on Leduc.
- **Convergence rate.** Distillation converges at roughly 1/(strategic updates), about like fictitious play. Uninterrupted tabular PDCFR+, the grey curves, is orders of magnitude faster, because the warm start transfers a policy, not the optimizer's regrets.

## Leduc: schedule, averaging and teacher effort (`curves-schedule.png`, `curves-liftoff.png`, `curves-effort.png`)

| Configuration (K, rounds, Adam schedule) | Seed 0 | Seed 42 | Strategic updates | Adam steps | Wall clock |
| --- | --- | --- | --- | --- | --- |
| Solver mode, 64, 512, lr 3e-4 constant, 64 steps | 6.6e-3 | — | 32,768 | 32,768 | 142 s |
| Solver mode, 64, 512, lr 3e-4 halved / 128 rounds, 256 steps | 2.3e-3 | — | 32,768 | 131,072 | 547 s |
| Solver mode, 64, 512, lr 1e-3 halved / 64 rounds, 256 steps | 1.7e-3 | — | 32,768 | 131,072 | 614 s |
| Solver mode, same schedule with 64 steps (late collapse) | 3.7e-2 | — | 32,768 | 32,768 | 143 s |
| **Buffer mode, 16, 512, lr 1e-3 halved / 64 rounds, 256 steps** | 1.69e-3 | 1.79e-3 | 8,192 | 131,072 | 615 s |
| Buffer mode, 16, 1,024, lr halved / 128 rounds | 1.40e-3 | 1.46e-3 | 16,384 | 262,144 | 1,241 s |
| **Buffer mode, 64, 512** | 1.52e-3 | 1.53e-3 | 32,768 | 131,072 | 591 s |
| Buffer mode, 64, 1,024 | 1.46e-3 | 1.42e-3 | 65,536 | 262,144 | 1,226 s |
| Buffer mode, 128, 512 | 1.58e-3 | 1.57e-3 | 65,536 | 131,072 | 773 s |
| Buffer mode, 256, 512 | 1.61e-3 | 1.59e-3 | 131,072 | 131,072 | 602 s |
| Buffer mode, 64, 512, √mass / uniform row weights | 1.53e-3 / 1.48e-3 | — | 32,768 | 131,072 | 775 s |

For comparison, a cold teacher alone reaches 1.5e-2 at K = 64, 6.8e-3 at K = 128 and 2.7e-3 at K = 256. The tabular buffer controls reach 2.9e-4, 1.3e-4 and 5.8e-5 respectively. In every buffer run the student crosses 10 mBB within 3–72 rounds; `crossings.csv` gives the first crossing of each decade in rounds, strategic updates and Adam steps.

Wall clock is single-core FP64. The teacher costs about 4 tree traversals per strategic update plus 4 for the warm start. Peak RSS is 465–481 MB per process. Inference is one batched forward pass over 96 public observations.

## The limiting mechanism

1. **The student fits its target.** The run with buffer diagnostics (`raw/diagnostics/leduc-nn-buf-K64-R512-diag`) logs the exploitability of the buffer's own realization-weighted average. By round 354 the student and its target both score 2.26e-3, with TV 4.1e-5 (worst row 8.3e-4).
2. **More steps change nothing.** A 20,000-step cosine-decayed polish on the final target leaves 1.52e-3 unchanged.
3. **Row weighting changes nothing.** Mass, √mass and uniform row weights all land at 1.48–1.53e-3.
4. **The targets degrade.** The teachers are warm-started with regrets W·r(σ). Here W is about 10⁴–10⁵ and r(σ) is near the exploitability scale, so an imitation error δ in σ shifts the regrets by roughly W·δ.
5. **Reproduced exactly.** In the exact tabular control, mixing each round's student with random rows at rate ε gives, for the student and its buffer target:

   | ε | Student | Buffer target |
   | --- | --- | --- |
   | 0 | 2.9e-4 | 2.9e-4 |
   | 1e-5 | 3.1e-4 | 3.1e-4 |
   | 1e-4 | 7.7e-4 | 7.6e-4 |
   | 1e-3 | 3.5e-3 | 3.3e-3 |

   The noise corrupts the teachers' outputs, not only the deployed policy.
6. **Capping W costs more than it saves.** Clean / ε = 10⁻⁴: cap 256 gives 6.8e-3 / 6.8e-3, 1,024 gives 2.4e-3 / 2.5e-3, 4,096 gives 8.3e-4 / 9.5e-4, and 16,384 gives 3.5e-4 / 6.2e-4. Uncapped clean is 2.9e-4.

So with a range-independent global blueprint, the sub-mBB gate requires imitation error below about 10⁻⁴ on every row that matters. The W64 + Adam student reaches about 4 × 10⁻⁵ on average but not on its worst rows.

## Next steps

These are deliberately not done in this milestone.

- **Range-conditioned local search.** This is where ReBeL's real bootstrapping happens: depth-limited subgames with network values at the leaves. A deployed policy then no longer depends on the global blueprint's per-row precision. The DeepStack-style exact subgame labeller and range sampler from #37 (`training/pbs_value.py`) are ready for that step.
- **Student precision.** Width beyond 64, or a policy readout with tighter low-probability control, would attack the floor directly. These are outside this milestone's "retain W64, no architecture changes" brief.
- **Regret transfer.** Transferring more than the policy, for example the teacher's last iterate, would make the warm start less sensitive. That edges back toward optimizer memory and needs a decision.

## Reproduction

~~~sh
cd training
python -m pytest test_distill.py
python run_distill.py --stage tabular --output OUT --workers 4
python run_distill.py --stage neural --output OUT --workers 4
python run_distill.py --stage schedule --output OUT --workers 4
python run_distill.py --stage liftoff --output OUT --workers 4
python run_distill.py --stage effort --output OUT --workers 4
python run_distill.py --stage weighting --output OUT --workers 4
python report_distill.py --input OUT --output ../results/search-distillation
~~~

The diagnostics (fraction, cap, noise, polish and buffer-target runs) are single `distill.py --config` calls whose configurations are stored in each JSONL's first row. `results/search-distillation/checkpoints/` holds the four Leduc buffer-mode K = 64 runs. Each checkpoint contains weights, Adam state, configuration, round, statistics and RNG states. Runs are deterministic: a repeated configuration reproduced 2.884e-3 exactly.

Boost Software License 1.0.
