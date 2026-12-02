# NegamixNNUE: three playing heads in the exhaustive Q3 loop

This PR (stacked on rhalbersma/negamix#63) implements the intended Negamix playing network. It is one NNUE with exactly three learned playing heads:

- **belief:** factorized public ranges;
- **value:** conditional continuation values;
- **policy:** one behavioural strategy.

Exact PDCFR+ remains the external strategic optimizer, and it supplies every target. Units are BB/hand in Leduc and native payoff units in KP13.

## Status

**The joint architecture passes the representational test.** Given the teacher's exact beliefs, one network represents all three quantities. On KP13 the policy matches the policy-only control at the 1 µ level. On Leduc it comes within 1.5–1.7× of the policy-only control, while the belief and value heads stay accurate.

**Autonomous Bayesian equilibrium learning is not established.** Of the two autonomous belief contexts:

- The **learned-belief** context reaches 0.77 / 1.00 mBB (seeds 0 / 42) after 256 closed-loop fits in phase D. The exact teacher it tracks is at 0.06 mBB at the same round.
- The **own-strategy** context fails in Leduc at 2.9 / 21 mBB. The failure is concentrated in one or two off-path public states, where the teacher's reach vanishes (1e-11 to 1e-21) while the network's softmax leaks about 1e-5.
- **A controlled trembling hand removes the failure.** ε = 1e-4 is shared by the targets and deployment.
  - On the frozen teacher (phase A), own-strategy is 0.49 / 0.32 mBB and learned 0.31 / 0.32 mBB, sustained over 32 fits. About 0.16 mBB of this is the tremble's own cost.
  - In the closed loop (phase D), own-strategy is 1.05 / 1.14 mBB and learned 1.03 / 0.87 mBB, still limited by fitting lag behind the moving teacher. Neither autonomous context yet holds the sustained 1 mBB gate in the closed loop.

On KP13 all three contexts coincide in every phase.

## Milestone: phase A passed (representational accuracy and autonomous inference)

Phase A is archived as passed in `results/negamix-nnue/q3/A-equal` and `A-equal-t1e-4`. The milestone covers a **stationary** teacher only, and three claims are kept separate:

| Claim | Status | Evidence (Leduc mBB/hand; KP13 native units) |
| --- | --- | --- |
| **Representational accuracy** | **passed** | Given the teacher's exact beliefs, one three-headed network represents belief, value and policy. The policy reaches 0.19 / 0.19 mBB in Leduc and 9.4e-7 in KP13, against a policy-only control at 0.12 / 0.11 mBB and 9.5e-7 / 1.0e-6. Max belief TV is below 5e-4 (Leduc) and below 7e-7 (KP13); value MAE ≤ 1.5e-4; CFV MAE ≤ 6e-6. |
| **Autonomous deployment and inference** | **passed, in the ε-trembled Leduc game** | With ε = 1e-4, a frozen teacher and 512 fits, both autonomous contexts hold the 1 mBB gate over the last 32 fits: own 0.49 (0.59) / 0.32 (0.34) and learned 0.31 (0.33) / 0.32 (0.34). KP13 needs no tremble; all three contexts coincide at 9.4e-7. |
| **Autonomous learning** | **not established** | Phases D and E below. |

What phase A does **not** establish:

- Convergence of the unrestricted, untrembled Leduc game. The deployed policy carries the explicit tremble, which costs about 0.16 mBB.
- Autonomous play under the untrembled own-strategy posterior. That context fails in phase A at 14.8 / 20.2 mBB, and the result is preserved as a negative control.
- Anything about a moving teacher or the network's own learning dynamics.

## Architecture and conventions (`training/negamix_nnue.py`)

```
public sparse features -> 2 x 256 accumulators -> 512 -> CReLU -> 64 -> CReLU            latent h
belief    h -> 2T, masked softmax per player             -> range factors r0, r1
joint     B(i,j) = C(i,j) r0(i) r1(j) / sum C r0 r1        (C: chance compatibility; exact-range override)
strategic [h, r0, r1, vec B]: (64 + 2T + T^2) -> 64 -> CReLU                          latent z
value     z -> 2T     conditional continuation values u_i(k)
policy    z -> 2TA    per player and type, illegal actions masked
```

- Leduc has 39,744 dense weights.
- There are no scalar-value, action-CFV, global/local policy, regret or average heads. Strategic state stays outside the network.
- **Derived quantities.**
  - The scalar value is Σ_k marginal_i(k) u_i(k).
  - Counterfactual values are m_i⁻(k) u_i(k). The counterfactual mass m_i⁻ (chance × opponent reach) comes from the solver.
  - Conditional values (supervised) and unnormalized CFVs (derived) are reported separately.
- **Boundary conventions.**
  - Zero own reach does not imply zero value: u_i(k) is supervised whenever m_i⁻(k) > 0.
  - If m_i⁻(k) = 0, the value is undefined and masked.
  - Impossible belief states (Σ C r0 r1 = 0) return an all-zero joint plus an `impossible` flag. They are never renormalized.
  - Policy rows are supervised for every type, including types of zero own reach.
- **Losses.** Each is normalized over its valid targets:
  - belief: KL(exact joint ‖ predicted joint);
  - value: Huber on conditional values;
  - policy: KL per (state, acting player, type).
- **Recipes:** equal (1, 1, 1) is primary. The controls are policy-only (0, 0, 1) and SoG (1, 1, 0.01).

## Training loop (`training/nnue_loop.py`)

All targets of one fit come from one strategy snapshot: the exact realization average σ̄ after the 17-round batch. That snapshot supplies the belief target (exact posterior), the value target (conditional values when both players follow σ̄) and the policy target (σ̄'s rows). Targets and contexts are frozen during the fit.

Fitting uses the #63 recipe unchanged: persistent Adam, 128 sparse steps, and lr = 1e-3·(1 + rounds/16)^-½ with a cosine schedule.

| Phase | Teacher | Behaviour | Strategic layer reads |
| --- | --- | --- | --- |
| A | frozen Q1 checkpoint (Leduc 1.0 µBB, KP13 0.93 µ) | – | exact snapshot ranges |
| B | continuing exact PDCFR+, independent of every network | exact | exact snapshot ranges |
| C | exact PDCFR+ | separate policy-only proposal net (#63 scaffolding) | exact snapshot ranges |
| D | as C | as C | **learned ranges** |

The proposal network has its own parameters, so the interference measured below is among the three playing heads only.

## Three belief contexts

The single policy head is always evaluated in all three contexts:

| Context | Trace key | Ranges fed to the strategic layer | Meaning |
| --- | --- | --- | --- |
| **teacher-conditioned** | `teacher_conditioned` (= `deployed_snapshot`) | exact posterior of the teacher's snapshot σ̄ | representational quality given the teacher's beliefs; needs the exact scaffolding, so **not autonomous deployment** |
| **autonomous, own-strategy** | `autonomous_own` | exact posterior of the network's own policy, propagated level by level | consistency of the inference–strategy fixed point |
| **autonomous, learned** | `autonomous_learned` | the belief head | fully autonomous play |

- `deployed` is the context a phase trains: teacher-conditioned in A–C, learned in D.
- Belief consistency is measured against two posteriors:
  - the teacher's posterior (`belief_*_teacher`);
  - the posterior induced by the network's own policies (`belief_*_own` for the `deployed` policy, `belief_*_selfinduced_{own,learned}` for each autonomous policy).
- The acceptance rule follows the brief: autonomous Bayesian equilibrium learning counts as established only when **both autonomous contexts** reach acceptable exploitability.

## Results (equal recipe, 256 fits in B–D = 4,352 rounds; A: 512 fits on the frozen teacher)

Each cell gives seed 0 / seed 42 at the final fit. Archives: `results/negamix-nnue/q3/`; phase A contexts: `phaseA-contexts.json`.

### Leduc (mBB/hand)

| Phase | Exact teacher | Teacher-conditioned | Autonomous own | Autonomous learned |
| --- | --- | --- | --- | --- |
| A equal | 0.001 | 0.19 / 0.19 | **14.8 / 20.2** | 0.19 / 0.20 |
| A policy-only control | 0.001 | 0.13 / 0.11 | 13.4 / 50.6 | 68 / 124 (untrained belief head) |
| A SoG (1, 1, 0.01) | 0.001 | 0.40 / 0.46 | 36.9 / 23.3 | 2.0 / 0.59 |
| B equal | 0.027 / 0.020 | 0.75 / 0.59 | **1.8 / 14.8** | 0.76 / 0.73 |
| C equal | 0.065 / 0.057 | 0.61 / 0.61 | **4.3 / 22.7** | 0.63 / 0.66 |
| D equal | 0.065 / 0.057 | 0.78 / 1.02 | **2.9 / 21.4** | **0.77 / 1.00** |

The worst value over the last 32 fits is about 1.4× the final value in B–D. The networks still lag a teacher that keeps improving. Phase A on a fixed target reaches 0.19 mBB, so 256 fits is a budget limit, not a floor.

| Phase | Max belief TV vs teacher (pos-weighted) | Value MAE vs teacher | CFV MAE vs teacher | Weighted belief TV vs own deployed posterior |
| --- | --- | --- | --- | --- |
| A | 4.7e-4 / 4.4e-4 | 1.5e-4 / 9.6e-5 | 6.0e-6 / 3.6e-6 | – |
| B | 2.8e-3 (1.9e-5) / 2.3e-3 (2.5e-5) | 3.6e-4 / 4.1e-4 | 1.1e-5 / 1.4e-5 | 1.8e-4 / 1.5e-4 |
| C | 1.1e-3 (3.5e-5) / 1.3e-3 | 4.2e-4 / 4.6e-4 | 1.3e-5 / 1.6e-5 | 2.0e-4 |
| D | 1.2e-3 (2.6e-5) / 3.3e-3 (4.3e-5) | 5.6e-3 / 5.5e-3 ¹ | 7.6e-5 / 8.0e-5 | 2.0e-4 / 2.2e-4 |

¹ In phase D the value head is trained on learned contexts. The "vs teacher" column feeds it the teacher's exact ranges, which is off its training distribution.

The maximum belief TV against the posterior of the own deployed policy is 0.96–1.0 in every Leduc phase. It is reached only at the vanishing-reach states described next. Weighted by the posterior, the same TV is 2e-4.

### KP13

All three contexts coincide to every printed digit in every phase:

| Phase | Exact teacher | All contexts (final; worst of last 32) | Belief TV | Value MAE | CFV MAE |
| --- | --- | --- | --- | --- | --- |
| A equal | 9.3e-7 | 9.4e-7 / 9.4e-7 | 3.6e-7 / 6.1e-7 | 1.1e-6 / 3.4e-7 | 6e-8 / 2e-8 |
| A policy-only | 9.3e-7 | 9.5e-7 / 1.0e-6 (learned: 4e-3 / 9e-3) | – | – | – |
| A SoG | 9.3e-7 | 1.7e-6 / 1.7e-6 | 8.6e-7 / 3.0e-7 | 3.8e-6 / 3.1e-7 | 2e-7 / 2e-8 |
| B equal | 6e-16 | 2.0e-6 (4.6e-6) / 2.4e-6 (5.6e-6) | 8.8e-6 / 1.1e-5 | 1.3e-6 / 1.5e-6 | 8e-8 |
| C equal | 6e-10 / 8e-10 | 1.9e-6 (4.3e-6) / 2.4e-6 (5.5e-6) | 2.5e-5 / 1.0e-5 | 1.6e-5 / 1.6e-6 | 9e-7 / 1e-7 |
| D equal | 6e-10 / 8e-10 | 1.7e-6 (5.2e-6) / 2.5e-6 (5.7e-6) | 1.0e-5 / 1.1e-5 | 1.9e-6 / 1.8e-6 | 1e-7 |

The 1 µ sustained gate is not yet met in B–D at 256 fits. The behaviour resembles the policy-only Kuhn fitting excursions recorded in #63: the networks lag a target that is already at 1e-9 to 1e-15.

### Interference among the playing heads

Per-head gradient norms on the shared trunk are of similar size: 2–10e-5 in Leduc. The table gives the median cosine over the second half of training:

| Pair | Leduc A–D | KP13 A–D |
| --- | --- | --- |
| trunk belief·policy | −0.47 … −0.76 | −0.28 … −1.00 |
| trunk belief·value | −0.09 … −0.34 | −0.60 … +0.86 |
| trunk policy·value | −0.44 … −0.73 | −0.15 … −0.89 (one +0.60) |
| strategic policy·value | −0.58 … −0.73 | +0.02 … −0.29 |

Near a joint optimum the three head gradients approximately cancel, so negative pairwise cosines are expected there. They mark a compromise point rather than an instability.

The measured cost of sharing is the gap between the teacher-conditioned results of the equal recipe and the policy-only control: 0.19 vs 0.12 mBB in Leduc, and none in KP13. The SoG weighting does not help the policy: 0.40–0.46 mBB.

## Off-path finding: vanishing-reach states (`results/negamix-nnue/offpath/`)

`training/nnue_offpath.py` takes a checkpoint and does the following for each public state:

1. Start from an autonomous policy.
2. Replace the rows at that one state with the teacher-conditioned rows.
3. Recompute exact exploitability.

The drop is the state's contribution. For the states with the largest contributions it records:

- absolute own reach of both players' types, under the teacher and under the network's own policy;
- counterfactual masses;
- normalized ranges in each context;
- the policy rows of the teacher, of the teacher-conditioned policy and of the autonomous policy, with per-row TV;
- exact and predicted conditional values, in both contexts and under the network's own strategy.

**The own-strategy failure is almost entirely one or two seat-1 decision states (Leduc obs 50 and 53, sometimes 87, 43 or 62).** At these states seat 0 has made a move the teacher essentially never makes. Representative rows:

| Checkpoint | State | Contribution (mBB) of own-context exploitability | Teacher's seat-0 reach (J, Q, K) | Network's seat-0 reach | Teacher range | Own range | Max row TV | Seat-1 value K (exact / own ctx / exact under own) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A seed 42 | obs 53 | 17.7 of 20.2 | 1e-19, 2e-13, 7e-16 | 1.2e-6, 4.0e-6, 1.5e-5 | 0, 0.995, 0.005 | 0.06, 0.20, 0.74 | 0.38 | 0.692 / 0.845 / 0.626 |
| A seed 0 | obs 87 | 8.3 of 14.8 | 5e-21, 9e-13, 1e-12 | 3.5e-6, 3.7e-6, 5.5e-6 | 0, 0.42, 0.58 | 0.28, 0.29, 0.43 | 0.12 | −0.562 / −0.679 / −0.374 |
| B seed 42 | obs 53 | 14.1 of 14.8 | 3e-18, 5e-11, 1e-14 | 5.6e-6, 1.6e-5, 2.7e-5 | 0, 1.000, 0 | 0.11, 0.33, 0.56 | 0.36 | 0.692 / 0.888 / 0.639 |
| D seed 42 | obs 50 | 17.3 of 21.4 | 7e-14, 4e-12, 2e-12 | 1.2e-6, 1.1e-5, 5.0e-5 | 0.01, 0.65, 0.34 | 0.02, 0.17, 0.81 | 0.23 | −0.415 / −0.225 / −0.186 |

**The teacher's off-path reach is vanishing, not exactly zero.** PDCFR+ drives the realization weight of a dominated action down geometrically. The teacher's normalized off-path range is therefore a ratio of numbers between 1e-11 and 1e-21: concentrated, and not determined in any robust way.

The network's softmax leaks about 1e-6 to 1e-5 reach into the same states. Its own exact posterior is therefore a different, much flatter range that never appears in training. Seat 1's policy and values in that context are extrapolations. Seat 0 can exploit them by deviating into the state with any hand.

The learned-belief context does not suffer from this, because the belief head outputs a smooth range at these states. In phase D its largest single-state contribution is 4e-6 BB, so its 0.8–1.0 mBB is diffuse fitting lag. The effect grows over training: as the teacher's off-path reach vanishes further, the gap to the network's leakage widens. B and C show the own-context exploitability rising in seed 42 while the other contexts improve.

This is a conditioning defect of the inference–strategy loop, not a representational one. Teacher-conditioned play at the same states matches the teacher to 1e-3 TV.

## Controlled trembling hand

The remedy under test (`--tremble ε`) makes off-path reach explicit and identical in training and deployment, instead of leaving it to vanishing realization weights on one side and softmax leakage on the other:

- The belief targets, value targets and conditioning contexts are the exact posterior and continuation values of the trembled snapshot (1 − ε)σ̄ + ε·uniform(legal).
- The policy targets stay σ̄'s untrembled rows.
- Every deployment applies the same tremble explicitly. The untrembled exploitabilities are also logged (`*_untrembled`).

On the frozen Leduc teacher, a uniform tremble costs about 1.6·ε BB/hand: 0.16 mBB at ε = 1e-4. ε = 1e-4 is the smallest tremble that dominates the observed leakage.

One small run set, deliberately not a sweep: ε = 1e-4, Leduc seeds 0 and 42, phase A (512 fits) and phase D (256 fits).

**Phase D, ε = 1e-4** (`results/negamix-nnue/q3/D-equal-t1e-4`; mBB/hand, final, worst of the last 32 fits in brackets):

| Seed | Run | Exact teacher | Teacher-conditioned | Autonomous own | Autonomous learned | Max belief TV vs own posterior (weighted) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | D, no tremble | 0.065 | 0.78 (1.21) | 2.89 (3.65) | 0.77 (1.21) | 0.96 (2.0e-4) |
| 0 | D, ε = 1e-4 | 0.166 trembled | 1.03 (1.47) | **1.05 (1.49)** | 1.03 (1.47) | 0.29 (1.5e-4) |
| 42 | D, no tremble | 0.057 | 1.02 (1.41) | 21.4 (21.4) | 1.00 (1.36) | 0.98 (2.2e-4) |
| 42 | D, ε = 1e-4 | 0.164 trembled | 0.88 (1.20) | **1.14 (1.41)** | 0.87 (1.20) | 0.38 (1.2e-4) |

- **The vanishing-reach failure disappears.** Under the tremble, the own-strategy context lies within 0.02 / 0.27 mBB of the other two. Without it the gap was 2.1 / 20.4 mBB. Max policy-row TV of the own-context policy against the teacher falls from 0.16 / 0.25 to 0.095 / 0.048.
- **What remains of the own-context gap is one state.** In seed 42 it is obs 87, worth 0.27 mBB. There the teacher's trembled reach (2e-6 to 4e-5, a two-level tremble) is still of the same order as the network's leakage (about 1e-5). In seed 0 no state contributes more than 0.03 mBB.
- **The learned context is unchanged:** 1.03 / 0.87 mBB versus 0.77 / 1.00 untrembled. Its largest single-state contribution stays at 3e-6 BB.
- **Removing the tremble from the played actions** (contexts unchanged) gives 0.91 / 0.75 mBB teacher-conditioned, 0.93 / 1.03 own and 0.91 / 0.75 learned. This is not an untrembled autonomous deployment, because the own-context ranges are still propagated with the tremble.
- **Both autonomous contexts are now about 1 mBB,** with the worst of the last 32 fits at 1.2–1.5 mBB. The networks still lag a teacher at 0.06 mBB (untrembled), so the 1 mBB sustained gate is not yet met. The remaining gap is the fitting lag already seen in phases B–D.

**Phase A, ε = 1e-4** (frozen teacher, 512 fits; `results/negamix-nnue/q3/A-equal-t1e-4`):

| Seed | Run | Teacher | Teacher-conditioned | Autonomous own | Autonomous learned |
| --- | --- | --- | --- | --- | --- |
| 0 | A, no tremble | 0.001 | 0.19 | 14.8 | 0.19 |
| 0 | A, ε = 1e-4 | 0.162 trembled | 0.31 (0.33) | **0.49 (0.59)** | 0.31 (0.33) |
| 42 | A, no tremble | 0.001 | 0.19 | 20.2 | 0.20 |
| 42 | A, ε = 1e-4 | 0.162 trembled | 0.32 (0.34) | **0.32 (0.34)** | 0.32 (0.34) |

- **On a stationary teacher, both autonomous contexts hold the 1 mBB Leduc gate over the last 32 fits.**
- About 0.16 mBB of each number is the cost of the tremble itself. With the tremble removed from the played actions (contexts unchanged), the results are 0.17 / 0.18 teacher-conditioned, 0.35 / 0.19 own and 0.17 / 0.18 learned.
- The belief and value heads keep their accuracy: max belief TV vs teacher 5e-4 / 1.2e-3, value MAE 1.0e-4 / 1.4e-4, CFV MAE 3e-6 / 4e-6.
- The residual own-context gap in seed 0 (0.18 mBB) is again obs 53, worth 0.16 mBB. There the teacher's trembled reach (1e-6 to 8e-6) and the network's leakage (3e-6 to 2e-5) are still of the same order.

**Interpretation.** Making off-path reach explicit, and identical in targets and deployment, removes the inference–strategy discontinuity. With the tremble, all three contexts agree to within the remaining leakage effect.

- **Stationary teacher (A):** both autonomous contexts pass.
- **Closed loop (D):** both autonomous contexts reach about 1 mBB, and the limit there is fitting lag behind a moving teacher, not the feedback loop.

The tremble trades the vanishing-reach ill-conditioning for a fixed exploitability cost of about 1.6·ε. Two further steps remain, both small and not yet run:

- check whether the residual leakage effect at ε = 1e-4 calls for a slightly larger ε or a leakage-aware tremble;
- run the closed loop for longer to see the lag shrink.

## Fitting-lag isolation (D1–D3, ε = 1e-4, Leduc): **milestone passed**

The forks start from the trembled phase D checkpoints at fit 256. They carry over the strategic arrays, both networks and all persistent Adam moments (`--fork`; bitwise-tested). The three variants:

- **D1** continues the recipe.
- **D2** freezes the teacher snapshot and keeps fitting, with the same learning-rate schedule.
- **D3** uses 256 instead of 128 playing-network Adam steps per fit. The proposal network is unchanged, so D1 and D3 see the bitwise-identical teacher.

Results are in `results/negamix-nnue/lag-isolation.json` and `q3/D{1,2,3}-t1e-4`, with off-path diagnostics in `offpath/lag-D*.json`. Each cell gives mBB/hand for teacher-conditioned / own / learned, with the worst of the last 32 fits in brackets.

| Seed | Comparison | D1 continue | D2 frozen teacher | D3 256 steps |
| --- | --- | --- | --- | --- |
| 0 | matched work, 49,152 steps | 0.53 / 0.52 / 0.53 (0.60) | 0.51 / 0.49 / 0.51 (0.57) | 0.53 / 0.52 / 0.52 (0.69) |
| 0 | matched work, 65,536 steps | 0.39 / 0.39 / 0.39 (0.43) | 0.37 / 0.36 / 0.36 (0.39) | 0.39 / 0.38 / 0.39 (0.44) |
| 0 | matched rounds, 8,704 | 0.39 / 0.39 / 0.39 (0.43) | – | 0.29 / 0.29 / 0.29 (0.31) |
| 42 | matched work, 49,152 steps | 0.47 / 0.51 / 0.47 (0.57) | 0.45 / 0.54 / 0.45 (0.61) | 0.46 / 0.52 / 0.46 (0.66) |
| 42 | matched work, 65,536 steps | 0.35 / 0.35 / 0.35 (0.37) | 0.34 / 0.33 / 0.34 (0.36) | 0.35 / 0.33 / 0.34 (0.43) |
| 42 | matched rounds, 8,704 | 0.35 / 0.35 / 0.35 (0.37) | – | 0.27 / 0.27 / 0.27 (0.28) |

- **The phase D lag is neural fitting work, not the moving teacher.** At matched Adam steps the three variants agree within about 10%. Freezing the target gains at most 0.03 mBB.
- **At matched strategic rounds, doubling the fitting work** lowers exploitability from 0.39 / 0.35 to 0.29 / 0.27 mBB.
- **All three variants hold the 1 mBB Leduc gate in all three belief contexts** from about fit 384, on both seeds. The trembled-teacher floor is about 0.16 mBB.
- **Scope.** This is autonomous deployment with a separate policy-only proposal network and a tremble. It is not yet autonomous learning (phase E) and not convergence of the untrembled game.

## Phase E: why the policy target changes, and the factorial controls

**PDCFR+ state.** The external optimizer keeps four arrays (`cfr_optimizer.apply_seat`): the behaviour p, the regrets r, the realization-average numerator, and the last instantaneous gain (innovation). In every round and for each seat in turn it:

1. evaluates counterfactual action values q under p;
2. adds p's realization weights to the average;
3. updates r with the gain q − ⟨p, q⟩;
4. **recomputes p = normalize(max(0, fade·r + gain))**.

The behaviour is therefore not independent memory. It is a deterministic function of the persistent regret and innovation state. A proposal replaces p only for the first round of each 17-round batch; the other 16 rounds use the optimizer's own p.

**Why the target must be the current iterate when the playing network is the proposal.** Regret matching keeps the Blackwell condition ⟨[R]₊, q − ⟨p,q⟩1⟩ = 0 only when the played p is the regret-matching response to R. If another strategy p̃ is played, the accounting acquires an extra term [R]₊·(⟨p,q⟩ − ⟨p̃,q⟩). That term is of order TV(p, p̃)·|R₊|·|q|.

The separate proposal network in C/D is fitted to p, so p̃ − p is fitting error. At the converged D1 checkpoints (`e-average-mismatch.json`):

| Seed | Proposal net vs p: mean / max TV | Proposal net residual | σ̄ vs p: mean / max TV | σ̄ residual |
| --- | --- | --- | --- | --- |
| 0 | 2.4e-5 / 1.4e-3 | 1.5e-7 | 1.7e-2 / 0.72 | 1.5e-2 |
| 42 | 3.7e-8 / 7.6e-7 | 5e-13 | 7.7e-3 / 0.50 | 4.2e-3 |

The residual is the first-round regret-accounting term, summed over both seats.

So when the single policy head becomes the proposal, its target must be the optimizer's current iterate p for the PDCFR+ update to keep its semantics. This is **required by the update semantics, given the architectural decision** of one policy head that both proposes and deploys. With two policy heads, the average could stay the deployment target; the specification forbids a second head. Deploying the policy head therefore means last-iterate deployment.

**E-average is not a clean control, so it is not run.** Training the proposing policy head on σ̄ would feed PDCFR+ an approximation of its own average. That breaks the regret accounting by a term that does not shrink as fitting improves: TV 0.5–0.7, residuals 5 to 10 orders of magnitude above the proposal network's.

E-average would also add σ̄ back into the realization average. It is a different dynamical system (average-feedback), not PDCFR+ with neural proposals. Its four states would be:

- **current behaviour:** the network's approximation of σ̄, used in round 1 only;
- **persistent regrets and innovation:** unchanged and never reset;
- **realization average:** keeps accumulating, now including the injected σ̄ round;
- **deployment:** the policy head.

Its result could not separate last-iterate supervision from neural feedback, because the feedback would itself be algorithmically wrong.

**Clean replacement: exact proposals (no neural feedback).** The optimizer keeps its own p (`--proposal exact`). The playing network trains on learned beliefs as in D and deploys, but never feeds back. Together with the two existing proposal sources, this gives a 3 × 2 design without the inappropriate cell:

| Proposal (feedback into PDCFR+) | Target: realization average | Target: current iterate |
| --- | --- | --- |
| exact, no neural feedback | X-average | X-current |
| separate policy-only proposal net | D-average (= D1 continued) | D-current |
| three-headed policy head | — (E-average, not PDCFR+; see above) | E-current |

The contrasts:

- **Last-iterate supervision:** current vs average at fixed feedback (X, D). The D pair shares a bitwise-identical teacher, because the proposal net does not depend on the playing network.
- **Neural feedback:** X-current vs D-current vs E-current at a fixed target.
- **Interaction:** the difference-in-differences between X and D across targets.

All cells fork from the converged D1 checkpoints at fit 512 (8,704 rounds). Tremble, learning-rate schedule and the 128-step budget are unchanged, and each cell runs 256 further fits. Logged per fit:

- current-iterate and average exploitability, separately;
- proposal error against the optimizer's own p;
- inter-fit target drift;
- deployed-policy drift and tracking error;
- all three belief contexts with their worst over the last 32 fits.

### Factorial results (`phaseE-factorial.json`, `phaseE-factorial-transient.json`, `q3/F-*`)

Every cell forks from the converged D1 checkpoint at fit 512 (8,704 rounds) and runs 256 further fits with identical tremble, learning-rate schedule and budget. Values are mBB/hand; "worst32" is the worst over the last 32 fits.

| Cell | Seed | Own, final (worst32) | Learned, final (worst32) | Exact current, max32 | Exact average, max32 | Tracking TV, max | Target drift, max | Proposal error, max TV | First fit after switch: learned / own | Peak after fork: learned / own | Under 1 mBB from fit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| X-average | 0 | 0.30 (0.30) | 0.30 (0.30) | 0.004 | 0.003 | 1.8e-4 | 2.7e-5 | 0 | 0.39 / 0.38 | 0.39 / 0.39 | 513 |
| X-current | 0 | 0.37 (0.39) | 0.35 (0.38) | 0.004 | 0.003 | 3.6e-4 | 4.8e-5 | 0 | 9.0 / 11.7 | 9.0 / 11.7 | 600 |
| D-average | 0 | 0.29 (0.30) | 0.29 (0.30) | 0.004 | 0.003 | 1.8e-4 | 2.7e-5 | 3.0e-6 | 0.39 / 0.38 | 0.39 / 0.39 | 513 |
| D-current | 0 | 0.37 (0.40) | 0.35 (0.38) | 0.004 | 0.003 | 3.6e-4 | 4.8e-5 | 3.0e-6 | 9.0 / 11.7 | 9.0 / 11.7 | 600 |
| E-current | 0 | 0.49 (0.58) | 0.46 (0.52) | 0.018 | 0.018 | 8.8e-4 | 1.1e-4 | 8.9e-4 | 10.6 / 11.5 | **17.4 / 21.0 (fit 545)** | 702 |
| X-average | 42 | 0.27 (0.28) | 0.27 (0.28) | 0.002 | 0.001 | 1.9e-4 | 7.9e-7 | 0 | 0.35 / 0.34 | 0.35 / 0.34 | 513 |
| X-current | 42 | 0.30 (0.31) | 0.30 (0.31) | 0.002 (2.3 transient) | 0.001 | 3.2e-4 | 2.5e-5 | 0 | 3.1 / 4.0 | 3.1 / 4.0 | 657 |
| D-average | 42 | 0.27 (0.28) | 0.27 (0.28) | 0.002 | 0.001 | 1.9e-4 | 3.3e-7 | 8.4e-7 | 0.35 / 0.34 | 0.35 / 0.35 | 513 |
| D-current | 42 | 0.29 (0.30) | 0.29 (0.31) | 0.002 | 0.001 | 2.8e-4 | 1.1e-5 | 8.4e-7 | 3.1 / 4.0 | 3.1 / 4.0 | 579 |
| E-current | 42 | 0.30 (0.32) | 0.30 (0.31) | 0.046 | 0.006 | 3.2e-4 | 2.4e-4 | 3.3e-4 | 3.2 / 4.2 | 3.2 / 4.2 | 553 |

**Where Leduc's oscillations come from.**

1. **Last-iterate supervision is the primary source.** Switching the target from σ̄ to the current iterate p is a jump of up to 0.5–0.7 TV at off-path rows. It produces an immediate transient of 3–12 mBB in X-current, with exact proposals and no neural feedback at all, and identically in D-current. Recovery takes 70–145 fits. In steady state, current-iterate targets carry about 2× the tracking error and target drift of average targets, and cost about 0.02–0.08 mBB. The exact optimizer's own current iterate also has an excursion (X-current seed 42: 2.3 mBB) without any network involved.
2. **Neural feedback through the separate proposal network is negligible.** It stays within 1e-6 to 3e-6 TV of the optimizer's own iterate, and D equals X to the printed digits.
3. **Feedback through the playing network (E) is an amplifying interaction.** Its proposals are off by 3–9e-4 TV. That raises the exact current iterate's exploitability 4–40× and the target drift 2–20×. On seed 0 the switch transient **grows** after the switch: learned 10.6 → 17.4 mBB at fit 545, while the optimizer's current iterate rises to 4.8 mBB. The network's off-target proposals perturb p, and p is its own target. Recovery takes 190 fits. Seed 42 shows no amplification.
4. **At a converged steady state all five cells hold the 1 mBB Leduc gate in all three contexts on both seeds.** E-current is worst, at 0.58 / 0.32 mBB worst32.
5. **The earlier phase E continuation from fit 256** was the same transient started from a much worse current iterate (6.7 mBB under the D proposal dynamics at fit 256). It had not recovered within 256 fits.

**Implication.** The steady state is stable. The risk lies in non-stationary phases: a target switch, an unconverged current iterate, and a playing network that is temporarily off target while it also proposes. This is what the deployment/proposal distinction below refers to. No optimizer change was made.

## Phase E random start: the Leduc seed-0 own-strategy failure

**Results** (`q3/E-t1e-4`, `q3/E`; 512 fits from random initialization; worst of the last 32 fits in brackets):

| Run | Teacher-conditioned | Autonomous own-strategy | Autonomous learned | Exact current iterate | Exact average |
| --- | --- | --- | --- | --- | --- |
| Leduc 0 (mBB) | 0.57 (0.74) | **11.1 (13.9)** | 0.49 (0.63) | 0.048 | 0.018 |
| Leduc 42 (mBB) | 0.49 (0.58) | 0.53 (0.62) | 0.47 (0.56) | 0.024 | 0.018 |
| KP13 0 / 42 (µ) | 0.03 / 0.08 | same | same, worst 0.27 / 0.29 | ≈ 0 | 0.012 / 0.016 |

- **Learned-belief deployment passes the sustained gates on both Leduc seeds and both KP13 seeds**, from random initialization. The network's own policy head supplies PDCFR+'s proposals throughout.
- **This is not a general failure of autonomous learning.** Only the own-strategy posterior context fails, and only on Leduc seed 0. Phase E is not yet passed, because the acceptance rule requires both autonomous contexts.

**Convention checks** (`training/nnue_e_diagnose.py`, `phaseE-diagnose.json`, both seeds, all true):

- The behaviour PDCFR+ consumes at the batch boundary is exactly the untrembled learned-belief policy head. Its smallest action probability is 1.6e-10, below the tremble floor of 3.3e-5, so it is untrembled.
- Every deployment is exactly (1 − ε)·head + ε·uniform.
- Policy supervision uses the untrembled post-batch current iterate.
- Belief and value supervision use exactly the posterior and values of the trembled current iterate.

**Where the failure is** (`offpath/phaseE-random-leduc-t1e-4.json`). It is concentrated in the same rare public histories as the phase A/D failures:

| State | Seed 0 contribution |
| --- | --- |
| obs 50 | 9.5 mBB |
| obs 87 | 0.8 mBB |
| obs 19 | 0.1 mBB |
| everything else | < 0.02 mBB |
| **total own-strategy** | **11.1 mBB** |

In seed 42 no state contributes more than 0.015 mBB.

**Mechanisms.**

| Mechanism | Evidence | Verdict |
| --- | --- | --- |
| Strategic optimizer instability | The own-context failure persists from fit 256 to 512 (23 → 11 mBB) while the exact current iterate goes from 4.2 to 0.05 mBB. At the end the target is 0.05 mBB (0.18 trembled). | not the cause at the endpoint; the current iterate oscillates earlier but does not track the failure |
| Neural current-iterate tracking error, on-path | Teacher-conditioned 0.57 mBB; the rows at obs 50 match the target to 1e-3. | small |
| Tail tracking error (probability leakage) | Along the path into obs 50/53, the target action has probability exactly 0 (RM+ current iterate). The head leaks 2e-5 to 1.7e-4 onto it, comparable to the tremble's ε/3 = 3.3e-5. The deployed own reach is then 1–4× the target's, a 0.4–1.5 nat log-reach error per type. | present, but **equally present where play passes**: E seed 42 has 1.1–1.5 nats, D1 seed 0 has 0.8–1.0 nats on targets of 1e-14 to 1e-10 |
| Off-path Bayesian amplification | The log-reach errors become a posterior shift at obs 50 (seat 0's Q range 0.18 → 0.26). It moves seat 1's K-type response by 0.05 TV. | the transmission channel |
| Interaction with strategic sensitivity | Seat 0's deterrence margin against deviating into obs 50 (obs 46, action 1) under the trembled target is J −0.0125, Q −0.0254, K −0.0046 (pot units). Under the own deployed policy it becomes **0.0 / −0.039 / 0.0**: deviation is a best response for J and K. In E seed 42 and in D1 the margins stay negative under the same order of reach error (`phaseE-deterrence-slack.json`). | **the decisive factor** |

**Conclusion.** The seed-0 failure is an interaction, not one mechanism:

1. Neural probability leakage in the tail, of order 1e-4, which policy KL barely penalizes, gives about 1-nat log-reach errors at doubly-rare histories.
2. Bayesian conditioning turns those into an off-path posterior shift.
3. Through seat 1's response, the shift removes a thin deterrence margin of about 0.005 pot units.

Current-iterate targets with exact zeros make the leakage about 1.5–2× larger than in D, but the same mechanism exists in passing runs. Whether a given seed fails depends on the direction of the response shift against that equilibrium's margins.

The learned-belief context avoids it because the belief head predicts the trembled target's posterior directly, instead of re-deriving it from the leaked reach. The remedy candidates under test in rhalbersma/negamix#66 attack the first link: relative-logit supervision of rare actions, and quantal perturbation in log space. A configuration that fixes phase A at matched cost will be tested on this seed.

**Recorded connection: decision sensitivity and computational allocation.** Similar approximation errors produce very different exploitability depending on the local strategic margin. Log-reach errors of about 1 nat occur in passing and failing runs alike; what differs is whether seat 0's deterrence margin at the off-path state (here about 0.005 pot units) survives the induced response shift. Exploitability is therefore governed by error × decision sensitivity, not by error alone.

This points to a possible link with decision-sensitive recursive search and future allocation of computation. Accuracy (fitting work, belief precision, local re-solving) would be worth most where the margins between a deviation and its deterrent response are thin, and least where they are wide. The margin itself is computable from conditional action values. The idea is recorded here only. Balanced depth-limited recursive CFR, exact boundary semantics and iterative deepening are being investigated independently by Codex and are not duplicated in this PR.

**Recorded architectural distinction (no change made).** With one policy head, the same output serves two purposes:

- **A proposal for continuing optimization.** It must approximate the optimizer's current iterate p, so that the PDCFR+ regret accounting stays valid.
- **An equilibrium deployment policy.** Ideally this is the realization average, or a policy whose off-path behaviour is robust under its own posterior.

The current iterate is a legitimate last-iterate deployment: both seeds end at 0.02–0.05 mBB exact. But it changes faster, and it puts exact zeros where the average has vanishing mass. A second policy output (proposal versus deployment) would separate the two roles. It is not introduced: the one-head architecture is kept until a demonstrated need.

## Frozen exhaustive reference (six games)

**Frozen reference learner.**

| Component | Choice |
| --- | --- |
| Network | three-headed NegamixNNUE: belief, value, policy; equal loss weights |
| Optimizer | external predictive DCFR+, batches of 17 rounds |
| Fitting | persistent Adam, 128-step sparse fits |
| Phase | **D**: separate policy-only proposal network; the playing network consumes its learned beliefs and fits realization-average targets |
| Budget | 1,024 fits from random initialization |
| Leduc | uniform ε = 1e-4, so the Leduc result is for a perturbed game |

It passes the sustained gates on all six games and both seeds: 1 µ for the small games and KP13, 1 mBB for Leduc, worst over the last 32 fits in all three belief contexts.

| Game | Seed 0 worst32 | Seed 42 worst32 | Runs |
| --- | --- | --- | --- |
| MP | 4.4e-7 | 2.9e-7 | `q3/R-D-1024` |
| RPS | 2.3e-7 | 4.2e-7 | `q3/R-D-1024` |
| RPS* | 6.2e-7 | 2.6e-8 | `q3/R-D-1024` |
| KP3 | 7.5e-7 | 5.1e-7 | `q3/R-D-1024` |
| KP13 | 1.2e-7 | 1.3e-7 | `q3/D-equal-1024` |
| Leduc (ε = 1e-4) | 0.43 mBB | 0.37 mBB | `q3/D1-t1e-4`, fit 512 |

**Q3–Q4 topology parity is bitwise in both directions over bounded windows.** In this branch (`results/negamix-nnue/topology-parity`):
- 27 windows materialized → procedural: six games, phases D and E, from random, intermediate and converged checkpoints;
- 5 windows procedural → materialized: Leduc D and E, KP13 E.

Each window runs 16 fits and compares strategic arrays, reach masses, policy/belief/value targets, both networks, all Adam moments and the full evaluator row. The quantal reference has 8 further windows in rhalbersma/negamix#66. These are **bounded parity tests**. The procedural runs (`q4/`) are 32-fit checkpoints for the reverse direction, not convergence runs.

**Phase E (the playing network's policy head proposes; current-iterate targets) is not part of the frozen reference.** At 1,024 fits:

| Game | Result |
| --- | --- |
| MP | passes: 1.7e-7 / 4.0e-7 |
| RPS | passes: 2.7e-7 / 2.8e-7 |
| KP13 | passes: 0.27 / 0.29 µ at 512 fits |
| Leduc, quantal configuration 4 | passes: 0.25 / 0.21 mBB, perturbed game; #66 |
| RPS* | seed 0 misses at 1.07e-6 (a fitting excursion: its current iterate is 2e-13); seed 42 passes at 4.8e-7 |
| **KP3** | **fails: 1.3e-6 / 7.6e-5** |

The KP3 mechanism is neural feedback into last-iterate convergence:
- The network tracks its target to 8e-6 TV.
- Its proposals differ from the optimizer's own iterate by about 1e-5 TV.
- That keeps PDCFR+'s current iterate drifting by 4–6e-4 per fit, at about 6e-5 exploitability on seed 42.
- Under the same dynamics, the realization average converges to 7.6e-9.
- In phase D the separate proposal network is within 1e-7 to 1e-10 TV and the current iterate converges to 4e-11.

This is the strongest evidence so far for the recorded distinction between a proposal policy (which must match the current iterate) and a deployment policy (better served by the average). No architectural change is made here.

## Not yet done

- exact-posterior versus actual-deal belief supervision;
- regression games (MP, RPS, RPS*, KP3);
- the Q4 port and topology parity, which need procedural exact targets;
- endurance and perturbation recovery, deferred until both autonomous contexts converge;
- generalization to hypothetical off-policy beliefs, a later milestone.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
O=results/negamix-nnue/q3
for g in leduc kuhn13; do for s in 0 42; do
  python training/nnue_loop.py --game $g --seed $s --phase A --recipe equal --fits 512 \
    --teacher results/four-quadrant-convergence/q1/$g/first-micro.pt.gz --output $O/A-equal/$g-$s
  for p in B C D; do python training/nnue_loop.py --game $g --seed $s --phase $p --fits 256 --output $O/$p-equal/$g-$s; done
done; done
python training/nnue_offpath.py $O/D-equal/leduc-0/checkpoint.pt.gz $O/D-equal/leduc-42/checkpoint.pt.gz \
  --output results/negamix-nnue/offpath/phaseD-leduc-equal.json
python training/nnue_loop.py --game leduc --seed 0 --phase D --fits 256 --tremble 1e-4 --output $O/D-equal-t1e-4/leduc-0
python -m unittest test_negamix_nnue      # from training/
```

Phases B–D resume bitwise from their checkpoints, which include both networks' Adam moments. Every checkpoint holds the strategic arrays, the playing network, the proposal network and their optimizers.

Boost Software License 1.0.
