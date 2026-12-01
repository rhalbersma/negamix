# Balanced depth-limited recursive CFR

This reference uses alternating predictive DCFR+, depth-first procedural successors and exhaustive chance enumeration on KP3, KP13 and standard Leduc. It builds on the certified decisions and public closure in #37, the decision-first protocol and failed cheap continuation offers in #45–48, the truncated-game observations in #58, and the exhaustive parity and frozen networks in #60–63. No archived implementation, weights or research branch was changed.

## Boundary contract

At a public boundary h, each compatible hidden history carries absolute chance mass c(h), each player's own realization reach x_i(h), and each player's entry key e_i(h). The key contains the player's private observation history and preceding own sequence. A player's counterfactual mass for entry k is

```text
M_i(k) = Σ_{h : e_i(h)=k} c(h) x_{1-i}(h).
```

The optimizer keeps own reach separate. For a fixed opponent continuation, the typed counterfactual best response B_i(k) uses that mass and optimizes the player's legal continuation from entry k. The seat-i traversal uses B_i(k)/M_i(k), with the seat sign converted to player-0 payoff. Multiplying back by the opponent and chance reach in the parent pools the same mass once. Own reach may be zero with positive M_i(k). Zero M_i(k) makes the corresponding weighted contribution zero, and there is no replacement belief.

| Boundary | Target and implementation |
| --- | --- |
| Full depth | Recursively back up real terminal payoffs under the current profile. No artificial boundary. |
| Exact strategy-conditioned | Recursively evaluate a fixed blueprint suffix once per boundary history. The scalar is a conditional history payoff under both fixed continuation policies. Together with the prefix it defines a fixed finite game. |
| Exact continuation equilibrium | Assemble a sparse sequence-form saddle LP from the public forest. Terminal coefficients use absolute chance and both entry realization factors. A second seat solve and typed best-response backups independently check the saddle gap. The per-hand messages are the best responses against the selected equilibrium plans. |
| Frozen neural | Reuse PR #58's value checkpoint and code, with exact public ranges and card-removal compatibility. On an unsupported zero-mass joint input the run charges an explicit exact LP fallback. Compatibility is checked against the archived chart. A value head supplies no descendant strategy, so stitched evaluation uses the frozen blueprint suffix. |

The graph enumerates all compatible contexts, including zero own reach. The cut is constant over a public observation and retains complete information sets. First-round Leduc search stops at the first decisions after the public card, while fixed-depth cuts count strategic actions and traverse intervening chance. Full-depth parity is bitwise in policies, regrets, realization accumulators and innovations at rounds 1, 2, 17 and 64 in all three games. The fixed-profile backup also matches the uncut exact critic on the retained rows under a randomized profile. An independent whole-game LP reproduces the public-root continuation LP values.

The adapter boundary uses opaque, unique history keys and public keys, explicit own parent sequences, private entry keys, and reversible or copyable successor contexts. It has no three-rank or fixed dense joint-belief requirement. LD6 can therefore supply the tuple of complete own rolls and own sequence from #65. The poker adapter's integer path and the archived Leduc NNUE chart sit outside that contract. LD6 integration and timing remain pending Claude's adapter.

## What changes at zero range

The scalar continuation equilibrium value varies continuously with the payoff coefficients on a fixed realization polytope, since both feasible realization spaces are compact. A selected equilibrium's off-support deviation vector can jump. In the three-type control, type A yields zero against both rival actions. Type B gets (-1, +1) and C gets (+1, -1). With B and C absent, the rival's full action simplex is optimal. A small positive B range selects the first rival action and a small positive C range selects the second. The scalar changes continuously as `-|r_B-r_C|`; the two one-sided limits for B's conditional deviation are -1 and +1. Both caps at zero select the half mixture, which has neither one-sided type value.

In Leduc, complementary secondary objectives on the LP saddle face split at least one absent type's deviation in **90/90 deliberately sparse tests** across 15 public leaves, both seats and three retained types. The largest observed span was **3 BB**. The scan measures differences between two witnesses on constructed ranges. One legal public boundary has a selected deviation of **3.5 BB at zero reach** and **1.5 BB** all the way down to a positive entry factor of `1e-8`. Its absolute scalar value tracks from -0.06567 toward -0.06667 smoothly. The synthetic and real controls separate equilibrium selection from finite leaf-solver error. The asymptotic convergence rate remains open.

A cap experiment stays on the base LP saddle face within numerical tolerance. For each absent rival type with positive counterfactual mass, it adds a dual bound on that type's best response relative to the frozen suffix. It minimizes one shared nonnegative slack. The reference checks the actual typed best response after the solve. Feasible zero slack selects a plan satisfying those limits. Positive slack exposes an incompatibility with the declared caps at the equilibrium face. Composing safe replacements would also require the ancestor and sibling constraints.

## Leduc convergence

All numbers below are mBB/hand. Stitched exploitability is global half-NashConv after materializing the proposed profile. Pinned root means the acting seat's root rows are fixed and every descendant decision remains free. History counts include the procedural discovery and boundary setup. Times are elapsed seconds in concurrent CPU processes, with root verification charged and offline profile diagnostics separated.

| Mode | Rounds | Pinned loss | Stitched exploitability | History visits | Continuation LPs | Charged seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equilibrium round | 16 | 6.157 | 77.518 | 12,424 | 978 | 4.92 |
| Equilibrium round | 64 | 5.306 | 40.686 | 37,000 | 3,948 | 11.80 |
| Equilibrium round | 128 | 3.035 | 29.234 | 69,768 | 7,908 | 21.00 |
| Equilibrium round | 256 | 1.847 | 26.776 | 135,304 | 15,828 | 39.70 |
| Round with typed caps | 128 | 3.210 | 28.854 | 69,768 | 8,829 | 48.99 |
| Fixed-profile round | 256 | 54.260 | 924.675 | 135,304 | 0 | 3.51 |
| Full depth | 16 | 7.624 | 102.796 | 64,128 | 0 | 3.11 |
| Full depth | 64 | 0.810 | 14.863 | 249,984 | 0 | 3.84 |
| Full depth | 1,024 | 0.0169 | 0.437 | 3,967,104 | 0 | 17.52 |

The round-cut equilibrium control benefits from a visit-only budget. At about 70k visits, it reaches 29.2 mBB/hand and the full-depth control's latest sample is 102.8. The comparison reverses on measured time. The full-depth run had already reached 14.9 mBB by 3.84 s. LP solves and repeated typed backups are separate work counters. Typed caps lower stitched exploitability modestly at 128 rounds, increase root loss and LP work, and require up to 3.758 BB of slack along the run. Full depth remains stronger within the measured wall-clock budgets.

The raw smaller-game runs confirm that additional horizon and lower root loss need not imply a strong complete strategy. At 128 rounds the depth-two equilibrium KP3 run has root loss 0.041 mBB-equivalent and stitched exploitability 43.9. The corresponding KP13 values are 0.0289 and 10.1 in the same units. The full-depth 256-round controls reach below 1e-8 in native payoff units on both games.

## Deepening and state provenance

Each horizon gets 32 rounds. Compare restarting with the original blueprint, transporting only active behavior, and transporting behavior plus compatible arrays. A compatible row has its entire continuation inside the old horizon for every occurrence. The archived contributions are then valid for the historical profiles, because the affected local experiment is unchanged. Those rows keep their own discount clock. Rows exposed to changed payoffs reset cumulative regret, innovation, and realization statistics. Restarting from a shallower current policy remains a valid initialization with zero memory. Transporting regrets for changed utilities does not recover the deeper game's historical regret. Realization statistics require consistent own-reach weighting and a shared trajectory to represent a common average. This partial reuse does not establish a convergence theorem for the combined run.

Three KP3 and thirteen KP13 rows are carried into the full-depth stage. Leduc has no eligible rows in the evaluated ladder, so the compatible run equals policy warming. In Leduc, the cold third stage finishes at 1.86 mBB pinned and 35.4 mBB stitched. The equilibrium policy-warm stage finishes at 7.77 and 59.8 mBB, after another 32 full-depth rounds. Deepening does not beat the uniform full-depth reference consistently. The raw traces retain useful intermediate incumbents and count both setup visits and leaf solves.

## Frozen policy scaling and safety

The older #58 deployed blueprint starts at 2.287 mBB pinned and 51.565 mBB stitched. The later #63 seed-42 checkpoint starts around 0.063 µBB pinned and 7.85 µBB stitched. Search starts with the frozen policies and zero search-local strategic memory in both cases. This separates reuse of a policy from resuming training state.

On the older policy, full depth first certifies a root improvement at 7.28 s and finishes at 0.673 mBB pinned and 18.24 mBB stitched at 64 rounds. The fixed-profile search certifies one intermediate root improvement, then finishes with a worse raw candidate. The equilibrium LP and neural proposals retain the initial certified root throughout their measured budgets. On the later checkpoint none of the tested procedures passes the certificate margin. This is a finite-budget result for these initialization and boundary choices.

The frozen neural arm uses the same archived value network for both blueprint stages. At 32 rounds it proposes 5.38 and 3.97 mBB pinned with stitched losses of 108 and 134 mBB, respectively. The older case makes seven unsupported boundary calls and charges 480 one-time fallback history visits plus 14 LP solves. The later case makes no fallback calls. Both runs peak at approximately 431 MiB RSS, including the reference, inference runtime and diagnostics. Ordinary belief changes remain exact. The two archived eager-fallback preparation runs preserve the same candidate trajectories with a different setup work charge.

For any proposal, independent feasible realization witnesses evaluate the security interval with descendants free. The earlier strict relative rule accepts only when the proposed lower bound exceeds the incumbent upper bound by the declared margin. Incumbent fallback leaves the previous root intact. The margin is a floating-point tolerance with a separate LP feasibility check. The certificate applies to the pinned root comparison. The profile and nested replacement guarantees require separate witnesses. Raw and accepted root scores, raw and associated complete-strategy exploitability, certification time and the first accepted decision are logged separately.

## Reproduce

From the repository root, activate the scientific Python environment with NumPy, SciPy, Numba, PyTorch and Matplotlib. Use an isolated output directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
out=/tmp/negamix-depth-reference
git fetch origin refs/pull/58/head refs/pull/63/head
bash training/run_depth_reference.sh "$out" core
bash training/run_depth_reference.sh "$out" deepening
bash training/run_depth_reference.sh "$out" frozen
python -m unittest -q test_recursive_depth test_four_quadrant test_cfr_optimizer
python training/report_recursive_depth.py "$out" "$out/report"
```

The results directory includes loss curves, the zero-range control, work and memory measurements, and complete raw traces. [Results](../results/depth-limited-recursive-reference/)
