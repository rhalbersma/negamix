# Test-time search with frozen neural policies in standard Leduc

License: Boost Software License 1.0.

## Question

How much exact whole-policy exploitability can one buy with additional inference computation? The benchmark is the 240-public-node standard fixed-limit Leduc game from PRs #23 and #24. The experiment keeps the three archived width-128 checkpoints and both strategic readouts fixed. Five earlier seed-42 checkpoints cover one through 10,000 updates. The exact sequence-form Nash checkpoint uses the archived uniform completion for zero-own-reach rows.

## Search and evaluation

- **Depth.** Each player gets at most one decision per path in the balanced one-ply experiment, and at most two at depth two. Stop at a decision where its actor has exhausted their quota. Chance consumes no quota. Enumerate all card outcomes exactly. Terminal values are always exact. The union of nonterminal cutoff histories contains 81 nodes at depth one and 54 at depth two.
- **Public ranges.** Each public node carries both seats' three rank-wise action-reach factors. The rank-pair chance matrix supplies blockers and deal/board probabilities. Descending through an action multiplies the actor's three reach factors by that action's probabilities. No head or solver call receives the realized private cards. The solver maintains all three rank rows at a public decision and pools every compatible opponent rank into the same row. Normalize each incoming action-reach vector by its sum at each local root, with a uniform substitution for an identically zero vector. This normalization sets the scale of the warm-start mass; the exact card weights stay in the continuation matrix.
- **Exact leaf.** Freeze continuation play to the blueprint. Back up the full public tree once for each readout, yielding a matrix `K[h,r,s]` of seat-0 payoff in chips times private-deal and public-board chance for each rank pair. The two counterfactual payoff vectors are `K @ reach[1]` and `-K.T @ reach[0]`. At every action and local iteration this contraction incorporates the current opponent action reach, without weighting by the seat's own reach or normalizing per private rank. At public chance nodes sum the child matrices: board chance already appears in the descendant matrices.
- **Neural leaf.** Fit a new 9-output linear value head on the checkpoint's frozen public ReLU features. With float64 SVD least squares, regress the nine exact coefficients at all 96 public decision histories and mask impossible pairs. This head's output layer takes the public range factors through the two contractions above, exposing six belief-conditioned CFVs. The full 128-feature head measures in-sample interpolation in a finite game. The restricted 16-feature head supplies a deliberate approximation control. Fit and freeze both once per strategic readout. Nash uses seed-42 public features solely for the value heads.
- **Local solving.** Use alternating CFR+ with the root actor first. Cold start uses uniform actions and zero regrets. Warm start uses the frozen strategy and a regret pseudomass of 0.25 times each row's blueprint policy in the normalized local units. Apply the linear average of the post-update root policies from local iterations 1 through the budget. At each subsequent public decision solve again with the ranges induced by the deployed ancestor policies. Aggregate all root decisions into one complete policy for each configuration.
- **Outcome.** Evaluate both exact sequence-form best responses to the complete deployed policy. Exploitability is half NashConv, converted from chips at two chips per BB, reported in µBB/hand. Each seat's deviation gain is retained. The control checks the local quota and exact root values at all 96 roots, validates nonuniform opponent contractions and the first regret update, matches pair-kernel payoff to the sequence-form payoff independently, and checks deployed legal rows and public reach propagation. One-ply checks run before two-ply construction.
- **Compute.** Time one complete counterfactual evaluation over all public states, including batched public feature and policy inference, exact kernel preparation or neural coefficient prediction, and recursively solved local policies. This is the cost of constructing a deployed policy for exact evaluation. A single sampled hand visits fewer histories. Reuse public feature and leaf coefficient outputs across local passes. Log seat passes, forward and backward node visits, three-element CFV dots, histories inferred, exact setup nodes and wall time. JIT warmup is outside inference timing, and exact best-response evaluation and supervised value-head fitting have separate timings. Use a single host and median of three local timings, with seven repeats for small batched forward passes.

## Resolving and the Nash control

This is unsafe local improvement. The solver uses blueprint **profile** continuation payoffs. It has no outside option constraining opponent counterfactual best-response values to their blueprint bounds. Updated ancestors also alter the ranges used by descendant solves. The resulting set of root decisions may therefore open counterfactual deviations elsewhere. Safe resolving would require a separately validated opponent-value constraint or resolving gadget with valid bounds and appropriate treatment of unreachable histories.

The Nash graft diagnostic scores policies that copy only selected rank rows from the exact-leaf, warm, one-iteration policy. It classifies reach under the original Nash blueprint. These grafts isolate the effect of replacing rows without re-solving with the grafted ancestor distributions.

## Reproduce

From the repository root with the archived PR #24 environment, set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2`. Python 3.11, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.15.0+cpu, Numba 0.68.1 and Matplotlib 3.11.2 ran on an AMD EPYC 9V74. Use an empty results directory and supply the checkpoint folder.

```bash
inputs=$(mktemp -d)
cp results/standard-neural-cfr/{seed-0.pt.gz,seed-42.pt.gz,seed-43.pt.gz,checkpoint-sha256.json} "$inputs"
cp results/standard-leduc-search/intermediate/*.pt.gz "$inputs"
python training/standard_leduc_search_experiment.py --inputs "$inputs" --output search-run
python training/standard_leduc_search_report.py --results search-run \
  --training results/standard-neural-cfr/cold.json.gz \
  --early-training results/standard-leduc-search/early-reference.json.gz
```

Regenerate an intermediate with `python training/standard_neural_cfr.py --steps N --seeds 42 --output intermediate-N` and compress `intermediate-N/seed-42.pt` to `step-N.pt.gz`. The early one-update-cadence training trace used the same program with `--steps 100 --cadence 1`. The sweep records compressed and uncompressed SHA-256 digests and verifies the unchanged archived payload hashes before it evaluates the final checkpoints. The results preserve all tested budgets and both best-response gains.

The one-update current policy is numerically sensitive. The training decoder reports 1,372,576.887 µBB/hand and the batched Torch deployment reports 1,352,112.078 µBB/hand for the same readout. Positive-part normalization can amplify rounding in rows with essentially zero mass. The sweep uses the batched Torch deployment consistently, including its zero-lookahead comparison. The one-update average matches the training reference. All three archived checkpoints reproduce both readouts within 10⁻⁵ µBB/hand.

## Results

All exploitability values below are µBB/hand. The search column selects a posteriori across both depths, all budgets, both starts and all three leaf variants. It is an upper bound on the observed benefit of automatic budget selection on these policies.

| Frozen checkpoint | Zero-lookahead current | Best searched current | Zero-lookahead realization average | Best searched average |
| --- | ---: | ---: | ---: | ---: |
| Seed 0, 40,600 updates | 473.819 | 16,868.649 | 0.596 | 9,681.826 |
| Seed 42, 47,600 updates | 823.016 | 19,941.011 | 0.830 | 13,833.795 |
| Seed 43, 27,400 updates | 1,127.284 | 22,591.580 | 0.596 | 13,255.625 |

All 576 configurations on the six successful-checkpoint readouts increased exploitability. None of the 1,632 search configurations reached the micro-BB threshold. Each intermediate readout at 100 updates and later also regressed for every configuration. At one update, search improved the average in 91 of 96 configurations. At ten updates only two did.

![Exact whole-policy exploitability as local search increases](../results/standard-leduc-search/warm-search.png)

The Nash blueprint measured 3.47 × 10⁻¹⁰ µBB/hand. One warm iteration with exact leaves produced 49,375.327 µBB/hand at either depth. A graft applying only the three initial-state rows stayed at 6.11 × 10⁻¹⁰ µBB/hand. Applying all 215 positive-mass rank rows reached 4.77 × 10⁻⁹ µBB/hand. Applying only the 73 zero-mass rows reproduced the entire 49,375.327 µBB/hand regression. In this control, search changed off-path action choices that matter to an exact best response. The best exact-leaf Nash search across the sweep still measured 17,123.908 µBB/hand.

Across the three final realization averages, the warm exact-leaf median was 14,343 µBB/hand after 128 iterations at depth one and 14,690 at depth two. Their observed full-policy construction times were 4.11 and 6.62 ms. A median batched zero-lookahead inference was 0.163 ms across the six final readouts. At 128 iterations the search used 262,144 and 467,968 local node visits at depths one and two, respectively. All the intermediate budgets, cold-start times and per-seat best-response gains are in the sweep archive. More iterations and greater depth sometimes raised exploitability.

The median deployed-range CFV RMSE was 0.142 chips for the restricted head and 1.36 × 10⁻¹⁵ chips for the full head. Exact leaves independently reproduced the high-accuracy head's failure to improve competent policies. The results can still differ between exact and near-exact leaves when tiny value differences break a regret-matching tie.

## Equal-quality training comparison

From the one-update realization average, the selected depth-two warm exact-leaf search at eight iterations reduced exploitability from 1,186,806 to 263,746 µBB/hand. It took 0.76 ms to build the complete policy. Nine additional training updates in the one-update-cadence trace reached the same quality in 1.19 ms of training after the first update. Starting at ten training updates, the best search reached 228,273 µBB/hand in 1.18 ms. Two further training updates matched that quality in 0.24 ms. These are incremental measured times following the source checkpoint. They use observed first passages and omit best-response evaluation from both sides. A one-time training update remains available for future hands. These finite-game results supply no evidence of an orders-of-magnitude training-compute substitution for this search operator.
