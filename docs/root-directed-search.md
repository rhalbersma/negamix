# Root-directed search scaling and the full-depth fallback

This stacked milestone implements the public controller outlined in Sections 6 and 7 of the Negamix manuscript. Spatial depth and strategic effort are independent. The independent pinned LP measures quality offline. It cannot order, stop, or deploy an online search.

## Controller and certificates

The declared root is the first public decision and is pooled across private types. A move resolves publicly across all compatible contexts. Root actions that reveal disjoint public branches may choose separate integer cutoffs. The layout rejects any cutoff that splits an information set. Matrix actions hidden from the opponent disable the split path. Temporary numerical prefix layouts are built by depth-first rule traversal. On-demand response maps and leaf computations use the bounded disposable cache. The controller's scout retains only one root-sized coefficient array.

Build the scout from a pooled exact best reply against the initial fixed completion. A dot product with trial root probabilities then measures the signed gain against that same reply with the same hero continuation. Its action advantages provide branch ordering. This proxy can fail when the opponent's active response or the optimal hero completion changes. It is an estimate, with no bound on pinned loss. Scale a running estimate of positive proxy gains by action sensitivity and a count-based expansion/learning cost. Compare extending one public branch against another block of learning on the current layout. A selective offer can skip certification when its root is unchanged or its proxy regresses. All published policies still pass the original exact entry-cap certificate and retain a feasible incumbent. There is no permanent branch removal.

For the deployed root witness, let L be the exact security of its particular complete hero policy and U the best-response payoff to some feasible full opponent policy. Then v(p) ≥ L and v* ≤ U, so 0 ≤ Δ(p) ≤ U−L. Keep the highest verified L with its complete witness and the smallest U from any feasible opponent policy. The resulting upper bound is monotone, up to numerical tolerance. The stopping control may stop once this conservative upper bound is 1 µBB/hand or less. This is a sufficient stopping test. The gap can be dominated by irrelevant continuation error and need not be tight for root loss.

## Convergence conditions

Every third adaptive block goes to a full-depth lane whose local objective has the same root reach, no cutoff, and no changing fixed suffix. Its regret, realization average and iteration clock persist across optional refinements. The unbounded operational schedule must keep assigning positive effort to that lane. For a finite perfect-recall zero-sum game, if the full-depth CFR realization average has saddle gap g_t tending to zero, its root satisfies

~~~text
0 ≤ Δ(p_t) ≤ v* − min_y u(x_t,y) ≤ g_t .
~~~

The left inequality follows from relaxing the pin. The middle inequality uses x_t itself as a feasible completion. The final inequality uses the opponent's feasible averaged realization plan to upper-bound v*. Convergence of one seat's root does not imply a small complete-policy saddle gap at a finite budget.

At the global root there is one empty-sequence entry cap in each seat's resolving problem. In exact arithmetic, a full-depth average with strictly better seat security is admissible at the endpoint of that seat's candidate ray. Convex support and the certified ray preserve the old witness or improve it. If the incumbent has a strictly positive security gap, sufficiently accurate full-depth averages eventually offer improvements. This makes the full-depth fallback compatible with equilibrium convergence under the full-regret hypotheses, including an unbounded update count and preservation of cumulative state. The implementation uses a finite rounding tolerance and the experiments include DCFR as an empirical control. Fixed positive early stopping only targets its specified tolerance.

Selective spatial reduction and selective strategic learning remain compatible with that argument when they cannot starve the full-depth lane or corrupt its regret state. Pruning based only on the scout cannot delete actions from the full-depth problem. Disposable map, layout and leaf eviction is safe when recomputation preserves identity, reaches and versions. Arbitrarily forgetting strategic regret or averaging state breaks this argument. A strategy-memory limit would need its own convergence result or a separate restart scheme with unbounded completed full-depth solves. Neither is assumed here.

## Measurements

Budget checkpoints are powers of two through 1,024 on all five games and through 16,384 on Kuhn and Leduc. The controls are fixed depth 1, fixed depth 2, and uniform full-depth strategic refinement, with fixed-depth/effort cross-product replay in the predecessor PR. JIT warmup is separate. Graph construction, frozen batch inference, scout startup, map/leaf reconstruction, local optimization and the original deployment checks are charged. The independent pinned LP and global best-response diagnostics are timed separately. The raw series contain both generated edges and optimization prefix visits, and expose when a full-depth opportunity actually ran. Full-depth raw realization averages and the certified deployed policies are scored separately.

Across 258 consecutive checkpoints in each primary schedule, the adaptive bound never increased and actual pinned loss rose materially 12 times. Uniform full-depth had 19 actual increases. The 1-µBB stopping variant stopped on 15 cases, including all seven exact-Nash cases. On the frozen-final comparisons with a bracketed uniform time series and a completed uniform checkpoint, adaptive won 27, lost 77 and tied 52 at a 0.001-micro-unit comparison tolerance. Another ten lacked a completed uniform checkpoint, and twenty were at the uniform trace horizon. All are archived.

For the frozen current CFR+ Leduc policy, direct pinned loss was 1.95 µBB/hand. At the 1,024-iteration budget the adaptive schedule reached 14.98 µBB/hand while lowering global exploitability from 593.33 to 363.95 µBB/hand. It had spent only 146 of those iterations on the full-depth lane. At 16,384 budgeted iterations, with 9,362 full-depth updates, actual pinned loss reached 0.149 µBB/hand. Uniform full-depth reached 0.601 at 1,024 and 0.213 at 16,384. For the frozen current DCFR policy, the 16,384 endpoints were 0.212 adaptive and 0.173 uniform-full. These are sample paths with nonmonotone true loss, rather than a convergence-rate estimate.

At Leduc depth two and one iteration, the prefix contained 121 private histories. The startup and pass generated 7,767 edges overall. Exact profile leaf values generated 1,815 edges below the cutoff, and the two entry response-map builds generated 3,870 edges including their prefixes. After subtracting the 120 in-prefix edges per map, at least 5,445 generated edges served the two full-suffix tasks. These costs arise from exact continuation/cap semantics rather than nominal strategic depth. The bound and scout startup also use full enumeration. This pilot identifies the full-suffix bottleneck without replacing exact certification with a heuristic.

## Reproduce

Extract the frozen inputs as in the baseline PR.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python training/probe_root_controller.py --inputs inputs --game all --output root-adaptive
for game in kuhn leduc; do
  python training/probe_root_controller.py --inputs inputs --game "$game" \
    --max-power 14 --output root-adaptive
done
python training/report_pinned_root.py --experiment adaptive --raw root-adaptive \
  --output root-adaptive-report
PYTHONPATH=training python -m unittest test_pinned_root_oracle test_pinned_root_controller \
  test_negamix_scaling test_negamix_throughput test_negamix_transposition \
  test_negamix_implicit test_generic_negamix test_generic_neural_ladder \
  test_negamix_nested test_negamix_block_cache test_negamix_directions
~~~

There are 1,539 raw records across 21 paired starts. Results are timing samples from application runs. They establish the correctness of cutoff pooling, exact deployment, and eviction of disposable computation. They do not establish a general finite-budget advantage for this scout.

