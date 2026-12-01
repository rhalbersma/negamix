# Recursive computational prices and offline head targets

This study applies the computational-economics track of PR #45. It preserves Claude's branches and leaves the existing strategic networks frozen. It uses exact deterministic enumeration and the strict hero-payoff certificate adapter from the preceding continuation milestone.

## When a scalar price transfers

Suppose a child action improves a local scalar score by G_child and the parent objective is a fixed affine function of that score with coefficient w>0 over the whole proposed block. Other children and the clock cost are independent. If the child's cost is measured in the parent's clock units, the root surplus is w G_child − λ_root C. Dividing by w proves λ_local=λ_root/w. A root threshold T with other children contributing k then maps to (T−k)/w. A tolerance in those same score units scales the same way. The sign of surplus and the common ordering within that child are preserved. The local scheduler cannot compare raw local surpluses across children without the outside weight. A zero coefficient provides no scalar incentive under those assumptions.

A fixed reach weight for a fixed chance sum satisfies those hypotheses. A max or min with active-path switches need not. If root relevance is a vector, the appropriate first-order weight at a smooth active face is the pairing of child score changes with a parent sensitivity covector. Caps can make this weight nonunique. At a kink the limiting active affine forms are direction-dependent, and summing independently priced changes can double-count shared slack. A shadow price describes a resource trade-off. It does not certify any strategy or justify discarding a region from exact calculation.

Use finite interventions to test the difference. Behind a margin of 1, each 0.6 change has zero root benefit. Together they create gain 0.2. At price 1 and cost 0.04 each, isolated surplus is −0.04 for each and joint surplus is 0.12. This is a finite-breakthrough control with exact arithmetic, not an empirical claim that one lookahead can discover all useful combinations. Record separate paired expansion and re-search offers in the trace rather than deriving them additively from one-branch outcomes.

## One-block scheduler and safety

The parent request carries a threshold, tolerance and price. Public-child invocations receive a candidate local price and threshold by the linear transfer as a coordinate convention. Entry mass is a feature and a heuristic relevance scale in real games, not a certificate weight. The parent compares prediction-derived root surplus against zero and selects a finite operation estimated to fit the deadline. The live replay runs only the selected invocation. Child calls use the implicit rule adapter with exact enumeration and bounded disposable caches. Local scopes build strategic, spatial and re-search offers from the frozen witness, and the paired offer combines two scopes before a root correction. Verification evaluates a direct witness-guided root proposal. Success requires exact strict relative replacement. A candidate returned after the deadline is excluded from that deadline's quality. Setup itself can already exceed a tight budget. The heuristic price does not omit any part of an exact certificate or make a hard runtime promise.

This is a one-block allocation study. Child requests are carried and logged at the invocation boundary. The local optimizer still runs the requested finite block and does not use a heuristic threshold as a cutoff. An asymptotic controller using it must retain the independent persistent full-depth and incumbent-pinned streams of PR #37. One sufficient integration is to freeze the incumbent across protected certification epochs, reserve nonvanishing full-game work, and let the incumbent-pinned upper witness become arbitrarily tight before reopening heuristic replacements. If an incumbent stays at least δ below the game value, any full-depth offer with lower witness within δ/3 of the value will eventually beat the protected incumbent upper bound once that bound is within δ/3 of its pin. Accepted relative replacements are monotone, so the gap cannot remain above any fixed δ. A positive nominal share is insufficient if frequent heuristic replacements restart the pinned problem before the necessary accuracy. The pilot leaves the existing convergence streams intact and does not test their integration or claim convergence for arbitrary state eviction. Scalar pricing here is a first interface for paired offers and recursive requests.

## Four-head targets

The archive stores an enumerated fork for every candidate operation at each training or held start, including declined, paired and re-search operations. This avoids conditioning labels on the earlier controller's choice within these enumerated slates. The slate and game families are still selective. Labels do not identify counterfactual outcomes of arbitrary sequences of fresh policies.

| Expected consumer | Recorded input or target |
| --- | --- |
| Value | Exact measured continuation gap and certificate-width changes as offline labels |
| Policy | Frozen behavior projected into the public-root context |
| Sensitivity | Per-type/action probability correction for each executed finite block, plus signed exact pinned gain |
| Control | Finite-block wall cost, work, strict verified gain, threshold crossing, and severe-loss risk for candidate offers |
| Belief representation | Observable exact reach mass from allowed public context, with no sampled hidden assignment |

Features are dimensions, operation kind, nominal depth and updates, frozen root entropy, a legal rival plane's force norm, aggregate live entry mass and a feasible initial bound. Exact LP outputs are targets only. Fit simple offline ridge heads, with training-range input and output clipping for the guarded control. Unclipped ridge and constant predictions are archived. The held grouping excludes seed 43, standard Leduc, larger rank-four/five Leduc and one rare-error case from fitting. The game labels and all oracle fields remain outside the feature vector. The measured target is a finite-block supply curve over the specified operations. It is not a fixed depth label. No NNUE layers or trained heads are created yet.

## Held-out evaluation

There are 104 explored operations, 61 held-out, and only four strict improvements in the complete slate. Guarded ridge reduced held log-cost MAE from 2.18 to 1.19 versus a constant. Unclipped ridge extrapolated badly. The guarded sensitivity correction MAE was 0.095 versus the constant's 0.044, and severe-risk Brier loss was 0.409 versus 0.372. Both are negative transfers. These small, grouped forks do not support rare-risk calibration or a claim that cheap features predict reliable decision gain.

Across 120 paired budget/price replays the economic and uniform allocations tied in certified quality. In ten actual held-out live invocations per method at 10 ms and price 0.01, both methods tied in all ten. They each repaired the held-out rare blunder. The priced method missed two deadlines and the uniform control missed five. A live missed deadline retains the original incumbent for scoring. These small wall-clock counts are workload diagnostics, without a general latency or quality advantage.

## Perfect information

For a fixed evaluated scalar subtree tree, the strategic state collapses to a value and an alpha-beta window. Negamax propagates the negated window (−β,−α). Once the lower bound meets β, additional work cannot change that caller's cutoff decision. This makes cutoff probability and work natural ordering targets. An aspiration failure is an unresolved bound or fail-soft result, so the control charges an open-window re-search. In the exact depth-two example, both move orders return score 3, with six versus seven visited nodes. A wrong narrow window costs ten versus eleven total visits including re-search. Late reductions, extensions and quiescence correspond to offers with different cost, uncertainty and cutoff probability. A reduced or quiet result needs a valid window bound to become an exact cutoff, or it remains a prediction subject to re-search. The allocator never replaces exact alpha-beta with a policy estimate. See [Knuth and Moore](https://doi.org/10.1016/0004-3702(75)90019-3) for the classical search analysis.

## Reproduce

~~~sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p study-economics
python training/probe_decision_economics.py --output study-economics/traces-final.jsonl.gz
python training/report_decision_research.py --experiment economics --raw study-economics/traces-final.jsonl.gz --output study-economics-report
python -m unittest test_decision_economics
~~~
