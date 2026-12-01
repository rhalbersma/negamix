# Selective residual repair and adversarial amplification in Leduc

## Result

An exact exploitability of 1 mBB/hand did not predict repair cost in this experiment. A small subset of defects was inexpensive to discover and repair. Uniform refinement remained the reliable method on the actual self-play residuals.

| Method | Injected cases reaching 1 µBB | Median wall speedup on hits vs the fastest matched uniform control |
| --- | ---: | ---: |
| Blind single-row coordinates, exact profile CFVs | 3 / 31 | 19.6× |
| Blind single-row coordinates, frozen learned CFVs | 3 / 31 | 26.8× |
| Blind ranked restricted sequence LP | 17 / 31 | 3.73× |
| Location-aware restricted sequence LP | 31 / 31 | 7.51× |
| Fresh predictive DCFR+ | 31 / 31 | Reference competitor |

Speedups are conditional on success and charge discovery, proposals, verification, and the initial deployment inference. The two LP lanes do exact optimization with the remaining behavioral coordinates constrained and charge setup and solver costs. The location-aware lane is a diagnostic for the value of knowing *where* to work. All reported policies are complete behavior profiles evaluated against exact two-seat best responses. Timings are observed in a shared two-CPU environment and are less robust than the traversal, critic, BR and LP counts in the raw rows.

The two natural checkpoints start at 846.0 and 279.5 µBB. Blind coordinates ended at 817.4 and 276.6 µBB. Blind LP reached 439.4 and 145.6 µBB, roughly halving both residuals, but never reached 1 µBB. The archived implicit depth/effort sweep also missed 1 µBB on every tested case. It improved natural results only to 816.9 and 264.5 µBB. This is negative evidence for the tested recursive scheduling and witness criteria, with a much smaller iteration budget than the uniform lane. Predictive DCFR+ and CFR+ both passed the two natural cases by the sampled budget of 16,384. The finer grid in PR #50 measures both crossings earlier. These results establish a favorable-case opportunity and a discovery gap. They do not establish matched-accuracy search advantage on natural residuals.

[Budget curves](../results/selective-residual-repair/repair-scaling.png) · [Matched-compute table](../results/selective-residual-repair/matched-compute.csv)

## Controlled defects

The sub-µBB checkpoints and 1 mBB counterparts are the actual PR #49 weights. Every fork records the base checkpoint SHA-256 and preserves the original and modified policies separately. A damaged policy is an overlay on the original model and its other heads. This allows its modified action probabilities to be evaluated directly without fitting a new surrogate. The natural arm uses the original exported policy without corruption.

For a fixed one-seat set of rows, interpolate the base probabilities toward chosen legal actions. Calibrate to 0.001 BB/hand with exact two-seat BRs, using the first sampled bracket on the ray followed by bisection. The solver receives only the damaged profile and its own available readouts. It receives no corruption location or amount. A separate location-aware LP receives the offline selected row set and is reported as an oracle-assisted ceiling. Preserve the opposite seat's population throughout damage construction. Seat-specific security is recorded relative to the unconstrained sequence-form game value.

Across two seeds and two choices of location and seat per family, 31 of 32 perturbation rays reached the target. Seed 42's second coupled ray only reached about 0.928 µBB on its sampled interval, and is retained as a failed calibration. Local and private-type arms both modify a single information-set row in this game. The latter chooses rank first, while root and descendant enforce spatial constraints. Rare rows use low positive joint chance-and-action mass. Subtree arms include linked public continuations. Distributed arms perturb up to 32 rows. Coupled arms change an own ancestor and descendant on the same realization branch. For all 31 calibrated cases, a best response chosen against the original sub-µBB policy left at least 100 µBB/hand of exploiter value unclaimed against the damaged policy. The best responses can switch support after small policy changes.

The offline diagnostics distinguish exact BR, intrinsic pinned-root loss, continuation loss, the game value within the witness interval, one-row restoration sensitivities, near-active actions against one best-response witness, actual chance-weighted reach, changes in BR decisions, and paired interaction. The witness action gaps are not a full characterization of the Nash polytope. Row restoration gains are nonadditive. The NPZ files include original and damaged strategies, frozen readouts, and sampled deployed and raw profiles for the primary lanes.

## Proposal, cutoff and deployment

The uniform lanes use the exact PR #50 alternating CFR+ and published predictive DCFR+ recurrences with current rollout as the first policy. Both use a fresh average and allow exact BR fallback to the current incumbent. A separately labeled 16-iteration prior arm initializes regret, realization average and both clocks.

Blind single-row scaling ranks pooled CFV pressure, using a mix of deterministic ranking and seeded exploratory offers. It removes or reduces bad-action mass while preserving proportions on a near-tied active face. Its learned variant evaluates the frozen CFV head on the damaged model's inputs. The root-only and continuation variants limit the selected public coordinates. The public-allocator proxy re-ranks public observations and type rows. A 1 µBB anchored-tolerance arm bounds each opponent BR separately relative to the original policy. The strict arm accepts one seat's contribution only after its opponent's complete exact BR improves. Because each of the two opponent BRs depends on just one player's strategy, composing separately accepted seats preserves the audited certificate exactly.

Blind LP selects up to 32 rows per seat by its own CFV pressure. It imposes the unchanged behavioral probabilities as sequence-flow constraints outside those rows. This LP uses full-game continuation geometry at an explicitly charged cost. The identical solver with the correct row set is an offline discovery ceiling. The report keeps raw candidate losses, retained quality, response contractions, fallback decisions, and separate costs. LP internals are reflected in wall time and LP counts, rather than represented as free tree passes.

The cheap continuation planes and implicit nested traversal are reused from the previous research sequence. The follow-up sweeps depths 1, 2 and 4 independently of optimizer budgets 1, 2, 4 and 8. It compares root-fixed, the archived root-adaptive controller, and archived recursive selective expansion on the same initial profiles. These are bounded experiments on the existing controllers, not a fully calibrated economic scheduler. Separate replay runs use Python allocation tracing so that the tracer does not inflate the application timings. Native runtime allocations are not fully represented by traced Python bytes. We checked the distinction between local entry contracts and complete deployed-policy loss against the safe residual work in PR #37. Claude's branch is unchanged.

## Auxiliary heads

The auxiliary sweep isolates value, CFV and legal joint-belief faults, then jointly corrupts policy and CFV and perturbs shared trunk and belief weights. Value-only changes a one-level public value estimate. Belief corruption tilts only physically allowed joint entries, then renormalizes, and the search proxy uses exact continuations with the changed conditionals. Pure value, CFV and belief arms keep zero-lookahead action probabilities fixed. The weight arm is calibrated back to 1 mBB and archives its changed weights. An untouched policy-only seed-0 local example reaches 0.61 µBB. The same overlay with corrupted CFVs remains at 1,000 µBB. The coherent cases and sampled natural controls remain far from the gate. The small sweep tests robustness of the proposed repairs. It does not validate these corruptions as a model for SGD error.

## Adversarial evaluation

For each calibrated or natural Leduc target, train a new zero-lookahead Ivey for each seat with offline exact best-response labels. Each seed also has separate Iveys trained against its unmodified sub-µBB original. All 66 damaged/natural-target Iveys reproduced their exact response values to floating-point tolerance on the frozen target. Iveys trained against the originals left median gaps of 61.0 and 97.9 µBB on the subsequent targets across the two seeds. Offense cannot improve an exact response against the same target, and the regression checks this invariance.

The adversarial tables keep both seats and independently vary defense and offense work. The fixed-target offense continues improving a response to the unsearched damaged strategy before replaying it against the enhanced strategy. The adaptive offense sees the enhanced opponent policy and uses an exact one-seat critic on that opponent to select legal row changes. It never uses the independent best-response ceiling as a proposal. Selected enhanced targets receive a separately retrained Ivey as another diagnostic. Against natural rank-32 blind-LP defense, the fixed-target Ivey gaps reached 30.7 µBB in observed seats. Adaptive 32-step offense closed all four of those natural-control gaps to the exact response. It therefore exposes remaining vulnerabilities even after defense. The decisive metric is still the exact best response against the actual deployed Nash profile.

[Adversarial payout surface](../results/selective-residual-repair/ivey-payoffs.csv) · [Exact-response gaps](../results/selective-residual-repair/ivey-response-gap.png)

## Reproduction and follow-up data

The small ladder uses Matching Pennies, RPS, perturbed RPS and Kuhn as numerical checks with native payoff units. The Leduc trace records available risk proxies, candidate rows, offline realized gains, certificate counts and seeded exploration. The operation-outcomes table includes the gain observed later in the same lane. That is a retrospective label and does not establish that one operation caused a later gain. The retrospective location-aware solver is a discovery potential diagnostic. The full four-way economic stopping study, including operation-by-operation retrospective allocation, remains open. Gain and cost data are kept separately for future controller training.

~~~bash
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ck=results/nnue-cfr-recovery/checkpoints
out=/tmp/negamix-selective-repair
python training/run_residual_repair.py --checkpoints "$ck" --output "$out/raw" --games leduc --full
python training/run_residual_repair.py --checkpoints "$ck" --output "$out/small" --games pennies rps perturbed kuhn --locations 1
python training/run_repair_auxiliary.py --checkpoints "$ck" --output "$out/aux"
python training/run_repair_ivey.py --checkpoints "$ck" --output "$out/ivey" --policies "$out/raw"
python training/run_repair_spatial.py --checkpoints "$ck" --output "$out/spatial"
python training/diagnose_repair.py "$out/raw" "$out/diagnostics"
python training/report_residual_repair.py "$out/raw" "$out/ivey" "$out/report"
python -m unittest discover -s training -p 'test_residual_repair.py' -v
~~~

Published with Boost Software License 1.0, stacked on PR #50 and retaining PR #49's checkpoints.
