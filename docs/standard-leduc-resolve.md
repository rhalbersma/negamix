# Equilibrium-preserving recursive resolving in standard Leduc

License: Boost Software License 1.0.

## Setup

This experiment uses the standard fixed-limit Leduc game and frozen policy readouts from PRs #24–25. The global root policy is left as shipped, even in the full-suffix diagnostic. The unsafe code and results in PR #25 stay intact. The only invocation of unsafe search here reproduces its exact-leaf, warm, one-iteration, one-ply Nash control. Its graft that preserves all zero-joint-reach information-set rows is diagnostic only.

The resolving construction follows Brown and Sandholm, *Safe and Nested Subgame Solving for Imperfect-Information Games* (2017), section 4.2. The section describes giving the opponent an opt-out payoff equal to their blueprint counterfactual best-response value. [Paper](https://arxiv.org/abs/1705.02955)

## Boundary state and units

For resolving seat `i` and public history `h`, send two three-element vectors:

- `x` contains the absolute reach from the resolving seat's own actions prior to `h`, by private rank. At the global root each element is one. Chance and the opponent's action probabilities are excluded.
- `b` contains the opponent's permitted counterfactual best-response values, by opponent private rank. Each is in chips, weighted by the resolving seat's absolute reach and the joint physical private-deal and public-board chance. No opponent action reach or posterior renormalization is used.

The public path determines the available actions, card compatibility and chance weights. Terminal utility coefficients include the actual six-card-deck probabilities. At public chance nodes sum the board branches once. The opponent selects one action per opponent-rank information set after pooling all compatible hidden resolving-seat ranks. All ranks are supplied as vectors, with no realized cards passed to a solve. A rank with zero compatible hero and chance mass has value zero. If all of the resolving seat's reach is zero, preserve the incumbent there. A zero opponent or zero joint blueprint reach does not allow skipping constraints when the resolving seat can reach the history. There is no uniform-belief substitution. Cold regret matching uses uniform **actions** as its optimizer initialization.

## Safety argument

Assume a two-player, zero-sum, perfect-recall game, a public subtree closed under both players' information sets, fixed ancestor actions of the resolving seat, exact chance, and one resolving seat at a time. Let `v(h, r; x, s)` be the opponent's counterfactual best-response value for rank `r` under resolving strategy `s` and entry reach `x`.

Every feasible exact solve obeys `v(h,r;x,new) <= b[r]` for every rank. Initially choose `b[r] = v(h,r;x,old)`, making the incumbent feasible. In the follow/terminate gadget, the opponent's value against any one-seat candidate is `sum_r max(b[r],v(h,r;x,new))`, up to the common factor needed to normalize gadget chance. The terminate payoff per reached rank equals `b[r]` divided by its chance mass in the corresponding unnormalized units. Zero-mass ranks contribute zero. The incumbent attains `sum b`, so any exact minimizer must satisfy every cap. The local LP enforces those inequalities directly on the root of a Bellman epigraph and minimizes their sum as a secondary choice among legal replacements. It uses no global solve except the separate experiment setup for the Nash blueprint.

At a fixed opponent decision, its value is the rank-wise maximum across actions. At resolving-seat decisions and chance nodes it is the sum of child values, because the resolving-seat action factors and chance are already in the terminal reach. These operations are monotone. Thus lowering a subtree's root vector cannot raise the full-game opponent best response. This includes deviations into blueprint-unreached histories. Replacing the first seat can affect only its opponent's best response against it. Applying the same argument to the other seat yields two valid unilateral replacements, and a Nash blueprint stays Nash by minimax. This is a strategy-value guarantee and allows Nash-equivalent policies to change.

The recursive implementation sends the actual candidate's certified child vectors after a parent resolve, with the corresponding absolute child reach. Recursing under a child keeps the edge reach fixed and preserves its inherited cap. A tight parent witness therefore composes by the same max/sum operations. An arbitrary loose initial cap only guarantees the supplied bound. It gives a no-worse-than-blueprint guarantee when the bound is tight or when a separately proved allocatable parent budget provides the same guarantee. A per-rank forecast at one reach vector is insufficient to evaluate a different reach; the frontier model needs a valid reach-dependent support function or upper bound.

## Exact LP, finite optimization and cutoff certificates

- **Exact control.** The LP uses per-history, per-rank resolving-seat realization flow and per-opponent-rank Bellman epigraph variables. At an editable hero decision the child flows sum to the parent flow. At fixed hero decisions the blueprint proportions are equality constraints. Opponent and chance edges preserve the absolute resolving-seat factors. To improve conditioning, scale all LP flow and value units by total nonzero resolving-seat entry reach. Independently re-evaluate the LP policy in original units and keep the feasible incumbent if the numerical solve fails or violates a cap.
- **Finite CFR+.** Optimize the follow/terminate gadget by alternating CFR+. Cold starts begin with zero regrets. Warm starts give local blueprint rows 0.25 chips of regret pseudomass. The deployment candidate uses a linearly weighted realization average of the post-update resolving-seat policies. Evaluate the candidate's three opponent CBVs before deployment. An excess above 2 × 10⁻¹² chips rejects the entire replacement. The fallback stays with the previously feasible incumbent. Finite iteration count alone conveys no safety. The proof uses exact arithmetic. Floating-point acceptance has a tolerance per local boundary; the experiment independently checks the actual effect on both full-game best responses.
- **Depth limits.** A balanced decision limit of one or two per seat restricts where the resolving policy may change in a local solve. The resolving-seat suffix stays frozen below the cutoff, while the opponent may still deviate all the way to terminal play. The main depth-limited sweep uses an exact reach-dependent continuation, evaluated by expanding that suffix. It demonstrates correctness without a suffix-cost reduction.
- **Prefix-only certificate.** Let `F_h(x)` denote the exact opponent CBV vector against a fixed resolving-seat suffix. Each component is the support function of the opponent's contingent continuation policies, with linear terminal expectation in `x`. Hence `F_h(x) <= sum_s x[s] F_h(e_s)` by positive homogeneity and subadditivity. The three stored basis responses give a conservative linear upper envelope for all nonnegative incoming reaches while the represented suffix stays fixed. The prefix verifier backs up this envelope, uses exact terminals inside the prefix, and can certify a candidate if the root upper vector fits its cap. Online verification performs no full suffix best-response traversal. Offline envelope construction uses exact diagnostic probes. Conservative slack can reject even the incumbent as a newly proposed model certificate; retaining an already certified incumbent remains valid in that case.

The current complete experiment obtains initial messages from an exact blueprint trace and verifies each candidate using an exact local CBV recurrence. Global sequence-form best responses and the global LP are diagnostic only. The prefix verifier isolates an online path that consumes safe leaf messages without an exact suffix solve. A production caller must supply a prior certificate and valid leaf bounds for the actual suffix. This experiment supplies no guarantee for unconstrained learned continuation forecasts.

## Reproduce

From the repository root with the archived PR #24 Python environment, set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2`. Stage the frozen checkpoint payloads and checksum manifest from PR #24 plus the regenerated intermediates from PR #25. The runner checks SHA-256 after decompressing every checkpoint and checks that all zero-lookahead policies reproduce PR #25.

```bash
inputs=$(mktemp -d)
cp results/standard-neural-cfr/{seed-0.pt.gz,seed-42.pt.gz,seed-43.pt.gz,checkpoint-sha256.json} "$inputs"
cp results/standard-leduc-search/intermediate/*.pt.gz "$inputs"
python training/standard_leduc_resolve_experiment.py --inputs "$inputs" \
  --unsafe results/standard-leduc-search/sweep.json.gz --output resolve-run
python training/standard_leduc_resolve_bounds.py --inputs "$inputs" \
  --output resolve-run/cutoff-bounds.json
```

The main run verifies individual replacements for each seat at all 95 non-root public decision histories, then runs the full recursive Nash gate before evaluating any neural checkpoint. The global BR metrics and scores for both seats and all budgets are archived. Configuration wall time charges neural inference, initial exact messages and both recursive constructions after JIT warmup. It describes building a policy at every public state. It excludes independent global best-response scoring. The node counter counts forward reach and backward value passes. Local optimization bookkeeping and LP work are charged by wall time.

Generate the summary and figure with `python training/standard_leduc_resolve_report.py --results resolve-run --bounds resolve-run/cutoff-bounds.json`.

## Results

The unsafe one-iteration Nash control reproduced **49,375.327 µBB/hand**. Off-path-only replacement reproduced the regression. Preserving the off-path rows brought exploitability to **4.77 × 10⁻⁹ µBB/hand**.

The independent single-seat checks covered 570 root, seat and depth combinations, including 51 with all resolving-seat ranks at zero entry reach and 51 with zero opponent action reach. Of these, 461 took an LP candidate and 109 skipped. Every one remained Nash at the evaluator's tolerance. The 51 sequential, two-seat Nash configurations had a worst exploitability of **6.76 × 10⁻⁸ µBB/hand**. The baseline was 3.47 × 10⁻¹⁰. All 867 recursive configurations on Nash and the archived networks passed the absolute global two-seat BR check. The largest observed rise in a signed seat BR value was below **10⁻¹² chips**, within the floating-point tolerance.

Each row below selects the best inspected configuration separately for the finite solver and the LP diagnostic. Exploitability is in µBB/hand.

| Checkpoint and readout | Zero lookahead | Best finite CFR+ | Best LP diagnostic |
| --- | ---: | ---: | ---: |
| Seed 0 current | 473.819 | 372.988 | 164.391 |
| Seed 42 current | 823.016 | 756.358 | 413.807 |
| Seed 43 current | 1,127.284 | 1,040.859 | 412.001 |
| Seed 0 realization average | 0.595567 | 0.591189 | 0.281866 |
| Seed 42 realization average | 0.830179 | 0.829316 | 0.577663 |
| Seed 43 realization average | 0.595633 | 0.593509 | 0.372285 |

All 144 finite settings on the three successful realization averages stayed below 1 µBB/hand. The best finite changes lowered exploitability by **0.10–0.74%**, at **5.6–28.5 ms** of complete-policy construction versus **0.106–0.158 ms** at zero lookahead. On these averages the checker rejected 20,532 of 22,992 attempted finite candidates. Highly accurate blueprints give the gadget tight caps, and a poor finite candidate returns to the incumbent. Exact LP improvements were larger and took **388–454 ms** on these selected settings. On the one-update realization average, finite resolving reduced 1,186,806 to 302,116 µBB/hand. Five archived intermediate checkpoints were tested with unchanged weights. One numerical LP failure on a near-zero branch retained the feasible incumbent.

![Safe resolving compute and exploitability](../results/standard-leduc-resolve/safe-resolving.png)

The three-basis prefix certificate covered 2,504 cases with no false accept against exact continuation evaluation. It rejected even 97 of 626 already-feasible incumbent cases because its envelope was loose. Exact continuation had a 0.267-chip nonadditivity example under mixed reaches. This quantifies why shipping a single opponent CBV vector as if it were a continuation model is insufficient when a parent's actions change the child's reach.

A second full run reproduced all 867 configuration outcomes and 164,730 local candidate decisions.
