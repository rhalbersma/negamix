# Anytime budgets, iterative deepening and local scouts

License: Boost Software License 1.0.

## Scope

This follow-up uses the compositional operator and proof in [the boundary milestone](generic-nested-composition.md). It retains PR #29's frozen strategic readouts and the complete-policy scorer. Each experimental pass deploys only changes satisfying its current boundary commitments. Equal-quality references remain the measured training trajectories and PR #30's archived root search. Early and converged blueprints are used for refinement ablations, with both readouts, both optimizers and all three seeds. The composition study contains the intermediate and late checkpoints.

## Persistent state and objective validity

Keep the certified incumbent independently of the current proposal. On additional budget the state can retain its local cumulative regret, weighted realized action masses, and iteration index for exactly the same objective. The objective token covers the editable layout, both absolute entry reaches and both fixed local suffixes. The same signature lets the raw solver continue even if its own previously edited rows have been replaced in the certified incumbent. Eligibility of that raw candidate still uses fresh caps. When changed reach or a fixed continuation changes the objective, reset local regret and averaging. When depth expands, initialize the new objective from the certified incumbent; reuse compatible compiled layouts and maps, but keep the earlier optimizer state separate.

A common positive multiplication of all incoming opponent reaches at a fixed target-seat objective rescales every action value by that scalar. CFR+ clipping and signed DCFR discount commute with this rescaling. A correctly rescaled cumulative regret row gives the same immediate regret matching. Unequal changes across incoming states need not preserve directions or signs, and changing both entry reaches can alter the strategic averaging weights. This implementation uses a conservative reset after objective changes. The structural regression covers both resume and reset after an ancestor move.

One accepted phase cannot lower incumbent quality under the exact certificate assumptions, because each stage can retain the previously deployed policy and every replacement rechecks its actual entry reach. This is an anytime guarantee on the incumbent. It gives no convergence rate for the candidate generator. The matched cases compare three passes at iteration increments 4, 4 and 8 against fresh four-, eight- and sixteen-iteration solves, plus the same multi-pass schedule with regret and averaging reset between passes. In the reset schedule the previous certified incumbent and valid maps survive. A comparison that treats those reset proposals as entirely fresh policies would miss this source of variation.

The deepening schedule uses one-, two-, three-ply and full-depth passes with four local iterations each. Direct full depth uses sixteen iterations. Every counterfactual traversal, recompilation, reset and branch certificate contributes to the measured cost. These are matched update horizon schedules. Their visited history counts and wall time differ.

## Scout and selective semantics

A feasible opponent response supplies a valid lower supporting form per entry. A reduced sparse matrix supplies an approximate entry optimum, with absolute omitted coefficient mass as a certified residual bound. If a sequence payoff may change by a known coefficient error, contracting its absolute contribution with nonnegative hero reach and bounding each foe sequence activation by one bounds that entry's optimum above and below. An upper vector within every cap certifies the endpoint. A lower value greater than its cap certifies endpoint rejection. Overlap is unknown and triggers the exact local check. A tangent proof can separately rule out the whole positive direction when a binding entry has a positive outgoing support slope. Endpoint rejection can still leave room for a partial step.

Selective refinement runs a shallower public child schedule with two local iterations where available. Information-set closure is validated at every effective cutoff. It re-searches a child at the next depth when the scout is inconclusive and the exact local attempt found no useful step. Different public branches can therefore receive different work. Versions are renewed after installing a change. The same proof certifies every accepted reduced or re-searched replacement. These finite schedules provide an anytime fallback. A general convergence theorem for selective search remains open.

The trajectory probe samples actual public decisions using exact chance while solving only the observed public boundary at each decision. Hidden history chooses the realized behavior *after* solving, using the acting information set. Each solver call sees all histories in the boundary. The independent scorer evaluates the resulting complete strategy after the trajectory. The simulations compare a fresh session per hand with one carried across six hands for each starting checkpoint. Its total elapsed times include all observed decision calls and sampling. Network evaluation is separately measured by the composition runner. This benchmark does not include rebuilding a frozen network on each action.

## Reproduce

Use the same archive inputs and environment as the composition PR.

```bash
for game in pennies rps perturbed kuhn leduc fixtures; do
  python training/run_negamix_nested.py --inputs inputs --game "$game" \
    --suite refinement --output refinement
done
python training/negamix_local_probe.py --inputs inputs --output scout.jsonl.gz
python training/negamix_trajectory_probe.py --inputs inputs --output trajectory.jsonl.gz
python training/report_negamix_nested.py --runs refinement --output report \
  --suite refinement --scouts scout.jsonl.gz --trajectory trajectory.jsonl.gz
```

## Results

The refinement sweep checked **2,048** deployed phase checkpoints. The largest observed rise in a seat best-response payoff was **5.55 × 10⁻¹⁷** payoff units for seat 0 and zero for seat 1. The archived phases preserve the certified incumbent throughout. The optimizer continued at 1,081 local sites and reset at 4,131 sites whose objective signature had changed. The repeated changes impose real setup work.

The multi-pass persistent schedule obtained lower exploitability than an independent 16-iteration restart on **23 of 30** converged realization-average blueprints. The improvement count was six of six in Kuhn and two of six in Leduc. Retaining the incumbent with fresh regret and averaging beat retained regret on all six Kuhn cases and three of six Leduc cases. The reset variant tied the rest of the Leduc cases to the material threshold. It generates different proposal directions after every committed move. Incumbent persistence is useful here even where carrying optimizer state is neutral or harmful.

Deepening obtained lower exploitability than direct full-depth search on **23 of 30** converged averages, with no case achieving the lower-quality-target and lower-cost comparison simultaneously. The Leduc median was **559 ms** through all four depths versus **150 ms** direct. The current strategy can reuse earlier incumbents, but refreshing deeper objectives and recertifying descendants more than paid for that. The data do not establish an iterative-deepening acceleration.

![Anytime budget curves on the converged averages](../results/generic-nested-refinement/refinement-anytime.png)

At threshold 10⁻⁴, the standalone interval scout decided **146 of 161** raw endpoints with **zero observed false decisions**. It accepted three, rejected 143 and referred 15 to the exact check. The median scout evaluation with a prepared lower support was about **10 µs**. Rejecting a whole endpoint did not automatically discard its realization ray. In the 24 matched early and converged Leduc cases, the complete scout instrument used **7,572** support passes after baseline inheritance versus **9,185** for the exact path. Both include any approximate support pass performed in addition to the ray. Baseline inheritance and envelope setup are charged separately. The median certification module time for these cases was about **105 ms** versus **138 ms**. These cross-run wall times complement the deterministic pass counts.

The local LP found strict improvement in **158** of the 161 probed entry problems. The finite candidate ray moved in only **51** of those. This exposes a proposal-direction bottleneck under tight multi-entry commitments. The caps alone do not account for that lack of progress. Only **15 of the 51** accepted moves also passed the sufficient all-reach cone test. Point certificates therefore provide materially more latitude at the same safety assumptions.

Selective search reduced passes and wall time in all six converged Leduc comparisons with balanced scouting. Five of the six produced higher exploitability than the corresponding balanced run. The seed-0 DCFR case improved from **0.819 to 0.807 µBB/hand** while reducing complete time from **188.9 ms to 153.6 ms**. It used **216** prefix passes rather than **652**, and re-searched three public branches. This establishes a limited computational win under the stated local proof. It did not repeat across all seeds. The targeted hidden-choice fixture also checks the unknown-to-research behavior with a zero-security-margin direction.

![Refinement methods at final phase](../results/generic-nested-refinement/refinement-quality-compute.png)

On 36 sampled hands per mode and game, holding a session across hands changed median Leduc time from **10.74 to 8.07 ms per hand** and **2.19 to 1.40 ms per observed decision**. Kuhn went from **3.13 to 1.41 ms per hand** and **1.04 to 0.44 ms per decision**. Leduc reused about 20% of its tested maps across these paths, with 68 invalidations. Kuhn reused about 71%, with seven invalidations. These timings describe conditional decision search under the sampled paths. The complete search cost and actual resulting full-policy values remain separately recorded.

## Remaining research gate

The immediate nested theorem and the anytime incumbent gate pass under their stated conditions. This experiment establishes safe unequal public branch depth, explicit uncertain scouts, certified re-search, and reduced work in specific regimes. The current selective policy lacks a convergence result and its quality advantage is seed-dependent. Fully charged compositional search remains slower than PR #30's matched root solve. The most direct next experiment is to use the cached opponent entry supports to generate coordinated feasible directions, then update only changed frontier blocks. Test both against the same entry-LP gap and retained root and trajectory baselines before expanding depth controls.
