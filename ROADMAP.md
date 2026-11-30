# Living roadmap

Order is deliberate: establish correctness and reproducibility on small games, learn strategic representation, then grow search complexity. Do not conflate improved tabular optimizer with finished Negamix.

| Stage | Milestone | Exit criterion |
| --- | --- | --- |
| 0 | Reproducibility and archive audit | verified game/evaluator, deterministic baseline, source dependencies and checkpoint recovery report |
| 1 | Neural representation capacity | measure policy, regret-scale, CFV and average/readout approximation versus exact exploitability, including numerical precision |
| 2 | Neural-only full Leduc self-play | controlled cold-start CFR+, adaptive optimism and IREG; no hidden tabular state; sustained exact gate and complete cost accounting |
| 3 | Balanced recursive search | formal negamax+CFR semantics, private-state pooling, exact chance/reveal handling, perfect-info reduction, tabular and neural tests |
| 4 | Depth-limited search | learned leaves and policy, value errors quantified, increasing depth compared to exact reference |
| 5 | Iterative deepening and unbalanced trees | safe pruning where proved, LMR-like reductions/re-search with convergence and error accounting |
| 6 | Information-driven budget | surprise/suspense and strategic salience compared against ordinary depth/reach controls; all feasible reveal types initially expanded |
| 7 | Continual resolving and forgetting | safe interfaces, changed beliefs, bounded memory, retained performance and explicit error bounds |
| 8 | Scale across benchmark quadrants | Mia/Liar's Dice, Battleship, larger poker, small Stratego then full Stratego |

## Immediate tasks

Follow [PR #20](https://github.com/rhalbersma/negamix/pull/20), not another large tabular hyperparameter sweep. Inspect PRs #1–6, #18–19 and current branch state. Recover width-64 architecture/checkpoint, audit capped versus standard Leduc, establish baseline and capacity. Run A/B/C with same features, initialization and budgets; isolate neural approximation, optimizer behavior and interference. Compare float32/64 if precision limits gate. Width 16/32/64/128 only after evidence. Exact exhaustive self-play first, no sample/rollout requirement.

## Theory track (parallel, not a production dependency)

Prove the balanced case first; then selective schedules and bounds. Understand equilibrium-neutral directions, local metric and regret energy, restricted communication, and neural generalization. Use explicit LP/spectra/JVP/Newton only as references unless a scalable local approximation earns its cost. Resolve full Kuhn selection and Leduc factorization if useful to explain failures, not as prerequisites to neural training. Investigate interleaved two-player recursion only with reach-consistency accounting.

## Gates and comparisons

Accuracy target in Leduc is below 1 micro-BB/hand for 100 consecutive checkpoints, exact two-seat best response, independently for each policy readout. Specify cadence before running. Report full cold-start time, traversals, network work, memory and evaluation cost. A pilot that misses this target is still useful if documented; do not block all research indefinitely on a particular architecture. Larger games may require defensible alternative metrics and limits. Perfect-info tests must recover conventional minimax semantics; selective tests must separate empirical performance from proven bounds.

## Change control

STATUS is the current queue, RESEARCH is evidence history, THEORY is mathematical map and VISION is durable intent. Modify roadmap through milestone PRs, document why priorities change. Keep abandoned approaches searchable.
