# Negamix agent instructions

## Workflow
- Work on dedicated branches and submit pull requests; never push directly to main or shared integration branches, merge without authorization, or overwrite another agent's work.
- Preserve Boost Software License for independently authored code; respect upstream licenses.
- Read the relevant milestone specification, existing tests and checkpoint manifest before editing. Keep unrelated research tracks untouched.
- Preserve negative results and certified baselines. Do not silently change optimizer semantics, target definitions, payoff units, tolerances or certification gates.

## Reasoning and execution economy
Reduce reasoning expenditure, not verification expenditure.
- Prefer low reasoning effort for routine execution, existing calibration recipes, checkpoint checks and reporting; medium for novel implementation or diagnosis; high for subtle correctness failures or difficult mathematical work. These are operator recommendations, not a claim that agents can change their own model settings.
- Use deterministic scripts for experiment loops, gate evaluation, summaries and checkpoint validation. Reuse existing diagnostics before writing new ones.
- Run bounded batches; inspect compact summaries at meaningful decision points rather than polling frequently or repeatedly reading unchanged files and complete traces.
- Avoid redundant concurrent agents. Use single-threaded, low-priority (nice 19 where supported) CPU experiments by default unless the task calls for different resources.
- Keep a compact resumable manifest: phase, recipe/version, seed, source commit, checkpoint hashes, optimizer and RNG state references, work counters, outstanding hypotheses and next command.
- Commit at meaningful milestones. Archive essential restart checkpoints and raw evidence without duplicating large artifacts unnecessarily.

## Calibration
- Follow the authorized game-specific recipe and gate. For A–E calibration, preserve the prescribed 32-consecutive-fit window and required deployment contexts on both seeds; do not generalize phase-specific exceptions.
- Evaluate teacher-conditioned, own-Bayesian and learned-belief contexts where supported; label which are required. Use independent exact best-response checks where available.
- Advance automatically after a passed gate only within the authorized scope. On failure, isolate teacher convergence, target motion, range transfer, gradient interference and neural projection errors before increasing compute.
- Prefer small matched controls and policy/range grafts; default to at most three diagnostic arms before reassessing. Stop and report if a new optimizer, architecture or materially different strategic objective is needed.
- Preserve seed-specific repairs as such. Never treat a locally greedy response as a globally robust equilibrium target without verification.
- Report endpoints, window maxima/medians, strategic rounds, Adam steps, examples, elapsed time, units and checkpoint hashes.

## Correctness and research reporting
- Distinguish current, averaged, sampled and deployed strategies; record target and belief semantics and evaluator versions.
- Distinguish measured exploitability, theoretical certificates, empirical checks and conjectures. Never label unrun tests or missing CI as passing.
- Account for all online work in matched-cost comparisons; separate offline evaluation and idealized cost models from measured runtime.
- Retain valid certified incumbents; validate cached information against changes in ranges, continuation, frontier and information-set closure.
- Report blockers, deviations from the requested protocol, skipped checks and remaining uncertainty. Do not claim background work or successful execution without evidence.
