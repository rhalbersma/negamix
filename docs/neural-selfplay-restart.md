# Neural-only Leduc restart — Codex handoff

## Goal and constraints

Resume the width-64 NNUE-style neural-only self-play line. No persistent tabular regrets or hidden tabular realization averages, no precomputed equilibrium targets in primary training, no oracle support or spectral geometry. Temporary exhaustive traversal targets are allowed; discard after learning. Both seats learn from the current network. Sampled games are not required. Use PRs, never direct main pushes; BSL-1.0.

Recover prior neural implementations and checkpoints from PRs #1–6, and the MMD diagnostics in #7–12. Review #13–15 and the separate tabular/geometry research archives. Verify the capped 8 BB model against standard fixed-limit Leduc; never silently substitute one for the other. The earlier width-64 run may require an external checkpoint not stored in Git. Inventory before declaring recovery.

## Controlled variants

A: alternating CFR+. For each seat, derive p from nonnegative regret r by regret matching (uniform fallback), evaluate opponent-frozen counterfactual action values Q, g = Q - <p,Q>1, target r' = [r+g]+. Fit targets with network weights; reevaluate the other seat using the updated network. Distinguish stale/synchronous and true alternating training. Use realization-weighted linear averages only if network-encoded; diagnostic external accumulators must not drive training and must be disclosed.

B: same accumulator, optimistic readout p' = RM([r'+lambda*g]+), lambda = 0.5/(1+||g||/(||r||+eps))^2. At zero regret use conservative fallback. Preserve the actual policy readout (encode it or reconstruct from network state), rather than silently losing optimism between training steps. No extra critic evaluation in tabular version. Report any extra neural state/heads or inference cost.

C: IREG-PRM+: norm-preserving predictor h=r+Q-theta*1, with ||[h]+||=||r||. Positive initialization required. q=RM([h]+); evaluate U at predicted profile. r'=[h+(U-Q)-<q,U-Q>1]+. Use active-prefix quadratic projection: d=sort(r+Q-max(r+Q)) descending; for each prefix k compute S=sum(d), T=sum(d^2), a=(-S+sqrt(S^2+k*(||r||^2-T)))/k; choose consistent prefix, h=unsorted d+a. Test ties, zero norm, extreme scales, projection accuracy and inactive actions. Check original formulation and update scheduling against PRs #14–15. Do not confuse norm-preserving prediction with full-update norm preservation.

## Neural representation and experiments

Inspect actual feature accumulators, shared width-64 layers, belief/value/CFV/policy heads. Determine minimal state needed to encode cumulative regret magnitudes, current policy and optimistic readout. Avoid normalizing away local regret scale. Consider network-encoded realization sums plus denominator or other justified average representation. Explicitly label fixed-target distillation and tabular+network hybrids as diagnostic controls, not neural-only solving.

1. Reproduce existing checkpoint, game rules, evaluator, exact tabular CFR+ and deterministic save/resume. Preserve checkpoints outside Git if appropriate.
2. Capacity diagnostics: fixed targets for policy, regrets/norms, CFVs, and optimistic readout; compare actual exploitability and numerical precision float32/64. Do not use equilibrium labels in primary self-play.
3. Identical cold-start A/B/C pilots with at least three seeds, same architecture and budgets; charge all target generation, fitting, optimizer steps and warm-up.
4. Diagnose shared-weight strategic communication: measure cross-infoset prediction changes from local gradient updates, useful generalization versus interference, support and norm distortion, policy lag, projection error, low-reach behavior, alternating seat interference. Global geometry is diagnostic, not solver input.
5. Width 16/32/64/128 only after capacity evidence. Then depth-limited search, leaf values, iterative deepening, information-driven selective expansion, continual resolving and forgetting.

## Metrics

Exact two-seat best response; half NashConv in micro-BB/hand, consistent payoff units. Primary gate: strictly below 1 micro-BB/hand for 100 consecutive evaluated checkpoints; preregister cadence. Current/average evaluated separately. No oracle choosing better policy per checkpoint. Cold-start comparison to tabular CFR+ realization average. Count every seat-equivalent traversal, forward/backward pass, examples, optimizer steps, total training wall time, evaluation time separately, peak/persistent memory, checkpoint size, time-to-gate. Record seeds, hardware, dependencies, configs and negative results. No claims of speedup from fixed-budget accuracy alone.

## First PR deliverables

Inventory and verified evaluator/game spec; reproducible tabular baseline; checkpoint recovery or explicit missing-state report; capacity tests; then controlled online self-play pilots with machine-readable logs and resumable checkpoints. Separate infrastructure PR if needed. No uncontrolled hyperparameter sweeps.

The previous chat experiments suggest CFR+ is a strong cold-start foundation and adaptive optimism modestly improves last-iterate convergence. These results need independent reproduction. Shared neural weights may provide an additional implicit strategic communication channel, but may also destabilize learning. Test rather than assume this. Keep recursive depth-first traversal and local updates, no explicit global Nash polytope, Jacobian or LP in production.

Research machine previously reported: Xeon E5-1650 v4, six cores, GTX 1050 Ti. Do not presume access to that machine.
