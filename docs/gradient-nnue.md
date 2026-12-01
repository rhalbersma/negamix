# Gradient-trained NNUE recovery: status at the pause

This milestone was paused when the priority moved to search-distillation self-play (rhalbersma/negamix#57). The milestone asked for a W64 network trained by Adam to store predictive DCFR+ optimizer memory: cumulative regret and the realization average. This note records what was measured and where the limit lies. The code is in `training/selfplay_*.py`, `stationary_fit.py`, `belief_generalization.py` and `pbs_value.py`. Raw trajectories are under `results/gradient-nnue/`. Leduc results are in BB/hand; the other games use native units.

## What was found

1. **Initialization.** The original U(0, 0.71) accumulator saturates the clipped units. With it, no layer-1 neuron receives gradient, κ stays near 1, and KP-3 and Leduc stall at about 0.16 and 0.4. Codex's N(0, 0.025²) learns (`results/gradient-nnue/init/summary.txt`). Over long Leduc runs even the Gaussian network drifts into saturation: about 99% of accumulator units end at zero and 88–94% of hidden units are clipped. A gradient that leaks only in the backward pass did not change recurrent learning.
2. **Stationary fitting separates the causes.** From-scratch Adam on frozen exact Leduc targets reaches 100 mBB and 10 mBB. It stalls at about 1.5–3 × 10⁻⁴ for the 100 µBB, 10 µBB and 1 µBB targets. The exact W64 analytic chart represents these targets (rank 61), so the failure is optimization (B), not representation (A). The per-row TV of the average policy stays at 6–9% because rarely reached rows are fitted poorly.
3. **Recurrent learning is limited by average storage.** Batching K = 17 exact updates per fit, as in Codex's #53, matches K = 1 progress per strategic update at about 1/17 of the compute. Square-root coordinates (Codex #55), 256 Adam steps per fit, and width 128–256 each help. The best Leduc neural average was 3.6 × 10⁻³ (root coordinates, K = 17, G = 256, annealing anchored at 10 mBB). The exact average of the same trajectory was 3–5 × 10⁻⁵. Annealing anchored at the first evaluation was harmful.
4. **Beliefs.** A learned belief head memorizes one belief per public history. On held-out ranges its TV equals the "ignore the ranges" baseline. Following DeepStack, ReBeL and Student of Games, the adopted convention is an exact, frozen Bayes layer, for which held-out TV is 0 by construction. A trainable Bayes residual drifts because variant D backpropagates the strategic losses into it.
5. **DeepStack-style labels.** An exact CFR+ labeller solves the Leduc round-2 subgame from arbitrary root ranges. At equilibrium ranges, per-hand CFVs differ between subgame equilibria by up to 0.14. PBS values agree to 6 × 10⁻⁶, which is ReBeL's uniqueness remark. This labeller is available for the later range-conditioned local-search step.

## Why it was paused

Storing the cumulative average inside a network forces the network's own fitting error back into its next target. Every arm reproduced this ceiling. Search distillation, in which the network predicts the solver's average policy and the solver is temporary, is the established alternative. It continues in rhalbersma/negamix#57.

Boost Software License 1.0.
