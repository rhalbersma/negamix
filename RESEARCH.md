# Research history and evidence

This is a living index, not a replacement for raw logs. Evidence labels: **Derived** (conditional mathematics, see THEORY), **Repository experiment** (code/results archived; not necessarily independently reproduced), **Preliminary** (historical chat-side report, rerun required), **Negative** (failure in specified experiment, not impossibility theorem), **Open**. Never upgrade an archived claim to reproduced without an independent run and identifiable logs.

## Phase A: neural Leduc and plateau

- [PR #1](https://github.com/rhalbersma/negamix/pull/1), [#2](https://github.com/rhalbersma/negamix/pull/2), [#3](https://github.com/rhalbersma/negamix/pull/3), [#4](https://github.com/rhalbersma/negamix/pull/4): original capped Leduc neural-only width ablation, checkpoint restart, exact Ivey evaluator, plateau diagnosis and continuation. Checkpoints may be outside Git. Earlier goals included loss to Nash reference in milli-BB; this is not identical to exact exploitability or the current micro-BB gate.
- [#5](https://github.com/rhalbersma/negamix/pull/5): R-NaD, NeuRD, Ataraxos controls. [#6](https://github.com/rhalbersma/negamix/pull/6): zero-lookahead self-play blueprint, MMD targets and belief controls. Repository experiments; inspect rules and training state.
- Preliminary chat-side fixed-target neural policy distillation achieved sub-micro-BB float64 and in some float32 cases; hybrid tabular-plus-neural projection showed larger float32 errors. Not neural-only solving. [#13](https://github.com/rhalbersma/negamix/pull/13) records provisional results. Capacity and online stability remain separate questions.

## Phase B: MMD and spectral analysis

- [#7](https://github.com/rhalbersma/negamix/pull/7), [#8](https://github.com/rhalbersma/negamix/pull/8), [#9](https://github.com/rhalbersma/negamix/pull/9): exact MMD audit, matrix and Kuhn gates, spectral tuning, projection perturbations. [#10](https://github.com/rhalbersma/negamix/pull/10): Anderson acceleration and strategic preconditioning. Dense whitening improved frequency spread but could destabilize full nonlinear update; do not assume conditioning alone suffices.
- [#11](https://github.com/rhalbersma/negamix/pull/11): sequence-form dilated entropy; [#12](https://github.com/rhalbersma/negamix/pull/12): dimensionless local normalization. CFR+ remained strong on standard Leduc. Earlier conditional-Q MMD ratio about 158, local normalization about 90 on a snapshot, dilated entropy about 627. Operator and coordinate conventions differ; do not compare ratios as invariant game properties.
- [#13](https://github.com/rhalbersma/negamix/pull/13): retrospective and roadmap. [#16](https://github.com/rhalbersma/negamix/pull/16): archived seed-7 CFR+ versus MMD plot.

## Phase C: IREG and strategic dynamics

- [#14](https://github.com/rhalbersma/negamix/pull/14), [#15](https://github.com/rhalbersma/negamix/pull/15): documentation-only preliminary IREG transient and oracle preconditioning studies. Three-phase convergence (oscillatory plateau, rapid drop, slow tail); local norms stabilize, but norm saturation alone does not explain convergence. Norm transplantation and oracle scale optimization suggest a causal metric effect. Approximate frequency ratios 53 learned, 8.8 optimized; oracle results do not count as deployable speedups. Reproduce from archived code where possible.
- [#18](https://github.com/rhalbersma/negamix/pull/18): tabular research archive, source and CSV exports. Includes alternating/simultaneous RM+, cached/alternating IREG, Anderson/Chebyshev, MP/RPS/RPS*/Kuhn directional controls, fixed/adaptive optimism, polynomial updates, forward/backward curvature, depth-wise GS. Read its README for dependencies and missing long logs. Some source was reconstructed from earlier experiments, some CSVs are rendered exports; audit provenance, imports and clean-checkout execution before calling reproduced.
- Preliminary findings: alternating CFR+ is much stronger than simultaneous in standard Leduc. Its average is the reference. Adaptive optimistic readout gives roughly 1.5–2x time-to-gate in small pilots, but loses early and is not proven globally. Support restrictions and depth-wise GS plus optimism did not add reliable benefit. Pure directional correction fails from cold start; forward-backward correction fails Nash fixed-point preservation; higher-order simultaneous integrators did not justify cost. Forward curvature and force+response can achieve excellent late current policies, not necessarily faster time-to-target. Frozen Chebyshev experiments are not full nonlinear solving. No orders-of-magnitude cold-start improvement established.
- Stop arbitrary coefficient sweeps; revisit only with a new mechanism or a reproducibility issue. Maintain negative results with conditions, not categorical rejection.

## Phase D: equilibrium geometry

- [#19](https://github.com/rhalbersma/negamix/pull/19): LP, restricted-face, Newton/complementarity, Kuhn selection and Leduc polytope diagnostics. Kuhn exact restricted strategic operator and conservation laws in THEORY. Full solver selection is still not predicted from initialization. Historical entropy-model runs are not full extensive-form MMD/R-NaD.
- Preliminary standard Leduc LP/rank estimates: 337 sequences and 144 information sets per seat (verify model), equilibrium dimensions 14+43=57, with 20 on-path and 37 off-path realization freedoms. Preflop policies appeared unique; 15 public postflop blocks give affine decomposition. Random recombination supports but does not prove full product factorization. Rational certification outstanding. Spectral extraction reports 46 nonzero pairs and 57 neutral dimensions on a particular 149-dimensional sequence-form active face, ratio ~231 in unweighted coordinates. Do not infer this from full KKT nullity. LP/Newton and explicit geometry are diagnostic only.
- Restricted LP can be certified by allowing full opponent deviations; restricting both sides' deviations can produce false confidence. Newton needs support/feasibility/conditioning checks. Numerical accuracy at an oracle warm start is not a cold-start comparison.

## Phase E: current restart

- [#20](https://github.com/rhalbersma/negamix/pull/20): neural-only self-play specification. Compare alternating CFR+, adaptive optimistic CFR+, IREG with identical architecture and budgets. No hidden persistent tabular state. Shared network weights as an implicit communication channel is a hypothesis.
- Separate game models: standard fixed-limit Leduc used in many tabular experiments versus capped 8 BB Leduc in earlier neural work. Establish exact rules, payoff units, chance and evaluator before comparing.
- Current primary gate: exact half NashConv strictly below 1 micro-BB/hand for 100 consecutive evaluated checkpoints; report cadence, current and average separately. Charge all training work from cold start. See STATUS and AGENTS.

## Ledger maintenance

Append milestone entry with date, code commit/PR, evidence label, game/config/seeds, logs, evaluation/cost definition, result and limitation. Keep raw results and resumable checkpoint pointers. Record failures. A chat narrative is not an authoritative benchmark; resolve discrepancies with code and independently reproduced logs. Preserve historical results rather than rewriting them to fit new conclusions.
