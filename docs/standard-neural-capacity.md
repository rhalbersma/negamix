# Standard Leduc zero-lookahead supervised milestone

This uses the standard fixed-limit fixture from PR #18. The tree
has 240 public nodes and 96 decision histories. The exact evaluator
matches the archived implementation node by node and on terminal
payoffs and chance weights. Its two-seat exploitability scores
agreed on three randomized profiles within 2.33e-10 µBB/hand.
Capped 8 BB Leduc remains a separate fixture.

The standard sequence-form LP teacher measured 3.47e-10 µBB/hand.
Thirty-six acting history/rank rows have zero own realization mass
and receive a uniform completion. Public posterior calculation falls
back to the feasible card prior if the exact public evidence has zero
mass. On this teacher, uniform probability floors of 1e-7, 1e-8 and
1e-9 raised exploitability to .18215, .01821 and .00182 µBB/hand,
respectively. The successful neural readout uses no uniform floor.
The independent tabular CFR+ realization average at 100,000 updates
scored .1841464 µBB/hand. Fitting that teacher separately reproduced
.1841464 in independent deployment.

## Policy-only fitting

The first screen retains two width-256 perspective accumulators and
two width-controlled clipped layers, adapted to standard-Leduc
public action/board tokens. Features carry the full observable action
prefix and seat indicator. The output supplies three rank-conditioned
rows and masks illegal actions. Belief conditioning adds the nine
public joint rank probabilities. No actual opponent rank enters the
input. Both the features and the model use float64 in the FP64 arms.

The width-64 screen used up to 768 full-batch zero-decay AdamW steps
and up to 200 L-BFGS iterations. It compares an independent L-BFGS
initialization, FP32 and FP64, fixed teacher versus self-generated
beliefs, ordinary cross-entropy, realization-weighted squared
probability loss, and two non-softmax readouts. Widths 16, 32, 128 and
256 were also screened with shorter matched schedules. KL for a
fixed teacher differs from cross-entropy by a constant and uses the
same gradients, so it was not run as an identical arm. These budgets
were much longer than the prior 32-step pilot. They do not establish
a gradient-fitting ceiling. The width-64 no-belief softmax fits
finished at 1,219 µBB/hand in FP32 and 1,412 µBB/hand in FP64 with
AdamW followed by L-BFGS. The belief-conditioned FP64 run finished
at about 258,547 µBB/hand in its independent rollout. Metrics
distinguish that rollout from fixed-teacher feature inference.

The inexpensive regression run also fits Matching Pennies, RPS and
Kuhn with a width-64 policy head. Matching Pennies and RPS reach
double-precision-scale gaps. Kuhn reaches a gap of 2.67e-4 in its
native payoff units after the matched 512 AdamW steps.

## Verified positive control

A shared random ReLU layer from 56 public features and a learned
linear probability readout fit the same teacher by full-batch least
squares. Random hidden weights are independent of teacher labels.
No history-indexed policy table, teacher model, search or LP is used
at deployment. The model calculates its nine action scores directly
from the observation and uses a nonnegative masked simplex readout.

**Width 95 was the smallest tested model to pass.** Its 95 features
plus the readout bias have full row rank across 96 public decision
histories. It achieved 2.69e-7 µBB/hand under independent rollout.
Width 96 reached **2.87e-8 µBB/hand** with 6,345 neural coefficients,
mean TV 6.56e-15, maximum TV 7.14e-14 and maximum realization error
3.71e-14. Its measured readout fit took about 1.4 ms. The width-95 network uses
6,175 weight multiplications per public-history call. Consequently
the verified result is representational feasibility with shared
features. It is an exact finite-domain interpolation control whose
width scales with the observed rank. It supplies no evidence yet on
compression or generalization to bigger games.

The archive contains both successful weights, rank and condition
diagnostics, fixed and rollout metrics including on/off-path errors
and worst public path/private rank, and the negative gradient fits.
Effects of joint auxiliary losses use PR #22's wider experimental
context. They are outside this isolated policy milestone.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=training
python training/standard_neural_capacity.py --output "$OUT/fit"
curl -fsSL "https://raw.githubusercontent.com/rhalbersma/negamix/4176288655b371ff73e0617f616b98ffccc82627/research/2026-11-30/cfr_energy.py" > "$OUT/cfr_energy.py"
python training/standard_capacity_controls.py --archive "$OUT/cfr_energy.py" \
  --save-policy "$OUT/supervised-95.pt"
```

[Tabular archive](https://github.com/rhalbersma/negamix/pull/18) · [Earlier neural pilot](https://github.com/rhalbersma/negamix/pull/22)
