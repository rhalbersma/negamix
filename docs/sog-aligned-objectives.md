<!-- SPDX-License-Identifier: BSL-1.0 -->

# SoG-aligned frozen-teacher NNUE

This study is stacked on the Mia Phase A investigation at ff5799b. The networks, teachers and Adam recipes remain pinned. Search uses explicit public beliefs and leaves the trained parameters fixed.

## Objectives and reductions

| Arm | Belief | Policy | Value |
| --- | ---: | ---: | ---: |
| BPV | 1 | 1 | 1 |
| PV | 0 | 1 | 1 |
| PV20 | 0 | 0.05 | 1 |
| PV100 | 0 | 0.01 | 1 |

Policy is forward KL on legal actions. Row mean divides the sum of KL by the number of supervised information rows. Public sum aggregates all information-row KLs in each public example and divides only by the number of public examples. The numerator is identical. With fixed full batches, public sum therefore multiplies the policy gradient by the information-row-to-public-row ratio. The three matrix fixtures have ratio 1. Mia samples 96 roller and 96 receiver observations per batch. With 21 roller types and a singleton receiver this gives a factor of 11. Traces give unweighted gradient norms under the selected reduction, weighted contributions and pairwise cosines in the shared public and strategic layers. When one gradient is identically zero the cosine is undefined.

Value uses Huber with threshold 1 in the existing training units. The value reduction is the mean over valid typed targets, independent of the number of policy rows. The poker/LD6 adapter keeps its established maximum-terminal-utility normalization for training values. Mia retains internal cash utility. These reductions make the coefficients SoG-inspired. The earlier total-loss scaling with policy fixed at one is tracked as a distinct pilot because Adam includes an absolute epsilon.

Under exact belief overrides the policy/value layers see normalized realization ranges, with chance compatibility applied separately. The evaluator uses exhaustive chance handling and global two-seat best responses. Teacher-context values receive the frozen teacher ranges. Own-strategy policy evaluation uses ranges induced forward by the deployed policy. For belief-degenerate MP, RPS and perturbed RPS, chance compatibility admits a single deal. Their belief objective has zero gradient. Value supervision uses only the acting seat's defined payoff at each observation. The matrix benchmarks have no strategic continuation frontier.

## Protocol and provenance

The ladder uses the materialized Q1 first-micro realization-average checkpoints for MP, RPS, perturbed RPS, KP3, KP13 and Leduc, and the archived Q1 PDCFR+ first 1e-6 crossing for LD6. Mia uses the autonomous bottom-up BH teacher whose independent rational score is 0.000770489 mBB/hand. Raw runs identify the teacher policy by SHA-256. All runs use seeds 0 and 42.

The common first-seven-game budget is eight fits of the original Phase A full-batch persistent Adam recipe. A fit uses 64 joint and 64 embedding-only Adam steps with the established cosine schedule. Both Adam instances persist across fits. Mia uses its existing 2,048 stratified full-head Adam steps. Both reductions use exactly the same examples and batches within each game. The two budget schedules are separate historical game-specific recipes.

Existing identical BPV and PV traces are reused at the matched prefix. Archived KP13 and Leduc BPV full-run checkpoints remain historical controls. For missing endpoint rank, own-context and boundary inputs the evaluator can replay the archived eight-fit prefix. It logs the absolute exploitability difference from the archived prefix. Replays use the same teacher and settings, with separately identified output weights. Matrix public-sum results reuse the mean rows because equality of the two objectives holds for every batch.

## Search controls

KP3 through LD6 use the archived #67 alternating PDCFR+ balanced recursive solver at a horizon of two strategic choices, with budgets 0, 16 and 64. Its adapter views the existing materialized benchmark tree. At the frozen blueprint, exact boundary Qs are compared with an independent full-depth CFV backup on every active row. Exact boundaries evaluate the fixed suffix policy per history. Learned boundaries evaluate typed continuations at the current exact ranges. An impossible public posterior uses the exact suffix, with those uses counted. Both arms stitch the same frozen suffix and undergo full-game best-response evaluation. The measured work separates history visits, boundary inference, direct blueprint inference, range construction, optimizer time and global verification. A finite refinement can regress, including with exact suffix values.

Mia uses its established whole-DAG BH correction at 128, 256, 512 and 1,024 local rounds per entry. The exact boundary is the independent LP entry vector. The learned boundary integrates the typed value at a fresh throw against known dice chance. A rational best-response calculation checks the first crossing of 1 mBB/hand in each corrected arm. The independently trained typed and scalar boundary controls from ff5799b remain separate sources.

## Units and gates

Raw standard benchmark scores are half-NashConv in the game's original scoring units. Leduc reports millibig blinds per hand. MP, RPS, perturbed RPS and LD6 report thousandths of native utility, and the Kuhn variants report thousandths of their native betting units. Mia converts internal cash exploitability by 2,000, so 1 BB equals 0.5 internal cash units. The review tables use these denominators without mixing their numerical magnitudes. Direct and corrected 1-milli-unit checks are separate. Earlier micro-unit and sustained milestones remain historical controls.

[SoG paper and supplementary material](https://www.science.org/doi/10.1126/sciadv.adg3256) · [Mia value investigation](https://github.com/rhalbersma/negamix/blob/ff5799b/docs/mia-phase-a-value.md) · [Balanced reference #67](https://github.com/rhalbersma/negamix/pull/67)
