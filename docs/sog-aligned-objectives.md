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

## Reproduction

The dependency for balanced search is pinned to #67 at ca4771efa6abde0e232f18f0f234947689d2f2d9. The runner imports its existing optimizer and work counters. The new adapter supplies materialized history IDs and the typed NNUE boundary.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=/tmp/sog-aligned-study
mkdir -p "$out/cut"
git fetch origin pull/67/head
ref=ca4771efa6abde0e232f18f0f234947689d2f2d9
for mod in recursive_depth recursive_leaf_oracle; do
    git show "$ref:training/$mod.py" > "$out/cut/$mod.py"
done
export PYTHONPATH="$out/cut:training"

python training/nnue_objective_study.py --output "$out/fit" --sog \
    --reductions mean public_sum --save
for reduction in mean public_sum; do
    python training/nnue_objective_search.py --sog --reduction "$reduction" \
        --checkpoints "$out/fit/$reduction" --output "$out/search-$reduction.jsonl"
    python training/nnue_objective_search.py --sog --reduction "$reduction" --diagnostics-only \
        --games pennies rps perturbed kuhn kuhn13 leduc ld6 \
        --checkpoints "$out/fit/$reduction" --output "$out/diagnostics-$reduction.jsonl"
done

p=results/mia-autonomous/bottom-up-bh.npz
for reduction in mean public_sum; do
    for coefficient in 1 0.05 0.01; do
        python training/mia_value_phase_a.py --profile "$p" --objective pv --explicit \
            --policy-coefficient "$coefficient" --policy-reduction "$reduction" --save "$out/mia"
    done
done
python training/mia_value_phase_a.py --profile "$p" --objective joint --explicit \
    --policy-reduction public_sum --save "$out/mia"
python training/mia_nnue_components.py --profile "$p" --policy neural \
    --rounds 128 256 512 1024 --certify --certify-crossing 1 --dyadic-certificate \
    -- "$out"/mia/*.pt
python -m unittest discover -s training -p 'test_nnue_objective_study.py'
```

The supported fast Mia certificate rounds legal policy rows to denominator 2^40 and evaluates this profile with the original rational best-response recursion. It records the largest row TV exactly, after the same row normalization as the rational evaluator. A coupling of the original and rounded play can diverge at each player action with probability at most that TV. Strict claim growth allows at most 21 turns with at most four strategic decisions each, and utility has span two cash units. The two security bounds are expanded by 168 times the measured row TV. Exact evaluation of the unrounded policy is retained for inconclusive near-threshold cases. The new test compares the enlarged bracket with the original rational bracket.

[Per-game endpoints](../results/sog-aligned-objectives/endpoints.md) · [Raw records](../results/sog-aligned-objectives/)

## First seven rungs

- MP and RPS fit uniform policies to numerical accuracy with every weighting. Perturbed RPS stays close to the frozen teacher's approximately 0.000937 milli-native exploitability.
- KP3 shows the first material trade-off. In row-mean runs, 0.05 reduces typed RMSE relative to equal PV while direct exploitability rises from 21.80/21.06 to 67.59/86.31 milli-native. Its public-sum counterpart reduces that direct penalty to 43.97/50.89.
- KP13 benefits more from public summation. Its factor is 13, and the 0.05 arm improves from 20.31/31.20 milli-native in row mean to 11.92/15.21 with public sums. Earlier 512-fit BPV checkpoints independently clear the micro-unit gate.
- Leduc's 0.01 row-mean arm reduces typed RMSE to 0.059/0.047 but raises direct exploitability to 775.65/747.03 mBB/hand. Equal PV with public sums gives the best eight-fit direct scores, 288.66/235.23. The two-ply exact-suffix correction can worsen these policies, and learned suffix values generally worsen them further. The archived full-run controls use a different fitting horizon from this screen.
- LD6's public-sum factor is 34.11. Equal PV with public sums gives the best direct scores, 173.41/178.66 milli-native, with typed RMSE 0.411/0.394. Equal PV with row-mean KL gives typed RMSE 0.288/0.281 and direct scores 257.81/253.54.

The archive-prefix replay differed from the historical teacher-input exploitability by 0.0000040–0.00304 in native scoring units. The endpoint and search tables identify replayed checkpoints, while the archived training rows retain the historical numbers. The large end-to-end search penalties can arise from weak frozen suffix policies, moving public ranges and finite prefix updates. Teacher-context value RMSE alone cannot distinguish these effects. Exact-suffix action-value checks validate the implementation at the source profile.

The LD6 mean equal-PV public-trunk policy/value cosine is approximately −0.95 and −0.99 at the endpoint. Yet its direct policies improve over BPV on both seeds at this budget. Gradient conflict is a diagnostic observable and the sign alone is an unreliable ranking rule. The game comparisons change type count, depth, observation count and target distribution together. The early seven-subset pilot already shows objective competition on KP3. It does not isolate a causal gate failure from sharing. These are matched short-horizon losses and strategic measurements.

At 64 rounds, LD6 equal PV with public sums and exact suffix values reaches 62.09/69.55 milli-native. Its learned counterpart reaches 358.74/234.00. The best two-seed learned LD6 result in this screen is 137.31/140.47 from the public-sum 0.01 arm. All four poker/LD6 cutoff adapters match the source-profile active Q rows exactly in the recorded float64 checks.

The archived endpoint files contain inference weights and checkpoint metadata. The training command with `--save` also emits both Adam states for continuation. Public-sum matrix checkpoints alias their identical row-mean checkpoints.

## Mia completion

Mia's best two-seed direct result at the matched budget is the 0.05 row-mean arm at 17.48/17.86 mBB/hand, compared with 45.56/45.54 for the archived BPV reference. Entry-value MAE decreases to 7.02/6.52 mBB. The equal-PV row-mean models collapse to public and strategic centered rank zero, with activations clipped entirely to 0 or 1. Public-sum 0.05 shows a similar collapse. The 0.01 public-sum arm reaches 10.74/19.07 mBB/hand in direct play.

The 112 correction rows cover all newly fitted endpoints and both boundary modes, with the archived mean-BPV rows retained separately. No jointly trained learned boundary crossed 1 mBB/hand. The independent archival scalar boundary reaches 0.0235/0.0255 at 1,024 rounds under the same frozen policy. No common passing direct-play configuration was identified. Mia #97 and Phase B/E were left at their prior checkpoints.
