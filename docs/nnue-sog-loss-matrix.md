# Student of Games loss audit and NNUE matrix

## Published specification

The Student of Games supplement, “Network Architecture and Optimization” (page 38 of the arXiv pagination), writes the loss as `w_v Huber(v, v_target) + w_p Σ_i KL(π_i, π_target_i)`, with a sum over information states within the public-state example. The printed KL argument order leaves the divergence convention implicit. The main text, “Training Process”, specifies cross entropy with respect to the target policy. Together these support teacher-to-student KL, `Σ_a t(a) [log t(a) − log p(a)]`, which differs from teacher cross entropy by a constant and gives the same parameter gradients. The target policy is the GT-CFR output at the root of searches along self-play. It includes every information state within that public state.

Table S2 gives policy and value coefficients respectively of `(1, .25)` for Chess, `(1, .5)` for Go, `(.05, 1)` for Scotland Yard, and `(.01, 1)` for heads-up no-limit poker. Table S2 gives no Leduc-specific loss coefficients. Table S1 specifies explicit belief features where needed, and the CVPN output contains policy and values. The HUNL training regime also changes optimizer and schedule relative to other games.

The supplement’s “Value Functions for Subgames” defines each type's value as the sum of continuation payoffs weighted by opponent realization reach and chance. It excludes own reach. The search section explicitly divides by opponent reach to obtain conditional-like action values for **PUCT**. The training section describes finite-solver counterfactual values at query roots and separately TD(1) outcomes on the main line. Equation and pseudocode do not prescribe an additional reach-weighted averaging of the policy KL. Values in this study use frozen or moving Negamix teacher snapshots and the established Phase A–E target choices. Data generation, query sampling and continuation teacher semantics remain separate from this loss comparison.

Legal actions are the domain of the information-state policy. We apply the existing pre-softmax legal mask and count all valid acting information-state rows, including zero own reach. The paper describes softmax temperature for expansion priors and does not specify the training padding mask or handling of all-masked tensors. Neither the Huber transition threshold, the reduction over typed CFV outputs, nor the reduction across public-state examples is specified by the displayed objective and Table S2. Table S1 normalizes a poker commitment **input feature** by stack. The paper states the poker blinds and stack sizes, with no explicit conversion from game payoffs to units entering Huber for this benchmark ladder.

[Student of Games and supplement](https://arxiv.org/pdf/2112.03178).

## Experimental contract

Negamix retains teacher-to-student KL averaged over supervised acting rows, Huber on conditional type values averaged over supervised slots, and mean belief KL over defined public states. The published-style arm averages the **sum** of policy row KL within each public example and trains on the absolute counterfactual value defined by the game adapter. Each predicted conditional value is multiplied by the exact opponent-and-chance mass for its slot, and the target receives the same conversion. This preserves the network and works even when own reach is zero. Slots with undefined conditional values use the existing mask. Absolute masses come from exact strategic data, including for approximate range inputs. These experiments therefore isolate the supervised objective and do not test replacement of exact strategic reaches.

Both formulations use the existing game-adapter utility normalization and an explicit Huber threshold of 1 in the chosen target's units. Both average Huber over valid slots in a full-public batch. These are operational choices where the supplement leaves details open. In the quadratic regime the CFV loss gives a type with counterfactual mass `m` a conditional-residual gradient proportional to `m²`. Low CFV error can coexist with poor conditional prediction at rare states. The policy multiplier from switching reductions is valid policy rows divided by public examples, which varies by game. These are distinct changes. `sum-only` and `cfv-only` provide the corresponding one-factor controls.

Coefficients are in **B/P/V** order. The four main tuples are `(0,1,0)`, `(1,1,1)`, `(1,.01,1)`, and `(1,10,1)`. The published HUNL head coefficients use the exact-range control `(0,.01,1)`. A paired arm with those same coefficients allows learned-range consumption in D/E. Zero explicit belief supervision can still yield indirect gradients through the belief head in these phases. For exact-range controls, D keeps exact teacher ranges in fitting and tests exact own-strategy Bayesian deployment. E uses an untrembled exact own-strategy proposal. Network and Adam stay fixed, with no global gradient rescaling in the main study. Reported weighted and raw gradients expose realized objective scale. Adam's moments largely cancel a uniform loss multiplier when epsilon is negligible. The cancellation is not exact at fixed epsilon.

The separate Leduc uniform-tremble pilot uses seven weight tuples and a fixed initialization-time scale calibration based on the equal-weight trunk gradient. Its normalization, perturbation and depth in Phase A differ from the main quantal-log matrix.

## Protocol and interpretation

The matrix runs all six arms, two formulations and seeds 0 and 42 in order through A–E on each of seven games. Every arm starts at the same Gaussian weights for its seed. A uses the first micro-unit tabular average checkpoint. At B, independent tabular play starts from the established cold strategic state. The playing network and both of its Adam moment accumulators carry forward. C starts the separate public-only proposal network, D changes the belief input to the playing network except in the exact-range controls, and E takes the untrembled proposal from the playing network. C and D retain the same proposal optimizer across their boundary. B is an independent tabular teacher. C and D depend on the separate proposal net and retain its optimizer. The playing network feeds back into the strategic trajectory in E. A–D targets use the realization average and E targets use the post-batch current policy. The 17-round PDCFR+ batch, 128-step sparse recipe, `ε = 2.324e−4` quantal perturbation, and `τ = .1` log-domain recipe follow the established Leduc quantal control. LD6 retains factorized strategic-layer inputs. Mia remains gated by G2 and is absent from the matrix.

The first pass uses one fitting batch at each phase. It records transition behavior and exact full-policy evaluation at equal work. A phase transition changes either teacher, input, proposal or target, so the five points do not measure a stationary asymptotic rate. A separate four-fit Phase A control holds equal B/P/V and crosses both reductions and value target units. In the matrix games, exact and learned ranges coincide because chance compatibility permits only one deal. The belief loss is consequently degenerate. The waiting seat's observation has no defined value target in the matrix adapter.

Scores are half-NashConv from exhaustive best responses. Leduc reports mBB/hand and other games report milli-native payoff units. Typed prediction errors use adapter units, typically terminal utilities divided by maximum absolute terminal payoff. Low absolute CFV errors at low reaches do not imply small strategic errors. The three deployment contexts stay separate. The exact-range controls also derive their own quantal perturbation reference under exact ranges. In other arms the usual quantal diagnostic uses the untrembled learned-range strategy as its own action-value reference.

The Leduc off-path report independently recomputes both best-response values and checks agreement with archived scores. It ranks the lowest own-reach decile by the improvement possible when a player deviates at a row and optimizes its own downstream decisions. The raw CF and mass-divided gain distinguish a rare profitable deviation from a numerical improvement at negligible opponent reach.

## Reproduction

From a checkout with the frozen teacher files included:

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 0 42; do
    python training/nnue_sog_matrix.py --root . --output work/loss-matrix --seed "$seed"
    python training/nnue_sog_matrix.py --root . --output work/loss-ablation --seed "$seed" \
        --formulation negamix sum-only cfv-only sog --arm equal --fits 4 --through A
done
python training/report_nnue_sog_matrix.py work/loss-matrix work/loss-report --ablation work/loss-ablation
python -m unittest discover -s training -p 'test_nnue_sog_loss.py'
```

Files in each run include configuration, JSON diagnostics, and one atomic resumable checkpoint per fit. The checkpoint preserves the network, both optimizer moments, strategic state and clocks. Resume with the same command and the same output directory. Restore a packed archive with `python training/pack_nnue_checkpoints.py restore work/loss-matrix ARCHIVE` before resuming from the packed format. For a fresh, deeper run, choose a new output directory and set `--fits`. Each deeper run must keep the same phase horizon across matched arms.

Search evaluation with S8 remains downstream. All checkpoints keep the architecture and separate learned policy and value heads. An S8 comparison should freeze search and replace proposal and value heads independently, carry exact public range inputs for the SoG PV control, and evaluate deployed exploitability plus work. This matrix contains direct-play results and head errors.

### Interpretation of absolute reach

The CVPN directly emits CFVs. Our same-architecture control emits conditional values and reconstructs CFVs using the exact mass. Multiplying an opponent's reach by a common scalar leaves the normalized range input and conditional targets unchanged. It multiplies the absolute CFV by that scalar. A direct absolute-CFV head given only normalized ranges would therefore need a reach convention or additional scale information to distinguish those cases. The present comparison measures the effect of the loss in consistent coordinates with that scale supplied externally.

The earlier 1,024-fit Leduc quantal result is a separate convergence reference. It starts Phase E from random weights and tests a sustained gate in the perturbed deployment. The five-point matrix changes phases after one fit and has a stationary teacher warm-up. It preserves comparable per-fit work, with a different end-to-end trajectory.

[Historical quantal-log convergence and negative results](quantal-logspace.md).

## First-pass findings

- All three matrix games give equivalent recorded strategic scores within 3e−17 native units under the two loss formulations for each matched seed and coefficient tuple. There is one acting row per public example, opponent-and-chance mass is one, and belief gradients vanish. Perturbed RPS remains a useful policy test because its equilibrium is nonuniform.
- KP3 and KP13 show material head interactions. On KP13 equal BPV, the public-trunk belief/policy gradient cosine goes from −0.22/−0.31 to +0.30/+0.29 in A when switching formulations. In E both formulations give strongly negative alignment. The SoG-style fit lowers Phase A deployment exploitability on both seeds, while legacy fits finish E at 14.8/16.1 milli-native versus 20.9/18.2 with SoG-style losses. The observed preference depends on phase.
- Leduc equal BPV finishes E at 422/373 mBB/hand with the SoG-style loss versus 522/541 with legacy losses. Conditional value RMSE rises from 0.245/0.239 to 0.387/0.391, and absolute CFV RMSE falls from about 0.012/0.012 to 0.008/0.008. The policy and value conclusions differ even at matched fit count. Belief/policy gradient cosines become more negative in this comparison. Their signs alone do not order strategic quality.
- The highest-policy legacy arm has the lowest worst-seed Leduc deployment error at this short horizon, 367/397 mBB/hand. None of the Leduc recipes clears 1 mBB/hand. The longer historical equal-weight result remains the relevant sustained reference.
- In the separate 32-fit uniform-tremble pilot, equal BPV gives 62.3/58.0 mBB/hand with learned ranges. Policy-only fitting gives 78.2/87.6 in the unsupervised learned-range diagnostic and 66.0/60.0 with exact own-strategy Bayesian ranges. Lower policy weight harms direct deployment at matched Adam work. At weight 0.01 with full belief and value supervision, the own-strategy score is 615/587 mBB/hand. The pilot has separate normalization and perturbation settings.

Seed order is 0, 42. The raw traces contain every configuration and all three deployment contexts. The matrix uses one fit per phase. Sustained convergence, value performance during search and an overall best weighting remain open.

LD6 equal BPV improved from 392/424 to 311/338 milli-native in E. The SoG PV exact-range control reached 279/274, with 279/275 for its learned-range counterpart. The short-run score gives limited evidence about learning a belief representation. The distinction between no explicit belief loss and no gradient through the belief head matters in these D/E arms.

Mean Leduc belief/policy cosine along A through E was +0.11, −0.56, −0.84, −0.86, −0.82 with legacy equal BPV, and −0.01, −0.77, −0.86, −0.89, −0.89 with SoG-style equal BPV. At the SoG-style 0.01 policy coefficient, the same sequence was +0.17, +0.21, −0.09, −0.19, −0.17, with higher E exploitability on both seeds. On LD6, the mean E cosine ranges from −0.65 in SoG-style equal BPV to +0.28 for its high-policy arm. This separates objective weighting, sign of gradient alignment, and actual exploitability.

The Phase A frozen baseline quantal cost matters for the smaller-game gates. Under the chosen perturbation, the frozen RPS*, KP3 and KP13 teachers score approximately 0.0252, 0.0278 and 0.0113 milli-native, respectively, compared with about 0.0009 milli-native before perturbation. These values measure the perturbation costs on the frozen strategies.

[Data, plots, and phase checkpoint packs](../results/nnue-sog-loss/).

### Isolating reduction and value targets in Phase A

After four equal-weight fits, Leduc's exact own-range exploitability is 578/529 mBB/hand with row-mean conditional loss, 494/433 with public summation alone, 573/539 with CFV supervision alone, and 482/433 with both changes. Public summation explains most of the early direct-policy improvement in this controlled Phase A comparison. CFV supervision cuts the fit-context CFV RMSE from 0.0108/0.0116 to 0.0077/0.0078 with row-mean policy loss, while worsening conditional RMSE from 0.233/0.231 to 0.369/0.373. The absolute CFV loss and direct playing strength respond to different changes.

The same reduction alone raises KP13 exploitability from 21.9/24.4 to 33.4/28.5 milli-native at four fits. KP3 benefits from CFV-only (39.0/37.9 versus 49.1/47.6 in the legacy fit), and combining CFV and summed KL loses much of that gain. These controls are evidence against carrying the same nominal coefficients from one game to the next without checking the output dimensions and measured gradients.

Terms for zero-weight heads remain available in the diagnostic trace. In policy-only runs, value readouts are untrained controls. In exact-range PV runs, the learned-range deployment column is a diagnostic of an unsupervised input path.

### Phase E comparison

The table chooses the smallest worse-seed exploitability among the tested arms at the screening horizon. Values are mBB/hand for Leduc and milli-native for the other games. Exact-range arms use the own-strategy column, and learned-range arms use the learned deployment column. Rounded values can conceal ties.

| Game | Best short-horizon arm | Seed 0 | Seed 42 |
| --- | --- | ---: | ---: |
| MP | High-policy BPV, tied loss formulations | 0.00145 | 0.00140 |
| RPS | Equal BPV, tied loss formulations | 0.000358 | 0.000145 |
| RPS* | Policy only, tied loss formulations | 0.0241 | 0.0263 |
| KP3 | Legacy equal BPV | 28.27 | 30.53 |
| KP13 | Legacy equal BPV | 14.80 | 16.13 |
| Leduc | Legacy high-policy BPV | 367.35 | 396.74 |
| LD6 | SoG-style PV, learned ranges | 278.76 | 274.69 |

For every comparison, the main table retains the two seed trajectories, plus all configuration scores and diagnosed errors. The choice of loss and range path interacts with depth, private-type count, and the target policy distribution in this ladder. These games change those quantities together.

LD6 has a similar split. Summation alone improves direct own-range exploitability from 456/482 to 354/370 milli-native. CFV-only training reaches 420/455 and improves CFV RMSE from 0.0083/0.0085 to 0.0078/0.0080, but its conditional RMSE rises from 0.556/0.527 to 0.927/0.923. Combining both changes reaches 355/380. Across Leduc and LD6, the clearest early gain in direct play comes from changing policy reduction. Evaluation as a search boundary remains a separate test of the CFV objective.
