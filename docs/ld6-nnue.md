# Three-headed NegamixNNUE on LD6

The belief–value–policy NegamixNNUE is applied to perfect-recall six-sided Liar Die (LD6). It uses the factorized belief input decided for games with independent private chance. Everything else is unchanged: trunk width, persistent Adam, the equal loss weights and the 128-step fitting recipe.

Exploitability is exact, in LD6 native payoff units (win/loss = ±1), and always measured in the original, unperturbed game. "worst32" is the worst value over the last 32 fits. The three belief contexts are:
- **teacher-conditioned:** the exact snapshot beliefs, which requires the exhaustive scaffolding;
- **own-strategy:** the exact posterior of the network's own deployed policy;
- **learned:** the belief head.

## Belief representation

- **Private types:** each player's type is its complete own-roll tuple: 6, 36 or 216 types per public state. A new roll extends the roller's types, so child type k descends from parent type k // 6.
- **Chance compatibility** factorizes exactly, so the joint public belief is the product B = b0 ⊗ b1.
- **Network input:** the strategic layer reads [h, r0, r1] (`--belief-input factors`). The dense joint is reconstructible from C and the factors in every game; Leduc and Kuhn keep it as the frozen reference inductive bias.
- **Belief loss:** the exact decomposition KL(B_t ‖ B_p) = KL(b0_t ‖ b0_p) + KL(b1_t ‖ b1_p), summed. Training stores only the [N, 2, T] factors, so no T² tensor exists in training. The joint is formed lazily for diagnostics only.
- **Parity:** dense versus factorized loss and gradients agree to 1e-10 relative on the loss and 1e-8 on every parameter gradient (`test_ld6_nnue`). This holds at random initialization, on trained Leduc weights and on the trained LD6 phase E checkpoint.

**Cost per fit** (128 steps):

| Representation | Fit time | Inference | Peak RSS | Parameters |
| --- | --- | --- | --- | --- |
| Factorized | 4.2 s | 9 ms | 711 MB | 342,784 |
| Factor input + dense joint loss | 50.9 s | 53 ms | 1,011 MB | 342,784 |
| Dense joint input + dense joint loss | 68.2 s | 79 ms | 1,170 MB | 3,328,768 |

About 680 MB of every peak is the LD6 game itself.

## Untrembled baseline (controls)

| Run | Fits | Teacher-conditioned | Own-strategy | Learned | Exact teacher |
| --- | --- | --- | --- | --- | --- |
| Phase A (frozen Q1 teacher), seed 0 | 512 | 3.2e-5 | 3.4e-5 | 3.3e-5 | 9.9e-7 |
| Phase A, seed 42 | 512 | 3.2e-5 | **4.9e-3** | 3.2e-5 | 9.9e-7 |
| Phase D (from random), seed 0 | 1,024 | 1.1e-5 | **2.1e-3** | 1.0e-5 | 4.6e-9 |
| Phase D, seed 42 | 1,024 | 9.1e-6 | **2.4e-3** | 8.3e-6 | 2.8e-9 |

Teacher-conditioned and learned-belief play converge to about 1e-5. The autonomous own-strategy context fails on three of the four runs.

## Off-path mechanism (`results/ld6-nnue/offpath`, `results/ld6-nnue/mechanism`)

The failure sits at one public state in every failing run: **obs 2**. It is reached when seat 0 opens with a claim of 1 and seat 1 accepts. Obs 2 carries 99% or more of the own-strategy exploitability:
- phase A seed 42: 4.83e-3 of 4.86e-3;
- phase D seed 0: 2.08e-3 of 2.09e-3;
- phase D seed 42: 2.37e-3 of 2.38e-3.

The tool is `training/nnue_mechanism.py`. It follows the deviating seat back to its own decision and maps types through the prefix map. It reproduces the earlier Leduc obs-50 analysis exactly.

| Link | Phase A s42 | Phase D s0 | Phase D s42 |
| --- | --- | --- | --- |
| Target probability of the deviation (opening claim 1) | 1.8e-13 – 1.5e-5 | 1.1e-11 – 1.8e-10 | 1.9e-11 – 1.7e-10 |
| Head leakage on it | 5e-7 – 7e-5 | 2.9e-7 – 1.6e-5 | 2.7e-7 – 1.5e-5 |
| Deviator log-reach error at obs 2 | 14.8 nats | 11.6 nats | 12.8 nats |
| Posterior shift (TV) | 0.34 | 0.37 | 0.48 |
| Responder's policy shift (max row TV) | 0.16 | 0.07 | 0.13 |
| Deterrence margin, target → own (current-policy continuation) | −0.035 → −0.056 | −0.015 → −0.005 | −0.016 → −0.001 |

- **Similar errors, different outcome.** Phase A seed 0, trained on the same frozen teacher as seed 42, also has 10–11 nat log-reach errors at other states. Yet no state there contributes more than 5.5e-7.
- **Limitation of the margin column.** The margin assumes both players continue with their current policies after the deviation, not the deviator's best response. In LD6 the deviator decides again after the deviation, so this measure understates the gain. The 99% substitution gain is the direct evidence that the deviation is exploited.

**Conclusion.** The LD6 own-strategy failure has the Leduc mechanism:
1. head leakage onto actions the target plays with vanishing probability;
2. large log-reach errors;
3. an off-path posterior shift;
4. a responder shift that a deviation exploits.

LD6's joint belief factorizes exactly, so **card-removal correlations are not necessary for this pathology**.

## Remedies at matched measured cost (phase A, frozen teacher, 512 fits)

The remedies were calibrated on LD6's own frozen teacher, not transferred from Leduc (`results/ld6-nnue/calibration.txt`):
- **Uniform ε = 2.28e-4:** 6 claim actions × the head's 90th-percentile leakage on near-zero target actions (3.8e-5), the leakage-dominance rule used in Leduc. Its cost is **1.33e-4**.
- **Quantal τ = 0.0692:** the 90th-percentile action disadvantage (0.3185) receives 1% of the tremble mass, the rule that gave τ = 0.1 in Leduc. At the same cost, 1.33e-4, this needs ε = 1.69e-3 (7.4× uniform). Its smallest action probability is 1.1e-13.
- **Configuration:** the quantal runs use the Leduc reference configuration 4: log space, policy KL, self-evaluated action values. No relative-logit term was used.

| Run | Teacher-conditioned | Own-strategy | Learned | worst32 own / learned | Head without perturbation, own / learned |
| --- | --- | --- | --- | --- | --- |
| Uniform, seed 0 | 1.75e-4 | 1.76e-4 | 1.76e-4 | 1.84e-4 / 1.83e-4 | 4.7e-5 / 4.6e-5 |
| Uniform, seed 42 | 1.61e-4 | 1.61e-4 | 1.61e-4 | 1.66e-4 / 1.66e-4 | 3.1e-5 / 3.1e-5 |
| Quantal, seed 0 | 1.45e-4 | 1.46e-4 | 1.45e-4 | 1.48e-4 / 1.46e-4 | 4.2e-5 / 4.2e-5 |
| Quantal, seed 42 | 1.70e-4 | 1.72e-4 | 1.73e-4 | 1.74e-4 / 1.74e-4 | 4.4e-5 / 4.3e-5 |

The 1.33e-4 intrinsic cost is the floor of the perturbed numbers.

**Both remedies remove the own-strategy failure** on both seeds. At obs 2:

| | Untrembled A s42 | Uniform s0 / s42 | Quantal s0 / s42 |
| --- | --- | --- | --- |
| Log-reach error | 14.8 nats | 1.1 / 1.0 nats | 13.1 / 12.5 nats |
| Posterior shift (TV) | 0.34 | 0.20 / 0.17 | **0.065 / 0.066** |
| Response shift (TV) | 0.16 | 0.06 / 0.03 | **0.021 / 0.016** |
| Margin, own | — | −0.036 / −0.035 | −0.037 / −0.037 |
| Largest single off-path state | 4.8e-3 | 3.9e-7 / 2.0e-7 | 7.6e-7 / 2.5e-6 |

- **The Leduc #66 finding reproduces in LD6.** Under quantal perturbation the log-reach errors stay large (12–13 nats: the logit tremble gives the dominated opening claim almost no mass). Yet the posterior and response shifts are three times smaller than under the uniform tremble, which shrinks the reach error itself to about 1 nat.
- **Interpretation.** Quantal perturbation makes the off-path beliefs strategically benign rather than numerically accurate, consistent with the deterrence-margin interpretation.
- **Not claimed:** convergence of the untrembled game.

## Milestone: phase E passed (perturbed LD6 game)

Phase E: the playing network's policy head supplies PDCFR+'s proposals, with current-iterate targets. Runs start from random initialization and use the phase A perturbation parameters unchanged. There are 1,024 fits (17,408 rounds) on seeds 0 and 42:
- quantal, the reference;
- uniform, the control.

The gate is the existing protocol: the worst value over the last 32 fits, in all three contexts, in the original game (`results/ld6-nnue/milestones/phaseE.json`).

| Run | Teacher-conditioned | Own-strategy | Learned | Perturbation floor | Exact current iterate | Head without perturbation, own / learned |
| --- | --- | --- | --- | --- | --- | --- |
| Quantal, seed 0 | 2.72e-4 | **1.92e-4** | 1.91e-4 | 2.60e-4 | 5.3e-7 | 1.4e-5 / 1.4e-5 |
| Quantal, seed 42 | 2.63e-4 | **1.81e-4** | 1.80e-4 | 2.51e-4 | 7.9e-7 | 3.0e-5 / 3.1e-5 |
| Uniform, seed 0 | 1.44e-4 | **1.44e-4** | 1.47e-4 | 1.36e-4 | 3.8e-7 | 8.4e-6 / 1.1e-5 |
| Uniform, seed 42 | 1.46e-4 | **1.46e-4** | 1.45e-4 | 1.36e-4 | 5.2e-7 | 1.2e-5 / 1.0e-5 |

The perturbation floor is the exploitability of the perturbed exact average, and is the cost of the perturbation itself.

- **The own-strategy context holds on both seeds under both perturbations.** Seed 42's transient own-strategy gap, about 2.5e-3 around fit 500, closed in both runs. The uniform runs end within 1e-5 of their floor.
- **Quantal autonomous play ends about 30% below its teacher-conditioned play,** and also below the snapshot's floor. The difference comes from the action-value source alone. The own and learned contexts build the quantal component from the network's self-evaluated action values. Their oracle-action-value variants (`deployed_*_oracleQ`, reported only) give 2.67e-4 and 2.61e-4 (seeds 0 and 42), equal to the teacher-conditioned value to two digits.
- **The quantal cost did not stay matched.** τ and ε were matched to uniform at 1.33e-4 on the frozen Q1 teacher. At the equilibrium phase E converges to, the same quantal parameters cost 2.5–2.6e-4, while the uniform cost is unchanged at 1.36e-4. A logit perturbation's cost depends on the action-value gaps of the equilibrium it perturbs. Matched cost is therefore a property of one strategy, not of the parameters. Here the uniform control ends lower in absolute exploitability. Comparing the two remedies on cost alone would require recalibrating at the phase E equilibrium. That was not done: it would be a sweep.

**Obs 2 in the final checkpoints** (`results/ld6-nnue/offpath`, `results/ld6-nnue/mechanism`, `*-E*`):

| | Quantal s0 / s42 | Uniform s0 / s42 |
| --- | --- | --- |
| Target probability of the opening claim 1 | exactly 0 for all 6 types | exactly 0 for all 6 types |
| Head leakage on it | 3e-8 – 1.7e-5 | 1.5e-8 – 1.8e-5 |
| Log-reach error | 9.3 / 10.6 nats | 0.29 / 0.38 nats |
| Posterior shift (TV) | **0.020 / 0.014** | 0.042 / 0.058 |
| Response shift (TV) | **0.007 / 0.006** | 0.011 / 0.049 |
| Margin, target → own (current-policy continuation) | −0.031 → −0.036 / −0.031 → −0.035 | −0.032 → −0.032 / −0.033 → −0.030 |
| Types losing deterrence | 0 / 6 | 0 / 6 |
| Substitution gain at obs 2 | 0 | 0 |
| Largest single off-path state, own / learned | 6.3e-7 / 1.4e-7; 1.3e-6 / 3.9e-7 | 3.3e-12 / 2.3e-6; 3.7e-8 / 1.2e-7 |

- **Same pattern as phase A.** The quantal perturbation leaves 9–11 nat log-reach errors at obs 2, yet gives the smallest posterior and response shifts. The uniform tremble keeps the reach error under 0.4 nats.
- **Deterrence holds.** Every type of the deviator keeps a negative deviation margin of at least 0.03 in both contexts, and no state contributes more than 2.3e-6.

**Scope and limits (not claimed):**
- **Not unperturbed convergence.** The result is convergence in the perturbed game. The perturbation-free heads sit at 1–3e-5, but they were never trained or gated as deployed policies.
- **Deployment is not yet autonomous.** It still depends on an exhaustive evaluator, for the self-evaluated quantal action values. The own-strategy context additionally uses exact posterior propagation as an evaluation context. This is the same dependency recorded for Leduc in `docs/quantal-logspace.md`.
- **The margin column** uses current-policy continuation; see the limitation in the off-path section. The direct evidence is the zero substitution gain.
- **Cost:** 7,845–7,927 s wall clock per quantal run and 5,656–5,733 s per uniform run, single-threaded with two to four jobs sharing four cores. Peak RSS is 1.38 GB.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
T=results/ld6-four-quadrant/q1-pdcfr+/1e-6.npz; O=results/ld6-nnue
for s in 0 42; do
  python training/nnue_loop.py --game ld6 --seed $s --phase A --fits 512 --belief-input factors --teacher $T --output $O/A-factors/ld6-$s
  python training/nnue_loop.py --game ld6 --seed $s --phase D --fits 1024 --belief-input factors --output $O/D-factors/ld6-$s
  python training/nnue_loop.py --game ld6 --seed $s --phase A --fits 512 --belief-input factors --teacher $T --tremble 2.28e-4 --output $O/A-uniform/ld6-$s
  python training/nnue_loop.py --game ld6 --seed $s --phase A --fits 512 --belief-input factors --teacher $T --tremble 1.6865e-3 --perturbation quantal --tau 0.0692 --logspace --output $O/A-quantal/ld6-$s
  python training/nnue_offpath.py $O/A-factors/ld6-$s/checkpoint.pt.gz --output $O/offpath/offpath-A$s.json
  python training/nnue_mechanism.py $O/A-factors/ld6-$s/checkpoint.pt.gz --offpath $O/offpath/offpath-A$s.json --output $O/mechanism/mech-A$s.json
  python training/nnue_loop.py --game ld6 --seed $s --phase E --fits 1024 --belief-input factors --tremble 1.6865e-3 --perturbation quantal --tau 0.0692 --logspace --output $O/E-quantal/ld6-$s
  python training/nnue_loop.py --game ld6 --seed $s --phase E --fits 1024 --belief-input factors --tremble 2.28e-4 --output $O/E-uniform/ld6-$s
  python training/nnue_offpath.py $O/E-quantal/ld6-$s/checkpoint.pt.gz --output $O/offpath/offpath-Eq$s.json
  python training/nnue_mechanism.py $O/E-quantal/ld6-$s/checkpoint.pt.gz --offpath $O/offpath/offpath-Eq$s.json --observations 2 --output $O/mechanism/mech-Eq$s.json
done
```

Boost Software License 1.0.
