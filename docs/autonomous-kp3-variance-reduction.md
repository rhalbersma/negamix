# Variance reduction for autonomous zero-search KP3 self-play

This campaign continues `docs/autonomous-kp3-selfplay.md` (the K-series). Its question: **is sampling variance the
reason the autonomous trainable-trunk learner (K3) and the Phase-E warm start (K4) fail while the frozen-trunk
learner (K2) passes?**

Status at the start (reference average, max of the last 32 scheduled checkpoints, gate < 10⁻³ native
half-NashConv, from the K-series archive): K2 0.42 / 0.46 m (pass); K3 1.05 / 12.6 m (fail); K4 8.7 / 4.7 m (fail);
ESS fraction about 6–7%; current policies noisy (4–20 × 10⁻²); cold-start learned-belief deployment 0.2–0.4.

Code: `training/autonomous_kp3_vr.py` (new module; the K-series module is unchanged), tests
`training/test_autonomous_kp3_vr.py`, report `training/report_autonomous_kp3_vr.py`. Archive:
`results/calibration/autonomous-kp3-vr/`.

## 0. Task specification (summary of the request)

1. Audit the baseline (V0): estimator, importance weights, ESS per infoset and action, realization-weighted averaging,
   optimistic predictor, projection error, belief supervision, learned-belief deployment.
2. Verify every estimator before any training: exact enumeration on frozen profiles (uniform, nonuniform,
   near-equilibrium, exploitable, rare infosets, skewed actions), deliberately wrong control variates, duplicate and
   stratified chance sampling; exact variance and covariance per infoset and action.
3. V1 chance designs: IID vs duplicate pairs (a deal and its seat swap, both games counted) vs stratified over the
   6 ordered deals; policies frozen per batch; independent action randomness.
4. V2 control variates: Q̂(a) = b(a) + 1[A=a]/q(a)·(G − b(a)) and its recursive extensive-form counterpart;
   baselines zero, running tabular, learned; tabular first; smallest NNUE output extension.
5. V3 factorial on K2 and K3, seeds 0 and 42: IID/none, dup/none, strat/none, IID/learned, dup/learned,
   strat/learned at the comparison budget of 33,554,432 games, matched games and matched wall time.
6. Optimism vs noise: temporal covariance of the sampled signal in 2ĝ_t − ĝ_{t−1}; ordinary vs optimistic Hedge on
   the most informative arms only.
7. Full-width autonomous diagnostic control (labelled, outside (0,0), never certification).
8. Certification protocol as in the K-series (seeds 0, 42; 32 consecutive checkpoints < 10⁻³; independent BR
   observer on reloaded networks) plus the variance diagnostics.
9. Decision rules (§9) and a K4 cold-vs-warm rerun with the best recipe. No KP13, no search.

The (0,0) contract of the K-series holds for every arm except the labelled full-width control: no search, no
teacher, no successor traversal, no exact action values or exact best responses in training. Permitted here:
balanced chance sampling, duplicate deals, known sampling probabilities, direct neural predictions for legal
actions (no successor traversal), learned control variates.

**References.** Online access was not used for this campaign; the references are cited from knowledge.

- [AIVAT] N. Burch, M. Schmid, M. Moravčík, D. Morrill, M. Bowling. *AIVAT: A new variance reduction technique for
  agent evaluation in imperfect information games.* AAAI 2018.
- [VR-MCCFR] M. Schmid, N. Burch, M. Lanctot, M. Moravčík, R. Kadlec, M. Bowling. *Variance reduction in Monte
  Carlo counterfactual regret minimization (VR-MCCFR) for extensive form games using baselines.* AAAI 2019.
- [MCCFR] M. Lanctot, K. Waugh, M. Zinkevich, M. Bowling. *Monte Carlo sampling for regret minimization in
  extensive games.* NeurIPS 2009.
- [ReBeL] N. Brown, A. Bakhtin, A. Lerer, Q. Gong. *Combining deep reinforcement learning and search for
  imperfect-information games.* NeurIPS 2020.
- [SoG] M. Schmid et al. *Student of Games: a unified learning algorithm for both perfect and imperfect information
  games.* Science Advances 2023.
- (related) T. Davis, M. Schmid, M. Bowling. *Low-variance and zero-variance baselines for extensive-form games.*
  ICML 2020.

**Evaluation vs policy improvement.** AIVAT reduces the variance of an *evaluation* (the expected payoff of a
fixed pair of agents) by subtracting, at chance and at the agents' own decisions, the difference between a value
estimate of the realized branch and its expectation under the known policy. It produces a lower-variance unbiased
estimate of one number. Policy improvement needs a different object: an unbiased estimate of the counterfactual
*action* values v_σ(I, a) of every legal action at every reached infoset, under the target profile σ, from
episodes sampled under q. Plugging an AIVAT-corrected *payoff* into the outcome-sampling learner would correct the
terminal number only; it neither provides values for the unsampled actions nor corrects the sampled
continuation. VR-MCCFR is the primary reference here: it applies the control variate recursively at every history
on the sampled trajectory, so each reached infoset gets a baseline-corrected value for all its actions. ReBeL and
Student of Games separate how experience is gathered (sampled, exploratory) from how strategic targets are
generated (there, by search, which is excluded here); this campaign keeps the separation but generates targets
only from sampled games.

## 1. Recursive baseline-corrected estimator (derivation)

Notation as in the K-series doc: σ target profile, q = (1−ε)σ + ε/2 played profile, π_c chance reach, h a
history on the sampled trajectory z, i the acting player at h, a* the sampled action at h.

Let b(h, a) be any function that does not depend on the current batch (it may depend on earlier batches, on the
infostate, and — for learning only — on the private deal). Define, bottom up along z (values in a fixed seat's
perspective; P0's in the code, sign-flipped for P1 at use):

    û(z) = u(z)
    û(h, a) = b(h, a) + 1[a = a*] · (û(h a*) − b(h, a*)) / q(a* | h)            (V1)
    û(h)    = Σ_a σ(a | h) û(h, a)                                               (V2)

**Lemma.** E[û(h, a) | h reached] = u_σ(h, a) and E[û(h) | h reached] = u_σ(h) for every b.

*Proof* by induction from the terminals. Given h, the only randomness at h is a* ~ q(·|h), then the subtree below
h a*. E[1[a = a*]/q(a|h) · (û(h a) − b(h, a)) | h] = q(a|h)/q(a|h) · (E[û(h a) | h a] − b(h, a)) = u_σ(h a) − b(h, a),
using the induction hypothesis at the child (a decision node; at a chance node in the subtree the same argument
with chance probabilities; KP3 has chance only at the root). So E[û(h, a)] = b + u_σ(h a) − b = u_σ(h, a), and (V2)
is linear in û(h, a) with σ known, so E[û(h)] = u_σ(h). □

The subtree value uses σ (not q) in (V2): this is the **sampled-continuation correction**. With b ≡ 0 it reduces
to û(h, a*) = u(z) Π_{later} σ/q / q(a*|h), which is exactly the ρ(>k)/q(a_k) factor of the K-series eq. E2.

**Counterfactual weighting.** The counterfactual action value is v_σ(I, a) = Σ_{h∈I} π_c(h) π^σ_{−i}(h) u_σ(h, a).
The probability that the sampled trajectory passes through h is π_c(h) π^q_i(h) π^q_{−i}(h) (chance sampled on
policy, or by any design whose per-game deal marginal equals π_c, §3). Hence

    ṽ(I, a) = Σ_{h ∈ I ∩ z} ρ_c(h) · ρ_{−i}(h) / π^q_i(h) · û_i(h, a),          (V3)
    ρ_c = π_c / q_c = 1,  ρ_{−i}(h) = π^σ_{−i}(h) / π^q_{−i}(h),

and E[ṽ(I, a)] = Σ_h π_c π^q_i π^q_{−i} · (π^σ_{−i}/π^q_{−i}) / π^q_i · u_σ(h, a) = v_σ(I, a): the
**own-reach**, **opponent-reach** and **chance** corrections. Unlike E2, (V3) gives a value to *every* legal action
at every reached infoset, and the per-infoset baseline shift of E2 (−b·x, harmless only because Hedge is
shift-invariant) disappears: (V3) is unbiased per action.

**Which b keeps it unbiased.** b may not depend on the current batch's samples. The negative control test
(`test_baseline_used_on_its_own_batch_is_biased`) sets b(h, a*) to the very corrected child value it is
subtracting from and shows the bias (> 10⁻³) by exact enumeration. In the learner, baselines are predicted before
the batch is simulated and fitted on that batch only afterwards, for use from the next batch on.

**Baselines used.**

- zero (reduces to outcome sampling without baseline);
- tabular: an infoset-action table b(I, a), exponential running mean (rate 0.25, fixed a priori) of the batch-mean
  corrected child value û(h a*) at each visited (I, a*);
- learned: the smallest NNUE output extension — a linear layer z ↦ 2·T·A on the strategic latent z (the input of the
  policy head), predicting b(I, a) for every legal action of the acting infoset directly from the infostate
  representation (no successor traversal). z is detached (the baseline never trains the trunk). After each batch,
  the layer takes a min-norm exact least-squares step that moves its prediction at the visited rows 25% of the way
  to the batch-mean corrected child values; under K3 the trunk then moves, so the prediction for the next batch
  also moves (feature drift is part of what is measured).
- (tests only) history-level b(h, a) with the deal, random/wrong baselines, and the oracle b(h, a) = u_σ(h, a).

Infoset baselines are valid history baselines (they ignore the opponent card). Because KP3's opponent card is not
part of I, even a perfect infoset baseline leaves the variance of û over the hidden card; only the history oracle
removes all action-sampling variance (tested exactly at the root, §2).

## 2. Estimator verification (before training)

`training/test_autonomous_kp3_vr.py` (all pass; output in `estimator-tests/unittest.txt`):

- **single-game exact enumeration** of all 30 episodes: E[ṽ] = v_σ to 10⁻¹² for six frozen profiles × three
  infoset baselines (zero, random large, constant wrong-sign) and a random history baseline;
- (V3) with b = 0 equals the K-series per-game contributions exactly; per-game OS contributions average to
  `os_estimate` exactly;
- **whole-batch exhaustive enumeration** of every joint sampling outcome (deals and actions) for duplicate pairs
  (B = 2), stratified (B = 6) and IID (B = 2): mean and full 24×24 covariance equal the closed forms used by the
  observer to 10⁻¹⁰; stratified with a without-replacement remainder (B = 8) checked by exact conditional moments;
  unbiasedness of (V3) holds under every design;
- oracle history baseline: the root-infoset estimate is constant given the deal;
- negative control: a baseline fitted on its own sample is biased;
- the IID sampler reproduces `simulate` bit for bit; the duplicate sampler pairs every deal with its swap; all
  three designs have uniform per-game deal marginals.

Closed forms (per-game contribution C_g, batch estimator (1/B)Σ_g C_g; m_d, V_d the conditional mean and covariance
given deal d; actions independent across games given the deals):

- IID: Cov = (E_d V_d + Cov_d m_d) / B;
- stratified (B = 6n + k, k extra deals without replacement): Cov = [(B/6)Σ_d V_d + k(6−k)/5 · Cov_d m_d] / B²;
- duplicate pairs (d, s(d)): Cov = (B/2)[E_d(V_d + V_{s(d)}) + Cov_d(m_d + m_{s(d)})] / B².

Exact batch variance (B = 4096) of the centered signal per infoset and action, for every fixture and design, is
archived in `estimator-tests/exact_variance.json`. Total centered variance (trace), relative to OS/IID:

| fixture | dup | strat | VR wrong baseline | VR oracle infoset baseline |
|---|---|---|---|---|
| uniform | 0.97 | 0.91 | 7.5 | 0.49 |
| nonuniform | 0.98 | 0.91 | 16.8 | 0.32 |
| near-equilibrium | 1.00 | 0.99 | 6.4 | 0.36 |
| exploitable | 0.99 | 0.96 | 7.3 | 0.51 |
| rare infosets | 1.00 | 0.99 | 3.5 | 0.28 |
| skewed actions | 1.00 | 1.00 | 4.1 | 0.039 |

Chance design removes only the between-deal term Cov_d m_d, which is small next to action-sampling variance
(1/q up to 100); a good action baseline removes most of the latter; a bad one multiplies variance. VR with b = 0
is identical to OS with b = 0.

## 3. Expanded scope (second brief, summarized)

The goal was widened from "certify KP3" to: find the simplest efficient, scalable, autonomous neural self-play
learner that does not enumerate all information sets. 33.5M games / about 319k optimizer steps is a comparison
budget, not an acceptable requirement. Added items: finish the running factorial keeping chance design,
estimator, projection (Adam-only vs Adam + exact head closure), update (ordinary vs optimistic) and trunk (frozen vs
trainable) separate; a causal diagnosis of Adam-only K3 (signed projection residuals, their autocorrelation, the
error along the KP3 equilibrium constraint β_K − 3α_J, intended vs realised updates, estimator variance and SNR,
optimistic-predictor noise, reference vs deployed average); current-iterate convergence (diminishing,
larger-batch, variance-adaptive steps, ordinary vs optimistic, on tabular K1 first, then transfer); a literature
review (NeuRD, VR-MCCFR, MMD, R-NaD); a contract audit (A: no search or successor evaluation; B: no enumeration
of alternative deals and no exact counterfactual action values; C: no exhaustive enumeration of information sets
for neural optimisation); an equilibrium payoff-variance diagnostic over the ten games; efficiency reporting.
Out of scope: KP13, Leduc, search, capacity minimisation, new heads, repairing learned-belief deployment (recorded
as a separate unresolved milestone).

## 4. Literature (read online for this campaign)

Web access worked for this part. NeuRD and MMD were read in full (arXiv 1906.00190, 2206.05825);
R-NaD/DeepNash and VR-MCCFR are cited from knowledge; a search for recent bandit-feedback last-iterate work
found [Zhao et al., ICML 2025](https://proceedings.mlr.press/v267/zhao25h.html) (entropy regularisation + virtual
transition, finite-time last-iterate rate ≈ k^(−1/8) under bandit feedback),
[Liu et al. 2022](https://arxiv.org/abs/2206.09495v2) (regularised dilated optimistic MD, last-iterate) and
[Lee, Kroer, Luo 2021](https://arxiv.org/pdf/2106.14326) (full-information last-iterate convergence of optimistic
EF methods).

**NeuRD** (Hennes et al., AAMAS 2020). Update θ ← θ + η ∇_θ y(s, a; θ)·(q(s, a) − v(s)) summed over actions, with
y the logits: the policy gradient "bypassing the softmax". In the tabular all-actions case it is Hedge / replicator
dynamics, and with counterfactual values it is softmax CFR with Hedge. Relation to our learner: our K3 loss
Σ_I w_I ‖ȳ_I(θ) − sg(ȳ_I + η Â_I)‖² has gradient −2 Σ_I w_I ∇_θ ȳ_I · η Â_I at the current θ, i.e. **one SGD step
on our projection loss is exactly a (visit-weighted, centered) NeuRD step**. K3 instead takes 32 Adam steps to
*solve* the projection; K2 solves it exactly in head coordinates. NeuRD does not try to realise the intended
logit step exactly: it is a stochastic-approximation update and its guarantees are in continuous time / tabular.
Published Kuhn evidence: the tabular all-actions experiments use full-width counterfactual values over the whole
game every iteration (enumeration; outside our contract B); the neural Kuhn/Leduc/Goofspiel experiments are
non-stationary (payoff negated every 0.33M iterations), use a learned Q critic, entropy regularisation of the
action values (Perolat et al. FoReL) instead of an average network, a two-layer 128-unit MLP, batch 256
trajectories, policy lr 0.002, Q lr 0.01, about 10⁶ iterations, and report NashConv of the *current* policy on a
linear axis without a sub-milli target; they demonstrate improvement over softmax PG, not certification.

**MMD** (Sokota et al., ICLR 2023). π_{t+1} = argmax_π E_π q_t − α KL(π, ρ) − (1/η) KL(π, π_t), closed form
logits ← (logits + η q + ηα log ρ)/(1 + ηα). Linear last-iterate convergence to the QRE of the regularised game with
exact feedback; Nash is approached by annealing α or by a moving magnet ρ ← ρ^{1−η̃} π^{η̃} (paper H.5: α = 1,
η = 0.1, η̃ = 0.05). Their black-box sampled Kuhn run uses η_t ∝ 1/√t and α_t ∝ 1/√t with outcome-sampled values
and updates only touched information states. Exploitability is plotted for the current iterate.

**R-NaD / DeepNash** (Perolat et al., Science 2022). Reward transformation with a regularisation policy,
NeuRD-style policy updates (with logit thresholding) to the fixed point of the regularised game, then the
regularisation policy is replaced by the fixed point; last-iterate convergence; no average network.

**VR-MCCFR** (Schmid et al. AAAI 2019) is the basis of §1; **Davis, Schmid, Bowling (ICML 2020)** show that
history-level baselines can reach zero variance (our oracle test reproduces the root-level statement).

**Conclusion of the review.** The established simplest replacement for "Adam + exact head closure" is NeuRD (one
SGD step on the same loss, sampled rows only), and the established route to last-iterate convergence without an
average network is magnetic/regularised mirror descent (MMD / R-NaD). We reproduce rather than invent: §7 tests
NeuRD on the trainable network and MMD on tabular K1.

## 5. Findings (campaign wrapped up; all numbers from `results/calibration/autonomous-kp3-vr/summary.json`)

Units: half-NashConv, milli-native (m). "Window max" = maximum over the last 32 scheduled checkpoints (every
524,288 games); gate < 1 m on seeds 0 and 42. Every run: 8192 rounds × 4096 games = 33,554,432 sampled games,
η = 1, ε = 0.02, linear realization averaging. "own" = deployed average network, own-Bayesian context, re-audited
from the reloaded compressed checkpoints with the independent compiled-tree best response (agreement with the
in-run trace ≤ 1.4e-16 on every run); "learned" = the same network in its learned-belief context. Grad-var ratio =
median (second half) of the exact centered estimator variance at the run's own frozen profiles, relative to OS/IID
at the same profiles. "first" = first game count of a sustained 32-checkpoint pass of the reference average.

### 5.1 Baseline reproduction (V0)

The runner reproduces `autonomous_kp3.run` bit for bit (K1, K2, K3; first 256 rounds compared field by field) and
the V0 arms reproduce the K-series archive exactly: K1 0.440/0.287 m, K2 0.427/0.464 m, K3 1.056/12.59 m.

V0 audit findings:

- OS estimator: unbiased (exact tests, §2); the per-infoset batch-mean baseline is a scalar baseline applied to the
  sampled action only. Its bias −b·x is action-independent and cancels in the centered Hedge step. It is not a
  per-action control variate. The K5 "value baseline" of the K-series is of this scalar kind (value head
  b(I) in E2), which is consistent with it leaving ESS and games-to-certification unchanged: a scalar baseline
  cannot remove the 1/q action-sampling variance of the *difference* between actions.
- Importance weights: p99 ≈ 100–200 (exploratory actions, 1/q up to 100, and P0's second decision); ESS fraction
  6–8% per round. ESS is a property of the sampling design and is identical with and without control variates,
  so it is not evidence for or against a CV.
- Optimistic predictor: 0 for unvisited infosets (all are visited at B = 4096).
- Projection: K2 exact (residual ≤ 1e-10); K3 Adam realises 75–98% of the intended step (below).
- Average: reference realization average and deployed neural average agree to within a few % in every arm.
- **Learned-belief deployment** sits at 0.18–0.42 native in every cold arm *by construction*: K2/K3 train no
  belief head and the average network's trunk is frozen at initialization, so its belief head is untrained. With
  the Phase E trunk (K4) learned-belief deployment is 1.05 / 0.35 m. This is a separate unresolved milestone,
  not a variance effect, and was not repaired here.

### 5.2 Chance design × estimator factorial (K2 frozen trunk, K3 Adam-only trainable trunk)

| arm | design | seed 0 ref / own / learned | seed 42 ref / own / learned | first (s0 / s42) | grad-var ratio |
|---|---|---|---|---|---|
| K2 | IID / none (V0) | 0.425 / 0.427 / 203 | 0.457 / 0.464 / 203 | 4.72M / 3.67M | 1.00 |
| K2 | dup / none | 0.325 / 0.326 / 213 | 0.612 / 0.607 / 183 | 4.72M / 8.91M | 1.00 |
| K2 | strat / none | 0.476 / 0.467 / 202 | 0.470 / 0.488 / 188 | 2.62M / 5.77M | 0.99 |
| K2 | IID / learned CV | 0.294 / 0.296 / 203 | 0.494 / 0.491 / 203 | 4.72M / 8.91M | 0.41–0.44 |
| K2 | dup / learned CV | 0.411 / 0.414 / 210 | 0.761 / 0.748 / 182 | 4.72M / 8.91M | 0.38–0.53 |
| K2 | strat / learned CV | 0.401 / 0.397 / 205 | 0.548 / 0.541 / 187 | 3.15M / 5.77M | 0.46–0.49 |
| K3 | IID / none (V0) | 1.05 / 1.06 / 228 | 12.6 / 12.6 / 421 | — | 1.00 |
| K3 | dup / none | 19.1 / 18.3 / 377 | 1.30 / 1.31 / 230 | — | 1.00 |
| K3 | strat / none | 5.34 / 5.34 / 235 | 2.59 / 2.60 / 230 | — | 1.00 |
| K3 | IID / learned CV | 8.37 / 8.38 / 212 | 4.77 / 4.81 / 193 | — | 0.46–0.51 |
| K3 | dup / learned CV | 12.5 / 12.6 / 211 | 2.72 / 2.70 / 211 | — | 0.37–0.50 |
| K3 | strat / learned CV | 5.91 / 5.86 / 206 | 4.89 / 4.89 / 186 | — | 0.46–0.53 |

(learned column in m; 200 m = 0.2 native.) Matched wall time: K2 arms take 192–259 s of training, K3 arms
817–894 s; the CV adds about 20% to K2 and < 5% to K3 wall time; the window maxima at the shortest arm's wall time
(in `summary.json`, `at_matched_wall`) do not change any ranking.

- **Chance design** removes only the between-deal term of the variance: exact ratios 0.97–1.00 (dup) and
  0.91–1.00 (strat) on frozen fixtures and 0.99–1.00 at the learned profiles. Duplicate pairs do not reduce every
  local variance (several infosets get slightly *higher* variance, see `estimator-tests/exact_variance.json`). In
  training the chance design changes neither certification nor the K3 failure; differences between designs are
  within seed-to-seed spread.
- **Learned action-baseline CV** (recursive estimator, V3) halves the gradient variance in training (0.37–0.53)
  and raises SNR accordingly; the baseline's RMSE against exact infoset-action values is 0.04–0.05. K2 certifies
  with or without it; it does not shorten games to certification consistently.
- **Variance reduction alone does not rescue Adam-only K3.** All 12 K3 cells fail on both seeds; the CV arms
  (4.8–12.6 m) are not better than the no-CV arms (1.05–19.1 m).

### 5.3 Bias vs noise in Adam-only K3 (causal diagnosis)

1. **Full-width control (labelled diagnostic, outside (0,0); exact counterfactual values of the current self-play
   profile, no sampling, no teacher):** K2 0.0128 / 0.0138 m (current iterate converges to 1e-10 or below); K3
   Adam-only **1.80 / 3.99 m, fails**; K3 Adam + exact head closure 0.0128 m (seed 0). Removing *all* sampling
   noise does not fix Adam-only K3, so its failure is systematic optimisation error, not sampling variance.
2. **Signed projection residuals** (realised − intended centered logit step, second half of the run): Adam realises
   75–98% of the intended step (`realised_over_intended` 0.75–1.10); per-infoset residual |bias| up to 0.010–0.022
   logits per round, i.e. 0.6–2.3 residual standard deviations (bias/sd max) — a persistent signed component, not
   zero-mean noise. With closure the residual is ≤ 1e-10.
3. **Along the KP3 equilibrium constraint c = β_K − 3α_J**, the projection residual is strongly autocorrelated in
   the sampled arms (lag-1 up to 0.86 for IID/none and dup/none; 0.24–0.43 with the CV) and in the full-width
   plain control (0.99). Its cumulative drift over the second half ranges from |Σ| = 0.02 to 26 (probability units, first order),
   compared with a per-round sampling-noise sd of 0.005–0.014 in the same direction. The intended step along c is
   0.012–0.04 per round, so the residual is 10–30% of the signal along exactly the weakly restored equilibrium
   direction.
4. **Interaction.** The CV halves the sampling-noise component along c (constraint-noise sd 0.009 vs 0.013–0.014 for
   IID/dup) but leaves the residual bias and its autocorrelation in place; the failures with and without CV are of
   the same size. The evidence therefore attributes the K3 failure mainly to optimisation bias (Adam
   under-/over-shooting the intended logit step, correlated over time), with sampling noise a secondary factor
   that neither causes nor cures it.

### 5.4 Optimism vs noise

The optimistic predictor's noise behaves as under independence: Var(2e_t − e_{t−1}) / Var(e_t) = 4.93–5.05 and
lag-1 autocorrelation of the sampled noise |ρ| ≤ 0.02 in every sampled arm, with per-round signal drift ≈ 0.001
against noise sd ≈ 0.02 (OS) or 0.008 (CV). So the predictor carries 5× noise and almost no predictive signal at
this batch size. Nevertheless ordinary (plain) Hedge is much worse on K2: reference average 10.4 / 5.4 m
(IID/none) and 7.1 / 6.1 m (IID/CV) vs 0.43 / 0.46 m optimistic, and the plain current iterate cycles (0.40–0.41
native). In the full-width K1 control plain Hedge also cycles (current 0.33) while optimistic Hedge converges to
1e-14. Optimism is kept; its benefit is the cycle damping, not noise reduction.

### 5.5 K4 rerun with the best recipe

Decision rules (§0, item 9): duplication alone did not help; the learned CV reduces variance but does not change
certification; **full-width K3 also fails**, so the rule "prioritise projection / gradient interference / feature
drift" fired — consistent with the K-series finding that the exact head closure certifies K3/K4. The best recipe
is therefore IID + learned CV + Adam + exact head closure (the closure is the operative factor; the CV is
optional). With it:

| arm | seed 0 ref / own / learned | seed 42 ref / own / learned | first (s0 / s42) |
|---|---|---|---|
| K3 cold, closure + CV | 0.307 / 0.306 / 206 | 0.427 / 0.424 / 203 | 3.67M / 8.91M |
| K4 Phase-E warm, closure + CV | 0.459 / 0.454 / 1.05 | 0.368 / 0.344 / 0.348 | 4.19M / 3.67M |

Both cold and warm certify on the own-Bayesian deployed average; the warm start's learned-belief deployment passes
on seed 42 and narrowly misses on seed 0 (1.05 m). The warm start does not shorten games to certification: the
Phase E current policy is not maintained, and the current iterate sits at 38–50 m like every other arm.

### 5.6 Preliminary current-iterate observations (tabular K1; handed off, not concluded)

Before the scope change some tabular K1 runs were made (`k1cur/`): with exact full-width signals optimistic Hedge
at η = 1 converges in the last iterate (1e-14) while η = 0.1 and η/√(1+t/64) have not converged within 8192
rounds (74 / 29 m); with samples, η/√(1+t/64), AdaGrad-style per-infoset steps, and 16× larger batches at the same
games do not lower the 15–20 m current-iterate floor; 4× more games per round (B = 16384, over budget) lowers it to
≈ 10 m; MMD with a magnet reset every 512 rounds (α = 0.05) gives the lowest sampled current (5.6–6.7 m median) but
its average does not certify. Two NeuRD pilots (one SGD step on our projection loss, seed 1, 2048 rounds, lr 0.01
and 0.1) diverged (163–228 m). These are inputs for the follow-up agent, not conclusions.

### 5.7 Equilibrium self-play payoff variance (ten games)

`training/equilibrium_payoff_variance.py`, test `training/test_equilibrium_payoff_variance.py`, results
`results/calibration/equilibrium-payoff-variance/`. LP-selected profiles (seat-0 security LP primal + seat-1 plan
from the same LP's reply variables; Mia: per-entry local LPs), exact terminal-probability propagation (Mia:
backward moment propagation over the reduced entries). ΣP = 1 to 2e-16 and E[u] = LP value to ≤ 5e-16 in every
game. ε = 1.645 σ/√61,320,000 is a statistical reference only; equilibrium self-play variance need not equal
best-response variance.

| game | units | LP value | σ | ε milli-native | ε mBB |
|---|---|---|---|---|---|
| MP | native | 0 | 1.0000 | 0.210 | — |
| RPS | native | 0 | 0.8165 | 0.172 | — |
| RPS* | native | 0.5 | 0.2673 | 0.056 | — |
| KP3 | native (chips) | −0.055556 | 1.1772 | 0.247 | — |
| KP13 | native (chips) | −0.064103 | 1.5050 | 0.316 | — |
| LP3 | BB (= 2 chips) | −0.042803 | 1.7481 | 0.734 | 0.367 |
| LP13 | BB (= 2 chips) | −0.046337 | 1.3669 | 0.574 | 0.287 |
| LD4 | native | 0.0625 | 0.9980 | 0.210 | — |
| LD6 | native | 0.366667 | 0.9304 | 0.195 | — |
| Mia | cash (1 BB = 0.5 cash) | 0.222450 | 0.5645 | 0.119 | 0.237 |

### 5.8 Not run, and why

- Stopped by the scope change (owned by a separate agent on a new branch): the transfer of current-iterate
  recipes to K3, NeuRD on seeds 0/42 (only two seed-1 pilots ran; the lr = 1 pilot was never launched), MMD on the
  network, K1 B = 65536 at 8192 rounds, and the scalable sampled-infoset projection for contract C.
- Ordinary-vs-optimistic Hedge on K3 sampled arms: only the full-width K3 plain control ran (7.1 m, fails); the
  K2 comparison was judged sufficient before the scope change.
- History-level (deal-aware) learned baselines in training: tested in estimators only.
- Projection-residual logs exist only for runs launched after the logging change (all K3 except IID/none seed 0,
  all K4/closure runs and the plain-Hedge arms); the earlier runs are reported without them.
- Contract C audit: the exact head closure solves over all 12 acting rows of the public chart (satisfies A and B,
  violates C). In KP3 at B = 4096 every infoset is visited in every batch, so "sampled infosets only" is
  indistinguishable from "all infosets"; a C-compliant learner cannot be discriminated on this game at this batch
  size.
- Failed tagged launches (argument-parsing error, no training) were relaunched with fixed arguments; their empty
  logs were removed.

## 6. Reproduction

`results/calibration/autonomous-kp3-vr/queue.sh <jobs file>` with the `jobs_*.txt` lists (nice 19, single
thread, machine-wide cap of 4). Every run resumes from `<label>.state.pt.gz` (learner, optimizer, predictor,
baselines, RNG, observer accumulators, per-round logs). `<label>.signals.npz` holds the per-round sampled and
exact centered signals, baselines, acting profiles, and intended and realised logit steps;
`<label>.estimators.json.gz` the exact per-checkpoint estimator moments of every design; checkpoints are
gzip-compressed (average-network policy head plus frozen-trunk hash; current head; the full current network every
8th checkpoint). `python training/report_autonomous_kp3_vr.py results/calibration/autonomous-kp3-vr --audit`
regenerates `summary.json`, `summary.md` and `convergence.png`.
