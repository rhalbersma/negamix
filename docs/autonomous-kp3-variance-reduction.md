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
