# Autonomous zero-search self-play in three-card Kuhn poker

This milestone continues the matrix-game milestone (#151). Here the learner faces sequential decisions, hidden
private cards and chance. It works under the strict (0,0) contract:

- **No search.** Playing and training are zero-ply: there is no search, no teacher, no evaluation of hypothetical
  successors and no exact action-value targets.
- **Learning uses sampled trajectories only.** No alternative actions or private deals are enumerated during
  learning. Every learning signal is a function of sampled self-play trajectories.
- **The simulator only runs the rules and samples chance.**
- **Exact best responses are observers.** Their results are never read by a learner.
- **Privileged information.** The deal revealed after an episode is used only for learning: importance ratios of
  the opponent's sampled actions, value labels (realized returns) and belief labels (sampled deals). Inputs to the
  acting policy are the public state and the network's own range or belief representation.

Code:

- `training/autonomous_kp3.py`: simulator, estimator, learners, runner.
- `training/test_autonomous_kp3.py`: unbiasedness by exact enumeration (tests only), simulator law, observers.
- `training/report_autonomous_kp3.py`: independent audit of reloaded checkpoints, diagnostics, plots.

Results are archived in `results/calibration/autonomous-kp3/`.

## 1. Game and notation

KP3 has three cards and a deal of two distinct cards. Each of the 6 deals has probability 1/6. The ante is 1 and
the bet is 1. There are four public decision states:

| obs | public state | player to act | actions |
|---|---|---|---|
| 0 | opening | P0 | check, bet |
| 1 | P0 checked | P1 | check, bet |
| 2 | P0 bet | P1 | fold, call |
| 3 | P0 checked, P1 bet | P0 | fold, call |

An information set is I = (obs, own card), so there are 12. The game value for P0 is −1/18. Exploitability is
reported as half-NashConv in native chips, written ½(BR₀ + BR₁). The gate is 1 milli-native, i.e. 10⁻³.

Notation:

- σ is the learner's current (target) behaviour profile.
- q is the played profile, q = (1−ε)σ + ε/2, with ε = 0.02.
- z is a terminal history and h a history. For a player i:
  - π_i(h) is own reach;
  - π_{−i}(h) is the opponent's reach;
  - π_c(h) is chance reach.

The counterfactual action value of player i at I is

v_σ(I, a) = Σ_{h∈I} π_c(h) π^σ_{−i}(h) Σ_z π^σ(z | h a) u_i(z).   (E1)

## 2. Outcome-sampling counterfactual estimator

Each episode samples a deal on-policy, so q_c = π_c, and then samples actions from q for both seats. The episode
probability of z through (h, a) is

q(z) = π_c(h) · π^q_i(h) · π^q_{−i}(h) · q(a | I) · q(z | h a).

For every decision k on the sampled trajectory, by player i at I_k with sampled action a_k, the learner adds

ĝ(I_k, a_k) += ρ_{−i}(<k) · ρ(>k) · (u_i − b(I_k)) / ( π^q_i(<k) · q(a_k | I_k) ) / B,   (E2)

where:

- ρ_{−i}(<k) = Π σ/q over the opponent's earlier decisions. This is the **opponent-reach correction**: the sampled
  history arrived through q, while the target is σ.
- ρ(>k) = Π σ/q over all later decisions of both seats. This is the **sampled-continuation correction**: the value
  of (h, a) must be the σ-continuation value, not the q-continuation value.
- π^q_i(<k) is the product of the player's own played probabilities on its earlier decisions. This is the
  **own-reach correction**: counterfactual values exclude the player's own reach, but the sampling distribution
  includes it.
- The ratio π_c / q_c for chance equals one, because chance is sampled on-policy. This is the **chance
  correction**.
- 1/q(a_k | I_k) is the action-sampling correction.

Unbiasedness:

E_q[ĝ(I, a)] = Σ_{h∈I} π_c π^q_i π^q_{−i} q(a|I) Σ_z q(z|ha) · [π^σ_{−i}/π^q_{−i}] [π^σ(z|ha)/q(z|ha)] (u_i − b) / (π^q_i q(a|I))
             = v_σ(I, a) − b(I) x(I),   x(I) = Σ_{h∈I} π_c(h) π^σ_{−i}(h).   (E3)

The baseline term is the same for every action at I. Hedge is invariant to adding a per-infoset constant, so any
baseline that is independent of the current batch leaves the update unbiased. The unit test enumerates every
episode exactly, which is permitted only in tests. On frozen non-equilibrium fixtures it verifies:

- E[ĝ] = v_σ to 10⁻¹⁴ with b = 0;
- the baseline shift is exactly −b·x;
- the same holds with zero-probability target actions.

The learner uses two baselines:

- K1–K4 use the previous batch's mean realized return at I. This comes from samples and is independent of the
  current batch.
- In K5 the value head serves as the baseline (§6).

**Sampling vs underlying policy.** Regret is defined for the unperturbed current policy σ, so the average converges
toward an equilibrium of KP3 rather than of the ε-perturbed game. The 2% exploration only defines q. The ratios σ/q
lie in [0, 1/(1−ε)], so the opponent and continuation corrections are bounded. The variance comes from two
sources:

- 1/q(a) on exploratory actions, which reaches 1/(ε/2) = 100 when σ(a) ≈ 0;
- 1/π^q_i on P0's second decision.

The archived traces record weight_mean, weight_max and the effective-sample-size fraction
(Σw)²/(N Σw²) per round.

## 3. Optimistic Hedge with irregular visits

At every infoset, every round, the learner computes θ_I ← θ_I + η (2 ĝ_t(I) − ĝ_{t−1}(I)), with ĝ centered over
actions and σ = softmax(θ). The predictor is the previous round's estimate.

An infoset that receives no sample in a round gets the unbiased estimate 0, and that 0 becomes the next round's
prediction. A "last nonzero" predictor would bias rarely visited infosets, because the prediction would be
correlated with past visit events, so it is not used.

With B = 4096 every infoset is visited in essentially every round; the traces record visit_min. KP3 is small enough
that irregular visits are not the binding difficulty. The derivation keeps the estimate at zero when an infoset is
unvisited so that the step stays unbiased at any visit rate.

The step size is η = 1, chosen on pilot seed 1 among {0.4, 1, 2} over the full 8192-round budget:

| η | pilot seed 1, final-window max of the average |
|---|---|
| 0.4 | 2.06e-3 (fail) |
| 1 | 4.5e-4 (pass) |
| 2 | 1.8e-3 (fail; sustained from 4.2M games, then broke) |

The certification seeds 0 and 42 were not used for tuning.

## 4. Realization-weighted averaging

The behavioural average is the sequence-form average

x̄(I, a) = Σ_t λ_t π^{σ_t}_i(I) σ_t(I, a) / Σ_t λ_t π^{σ_t}_i(I),

with linear weights λ_t = t to suppress the start-up transient. An arithmetic mean of behaviour probabilities is
not a valid average strategy in an extensive-form game, so it is not used.

Three objects are kept separate:

1. **The current actor σ_t.** This is the policy that generates experience.
2. **The reference realization average.** The observer computes it from the exact σ_t sequence. It is never read
   by the learner and is reported as reference_average.
3. **The deployed average.** This is what is certified:
   - In K1 it is the tabular sequence-form accumulator, which uses the learner's own table to compute its own
     reach.
   - In the network arms it is a separate average-policy NNUE that learns from samples only. For each visited
     infoset the sampled weight is

     ω(I) = (1/B) Σ_visits π^σ_i(I) / ( π^q_i(I) π^q_{−i}(h) ),   with E[ω(I)] = π^σ_i(I)/3   (A2)

     (tested by exact enumeration). The cumulative mass M(I) = Σ λω is a 12-number per-infoset normalizer; it is
     not a policy. It gives the running-average target x ← x + (λω/M)(σ_t − x) on the network's own acting row.
     The average network's policy head is fitted to this target by exact weighted least squares. Its trunk is
     frozen at the initial weights: cold initialization in K3/K5, the Phase E weights in K4. The certified object
     is this network, evaluated from its own reloaded state dict.

**Own-context fixed point.** A network's acting policy reads range factors computed from its own policy at earlier
public levels. A head update therefore also shifts the inputs at later levels. Fitting once at the old ranges left
a systematic drift. In the pilot the average network deployed at 1.1e-2 while the reference realization average
was at 1.3e-3.

The projection is now re-solved three times at the post-update own ranges. After that, deployed and reference
averages agree to within about 5%.

The reported intended-vs-actual discrepancy is measured at the policy that will actually act next round, i.e.
with post-update own ranges.

## 5. Neural learners

All network arms use the NegamixNNUE (FP64, 256/64, 44,888 parameters) and the KP3 public chart of the
calibration programme. That chart has the same features, compatibility and type masks as the Phase E checkpoint.
The acting policy is the policy head in the **own** context: level by level, with the own-reach range factors of
the network's own policy as inputs.

- **K2: frozen trunk, policy head.** The intended step is computed by the learner's own estimator from the network's
  current logits: target logits = logits + η(2ĝ_t − ĝ_{t−1}). The update solves exactly for the change in the
  policy-head weights and bias that best reproduces the intended centered logit change at the acting rows. It is
  a weighted least-squares problem with min-norm solution, weighted by sampled visit frequency, followed by the
  fixed-point passes of §4. No tabular policy exists: the only policy state is the network. The predictor state ĝ_{t−1} is 12×2 numbers,
  which is the predictor of the optimistic step.
- **K3: trainable NNUE.** The same intended step and loss: visit-weighted squared error of centered logits. It is
  minimized by Adam (lr 3·10⁻³, 32 steps per round) over all parameters. This is an OMD step in the dual (logit)
  space followed by a neural projection. The policy-gradient alternative, ∇ of Σ ĝ·σ_θ, has the same first-order
  direction. It does not control the step's size per infoset, so it was not used. The values lr = 3·10⁻³ and 32
  steps were chosen on pilot seed 1 against (3e-3, 16) and (1e-2, 8), by projection error and average tracking.
- **K4: cold vs warm start.** This is K3 with the trunk and heads initialized either from seeded random weights
  (cold, same as K3) or from the certified Phase E playing network of the same seed (warm). The teacher is
  disconnected: only the network weights are loaded. The optimizer, predictor, baselines, average network and
  normalizers are reset. The algorithm, exploration and budget are identical.
- **K5: heads added incrementally.** Starting from K3 (policy only), the arms add:
  - **+value.** The value head regresses the realized return of the owner at each visited (obs, card), a sampled
    label. It replaces the batch-mean baseline as the estimator baseline b(I), using the prediction before the
    current batch's update, so the estimator stays unbiased (E3).
  - **+belief.** The belief head's joint output (the factors of the learned ranges through the compatibility) is
    trained by the log-likelihood of the sampled deal at each visited public state. The sampled private labels
    never enter the acting policy. The belief head only enters the evaluation in the learned-belief context.

## 6. Evaluation and certification

Every 128 rounds (524,288 games) the observer records the following.

- **Current policy.** In the network arms it is recorded in three contexts:
  - own-Bayesian: ranges from the network's own policy;
  - learned-belief: the belief head;
  - teacher-conditioned: Bayes ranges of the closed-form α = 1/6 equilibrium. This context is diagnostic only.
- **Deployed average.** The same three contexts.
- **Reference realization average.**
- **Learner statistics:** importance weights, ESS, projection errors, realization-weighted KL, and work counters
  (forward and backward passes, optimizer updates, wall time).

**Certification** requires half-NashConv < 10⁻³ at 32 consecutive scheduled checkpoints. It is applied to the
deployed average network or table, on seeds 0 and 42. The report:

1. reloads every archived checkpoint of the final 32-checkpoint window from disk;
2. rebuilds the deployed policies;
3. recomputes exploitability with an independent best-response implementation, the compiled generic tree of
   `generic_neural_tree.best_responses`;
4. compares the result with the in-run trace.

The report also gives value-head error against exact conditional values and belief-head total variation against
the exact Bayes posterior. Both are exact-observer quantities.

The budget is 8192 rounds × 4096 games = 33,554,432 sampled games per run, as a comparison budget. No claims are
made beyond it.

## 7. Results

See `results/calibration/autonomous-kp3/README.md`.
