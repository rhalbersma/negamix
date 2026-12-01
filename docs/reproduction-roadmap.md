# Search-free learning reproduction in capped Leduc

The order is DeepNash R-NaD and NeuRD, Ataraxos policy-value learning,
separate beliefs, single-step search, and then recursive Negamix search.
The first target is exact Ivey below 10 mbb/hand with a one-forward-pass
agent, with 1 mbb/hand as the stretch target. The hybrid MMD-target
archive was retained and its continuation was paused to free CPU.

## DeepNash source audit and Leduc control

Perolat et al., supplementary R-NaD, pp. 27–32 and Table 2, use
zero-sum transformed rewards, a V-trace estimator, NeuRD directly on
logits, a scalar critic, persistent Adam (betas 0 and .999, epsilon
1e-8, learning rate 5e-5), logit threshold 2, and target EMA .001.
At each outer boundary the previous target policy replaces the
reference. The first half of the next interval interpolates the previous
and new reward transformations. The original actor-critic uses three
action heads because Stratego has multiple action phases. Leduc uses
one masked head and one scalar value head. We keep the learned policy
search-free. The original competition postprocessing includes a tactical
lookahead filter, and the original late-training projection thresholds
and discretizes action probabilities.
[DeepNash paper and supplement](https://arxiv.org/pdf/2206.15378)

The exact critic adds `-0.2 log(pi(a|I)/ref(a|I))` to the acting
player and the opposite to the opponent at every action. The recursion
includes future transformed rewards and exact compatible-card chance
weights. Interpolating the **rewards** gives a linear blend of reference
log-probabilities in this exact recursion. The neural control evaluates
the target network's continuation and reach and uses the current policy's
log ratio for shaping. It uses exact conditional values in place of
trajectory V-trace and a full reach-weighted batch per update. The
500-step reference interval is a Leduc pilot choice. Original Stratego
training used 10k, 100k and 35k learner-step phases. These runs omit
late-training probability projection. The bound-8 arm explicitly
changes the published logit threshold as a diagnostic. Its tabular
update uses a 0.02 logit step and no shared neural optimizer.

Inputs encode own rank, public rank, the entire ordered public betting
sequence, seat, contributions, and public betting state. They contain
no range features. Evaluate the current policy and its running
realization-plan average against the existing LP and exact best response.
Archive the evaluated current plan and both exact Ivey plans. Neither
LP values nor league opponents enter training.

## Ataraxos source audit and Leduc controls

Sokota et al. use a clipped PPO surrogate with behavior-policy reverse
KL .1 and a separate reverse KL to a fixed rule-based exploratory policy.
The move paper's preprint uses magnet coefficient `0.05/t**0.3` and a
clipped inverse-power move learning rate with exponent 1.1. It trains
categorical values on distributional lambda returns. The move training
pass uses advantage filtering (top quartile and magnitude at least .01),
gradient clipping .267, and an EMA with new-weight fraction .001 per
data collection iteration. The separate belief model and rollouts are
later research milestones.
[Ataraxos Nature Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13626944/)
· [Ataraxos preprint, Appendix D](https://arxiv.org/html/2511.07312v1#A4)

The Leduc control uses uniform-legal magnet, exact BB advantages and
categorical terminal half-BB payoffs, with the same policy/value loss
weighting. It replaces sampled move data with its exact expected
visitation mass and makes one pass through the retained information
states. The behavior policy is frozen for that pass. The Leduc schedule
uses clock `1 + step/100` with initial Adam rate 1e-4, floor 5e-6,
and initial magnet coefficient .05. Both constant-rate and
constant-regularization controls are run independently. The categorical
value head has 33 bins for payoffs −16 through 16 half-BB.
The tabular MMD schedule is a separate controlled diagnostic. Its
clock is `1 + step/500`, initial step .25 and temperature .1, with
fixed uniform magnet. Tabular MMD and finite neural PPO optimization
take different updates.

## Reproduce

Use the pinned CPU dependencies from the prior experiments and set
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Set `NASH` to the existing
`nash_16.npz` and `OUT` to a fresh workspace directory.

```sh
python -m unittest discover -s training -p test_rnad_leduc.py
python training/rnad_leduc.py tabular --nash "$NASH" --output "$OUT/tabular" --steps 4500 --report 150
python training/rnad_leduc.py neural --nash "$NASH" --output "$OUT/neural" --steps 2400 --report 100
python training/ataraxos_leduc.py --nash "$NASH" --output "$OUT/ataraxos" --steps 200 --report 20
python training/tabular_leduc.py mmd --nash "$NASH" --output "$OUT/damped.csv" --archive "$OUT/damped-league" --iterations 3000 --report 150 --refresh 0 --damping-window 500
```

For neural PPO controls append `--constant-lr` or `--constant-alpha`.
For tabular controls omit `--damping-window` to hold both quantities fixed,
or append `--constant-step` or `--constant-magnet-weight`. For the second
NeuRD seed use `--seed 7 --steps 800`. For the tabular bound control use
`--bound 8`; to extend its archive use `--resume --steps 15000 --report 750`.
Exact runs use no sampled hands. Recorded optimizer updates, elapsed
wall time, memory and league results refer to the host and run shown.

## Completed information-state controls

The published ±2 tabular control ended at 117.59 mbb/hand exact Ivey
(152.08 averaged). The ±8 diagnostic crossed 10 at step 18,000 and
ended at 3.16 at step 22,500 (13.12 averaged). This larger bound is a
departure from the published configuration. The two small neural
controls ended at 1,023.42 (2,400 updates, seed 42) and 1,422.28
(800 updates, seed 7). These pilots do not demonstrate neural convergence.

At 3,000 tabular updates, dynamic damping produced 50.82 averaged exact
Ivey versus 98.08 holding both coefficients fixed, 84.82 holding only
the step size fixed, and 75.17 holding only the magnet weight fixed.
The damped neural PPO run ended at 1,316.83 for its current policy and
1,873.54 for its EMA after 200 data passes. Constant LR ended at 735.74
for the current policy while its EMA differed little from the damped
control. Constant magnet weight ended at 1,398.62. These are short
single-seed controls with a Leduc-specific clock.

A split-and-resumed neural run reproduced the uninterrupted actor,
target model and exact realization plans bit-for-bit. Independent
unit checks cover zero-temperature action values, transformed
trajectory payoffs, NeuRD direction and categorical-value expectations.
The exact tabular MMD controls preserve evaluated policies and Ivey
opponents. Their runner does not serialize in-progress optimizer state.
The information-state controls and legacy MMD learner are now archival.
The integrated restart is documented in [Negamix B](negamix-b-design.md).

[Complete learning curves](../results/rnad-exact/curves.svg)
· [Probability projection and CPU forward latency probes](../results/rnad-exact/policy-probes.json)

## Permanent neural self-play regression gate

Before qualifying new Negamix search work, run the generic explicit-history ladder through Matching Pennies, RPS, perturbed RPS, Kuhn and standard fixed-limit Leduc. The gate checks 100 consecutive scheduled realization-average measurements below one micro-unit for both alternating CFR+ and signed DCFR, with paired tabular and network-encoded strategic memory at seeds 0, 42 and 43. All 60 primary runs passed. Keep the current-policy readout as a separate diagnostic and retain PR #24's frozen Leduc controls. The next search milestone is generic one-ply integration without changing zero-depth deployment. [Protocol and results](generic-neural-ladder.md)

## Generic balanced root search

The generic search milestone passed direct frozen deployment, negamax, full-depth reference consistency, and root-level equilibrium preservation. Refined two-ply Kuhn repeated a one-shot advantage on converged DCFR across all three seeds. Standard Leduc showed repeatable gains on earlier current policies and seed-dependent shallow wins on converged averages. Local nested safety with changing ancestor reach remains the next architectural gate. Keep the 60-run neural regression before qualifying further search changes. [Results and search contract](generic-search-liftoff.md)

## Compositional nested search

Certified replacement now works at any information-set-closed descendant region. Children receive their entry reach and windows on their opponent entry sequences. They return collapsed sparse response maps, which compose exactly into their parents, and every cached message is versioned. All 12,152 certified configurations and 728 Nash controls kept their window invariant under independent exact evaluation. Persistent search-local regrets avoid the stall of restarted budgets. Compute amplification over continued training is shown in work units on earlier Leduc stages and converged Kuhn, but not on converged Leduc and not in wall time. [Contract, proofs, counterexamples and results](nested-composition.md)

## Pinned root-policy security

The decision objective is the root policy's security loss Δ(p) = v* − v(p). Pinning p converts the root rows to chance, so v(p) is the value of an ordinary game, checked by an independent LP oracle. Four witnesses bound Δ(p) from both sides. A relative replacement test (replace p by p′ only if u_{p′} < ℓ_p) keeps the deployed policy's *actual* loss monotone, and full-depth CFR streams carry convergence. Over 240 frozen blueprints, uniform test-time CFR made the deployed root policy worse at moderate budgets on every Leduc blueprint, while certified controllers never did. Certification lags genuine improvements in Leduc because the root decision touches about 80% of the tree. [Guarantees, fixtures and scaling results](pinned-root.md)

## Safe residual refinement

Following the decision-first roadmap (PR #45), the deployed root policy is refined around a frozen blueprint under tolerance-based certification:

* *Safety.* Complete-strategy security and pinned-root security conflict. The frozen-continuation root re-solve worsens Leduc pinned loss in 31 of 63 blueprints. Finite CFR iterates of safe-resolving gadgets violate their constraints in most subgames. Anchored, absolute and union tolerance rules bound deterioration by ε without accumulation. The union rule converges with a constant ε.
* *Repairs.* A trust-region cutting-plane search over the root rows, against the frozen continuation, removes Leduc and rare-type blunders with certificates at about 5–8e4 work. Every uncertified refinement method (CFR+, DCFR, statistics-preserving CFR, MMD) degrades strong blueprints.
* *Further results.* Tolerance slack composes as a recursive continuation allowance (no violation in 4,224 saturated samples), and per-type certification is implemented. Certification responds to ε as a threshold. Control- and risk-head traces are archived.

[Derivations, guarantees, negative results and data](residual-refinement.md)

## Learning × search scaling

Frozen NNUE checkpoints after 0–1,024 training iterations were crossed with 0–1,024 decision-time search iterations on MP, RPS, RPS*, KP-3, KP-13 and LP. Every cell holds the exact exploitability of the deployed strategy.

* *Substitution.* Search that resumes the network's own stored optimizer state substitutes for training almost iteration for iteration. Fresh full-width search ignores the network's knowledge and destroys strong blueprints unless certified. Exact per-seat certification removes every destructive transient for one best response per checkpoint.
* *Diminishing returns.* Halving a checkpoint's exploitability costs search proportional to its training.
* *Tolerance.* Practical tolerances improve 18 of 20 naturally occurring Leduc residuals, and stopping certification at the tolerance saves 85–94% of its work.
* *Allocation.* Recursive allocation loses to uniform refinement at matched work.
* *Ivey.* Fixed-target Iveys overstate defensive amplification.

[Matrices, frontiers and negative results](learning-search-matrix.md)
