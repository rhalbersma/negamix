# RL liftoff, implicit graph semantics and the path to Stratego

Research decision record — 2026-12-01. Boost Software License 1.0.
Companion to [#45](https://github.com/rhalbersma/negamix/pull/45) and [#54](https://github.com/rhalbersma/negamix/pull/54). Documentation only; independent of the experimental branches.

## 1. Objective and status

Negamix aims at AlphaZero/Student of Games-style learning with Stockfish-style implicit selective depth-first search, incremental NNUE and predictive DCFR+. Search should improve decisions at test time and provide improved learning targets. Perfect-information instances should reduce to negamax/alpha-beta where appropriate. No sampled determinizations are intended in the principal search algorithm.

Distinguish qualitative RL liftoff (iterative improvement from random initialization without Nash labels), quantitative precision (accurate deployed policies), and search-enhanced RL liftoff (search improves the network, learning improves subsequent unsearched policies, and better networks improve subsequent search). The first has credible evidence across MP, RPS, RPS*, KP-3, KP-13 and Leduc. The sustained Leduc 1 mBB/hand gate is still open. Sub-micro-BB accuracy is a stress test, not a prerequisite for spatial experiments. The latest local-search results provide preliminary evidence for the third milestone, not yet at competitive accuracy or matched compute.

## 2. Two complementary learning tracks

### Codex: recurrent optimizer memory (#53, #55, #56)

Analytic projection is a numerical reference, not evidence of generalization. Small Gaussian initialization avoids the clipping saturation of positive uniform initialization. K=17 strategic updates per fit and annealed Adam improve gradient learning.

In #55 all 24 codec pairs passed exact-update checks. Late Leduc accumulated regret norms exceeded 17-update corrections by factors 33,353 and 63,135. Square-root memory coordinates helped but repeated projection damaged both strategic trajectories and realization averaging. Residual-relative Adam improved selected cases, not micro-BB precision.

In #56 the original range-conditioned W64 loop with parallel heads passed five smaller games, but Leduc missed the gate. Exact regret storage gave a detached average of 0.117 mBB while its neural deployed average was 117 mBB. Exact/exact memory with a neural current policy gave 0.156 mBB stored average versus 18.25 mBB neural readout. Frozen fitting reached 0.289 mBB at training ranges but 7.35 mBB at deployment ranges; fitting both contexts briefly reached 0.763 mBB, ending at 1.10 mBB. These distinguish storage, readout and distribution-shift errors.

The subsequent public-history-only model (agent progress report) removes range inputs and auxiliary losses. Exact reaches and beliefs are computed outside the network. All five smaller games passed both seeds. Leduc progress in mBB/hand:

| Strategic rounds | Adam steps per fit | Deployed seed 0 | Deployed seed 42 | Detached seed 0 | Detached seed 42 |
|---:|---:|---:|---:|---:|---:|
| 2176 | 128 | 10.91 | 6.69 | <1 | <1 |
| 4352 | 128 | 10.37 | 5.77 | .364 | .334 |
| 4352 | 256 continuation | 2.243 | 2.045 | .108 | .143 |
| 6528 | 256 continuation | 3.20 | 1.52 | <.07 sustained | <.07 sustained |

8704-round continuations were reported started; no result asserted. Removing ranges and auxiliary losses together is not an isolated causal ablation. Detached observers are diagnostics only. Do not equate exact averaging of neural policies with a deployable network.

### Claude: solution distillation (#57)

Temporary exact predictive DCFR+ teachers start from the unsearched W64 blueprint, using reconstructed warm regrets and elapsed-work weight W. Realization-weighted replay accumulates teacher strategies; Adam learns solutions, not historical solver state. No exact Nash supervision or persistent teacher regret table. All six games bootstrap. The Leduc floor is approximately 1.4–1.6 mBB across K=16–256, two seeds and 512–1024 rounds, versus a reported tabular control around .22 mBB in the cited comparison. Individual teachers are substantially weaker than the accumulated student.

Elapsed work is the best tested warm-start weight; fixed or capped weights and tested fractions are worse. Replay-buffer averaging is more robust than seeding each teacher average with the student. Extra Adam polishing and mass/square-root/uniform row weighting did not remove the floor. Reported target TV is about 4e-5, worst row about 8e-4. Injecting perturbations of 1e-4 and 1e-3 into a tabular control reproduces floors of .77 and 3.5 mBB. This supports an error amplification mechanism, not a proof of exhausted capacity.

Locally, where the warm-start map F is differentiable, Rhat = W F(sigma + epsilon) implies delta R approximately W DF(sigma) epsilon. Small W forgets progress; large W can amplify imitation errors. Support changes require separate analysis; this is not a global linear theorem.

### Claude: local-search RL (#58), interim update

Matched W128 runs at K=64, 512 rounds yield 1.52 and 1.62 mBB against W64's 1.52 and 1.53. Width alone did not lower the floor. Early imitation errors around .002 at both widths remain in accumulated targets. Do not launch a broad width sweep.

The new pipeline uses exact public beliefs, temporary predictive DCFR+ in CFR-D form, W64 range-conditioned continuation values and a range-independent blueprint trained on search-average policies. ReBeL-style episode sampling and safe test-time evaluation are used. Zero-reach hands require deviation values rather than arbitrary continuation values; fixing this reduced KP-3 exact-leaf agent exploitability from .15 to .027. Seven tests reported passing.

Interim one-seed Leduc results, 4096 episodes, round-depth leaves, native reported payoff units:

| Teacher T | Blueprint (initial 1.17) | Searched | Value-network error |
|---:|---:|---:|---:|
| 16 | .070 | .069 | ~.05 |
| 64 | .038 | .028 | ~.05 |

Search, blueprint and searched-agent improvement are observed, but accuracy remains far above global distillation. Exact-leaf controls reportedly give searched exploitability around .03 at T=64 and 256, for current-iterate and average-leaf variants. The truncated first-round solver shows roughly 1/sqrt(T) convergence in the tested window (.018 at T=16, about .01 at T=64); CFR+, DCFR+ and PDCFR+ are similar there. Abrupt changes in best-response leaf values are a plausible explanation for losing predictive acceleration, not an established general rate theorem. A projected order of 10^4 iterations to beat the global floor is an extrapolation, not a measured requirement or fundamental ceiling.

Next: finish interrupted exact-leaf T=256/1024 controls, compare depth 1/2/round and T at matched cost on two seeds, test ReBeL-style blueprint warm start (weight 15 and seeded average). Separate local solver residual, global deployment exploitability, leaf approximation error and safety-bound slack. Include full-depth exact control, and examine whether changing leaf active faces explain the slowdown. Do not attribute exact-leaf failure to network capacity or belief estimation. Preserve rigorous boundary semantics; do not smooth away strategic risk without a valid certificate. Compare against the no-search blueprint and global distillation. Do not presume deeper search must help at fixed cost.

Sources: [#55](https://github.com/rhalbersma/negamix/pull/55), [#56](https://github.com/rhalbersma/negamix/pull/56), [#57](https://github.com/rhalbersma/negamix/pull/57), [#58](https://github.com/rhalbersma/negamix/pull/58). Public-only #56 continuation and #58 interim numerical details are agent progress reports, not independently reproduced here.

## 3. Identity versus strategic context

A range is a measure over private states, not an information-set label. At public history h, private type i identifies an information set I(h,i) in poker. Global CFR regret R_t(I,a), predicted policy and realization-average numerator S_t(I,a) are properties of the information set at a given optimizer version. Ranges determine their increments, not their addresses.

For compatible types i,j with chance/observation factor C_h:

    B_h(i,j) = C_h(i,j) r_1(i) r_2(j) / Z_h.

This assumes the public/private decomposition and likelihood factorization are valid. Keep absolute reach scales for counterfactual weighting; normalized beliefs alone need not suffice. At zero reach define explicit fallback semantics. An acting player's action multiplies its realization range by its type-conditioned action likelihood; public revelation updates compatibility/chance factors. Deployment is strategic, not uniform chance unless explicitly made a control.

Global CFR memories and a fixed global blueprint must be invariant under arbitrary changes of externally supplied ranges at the same information set and optimizer version. Local search solutions, values and CFVs can legitimately depend on those ranges and boundary commitments. Local solver memories must be scoped to that context. Do not confuse these two meanings of policy.

Poker beliefs can be computed exactly and cheaply. Learned belief prediction is not required for initial Leduc liftoff. For arbitrary local resolving contexts, train on varying exact beliefs at the same public history. Preserve reach normalization and test held-out range distributions, including rare types. Avoid using actual opponent hidden cards as input.

## 4. Implicit graph and NNUE property maps

Hash the identity, pass the context, learn the properties.

- A physical key identifies an omniscient simulator state; never expose hidden opponent identities to playing heads.
- A public key identifies the public observation state, including history required by game semantics.
- An information-set key adds the player's private information and relevant private recall.

Use incremental Zobrist-style keys and make/unmake. Hashes are cache identifiers, not neural input features; handle collisions appropriately. Repetition and adjudication matter even in perfect-information games. Same board does not imply same information set. A perfect-recall graph may retain extensive history; board-only merging is an abstraction requiring justification.

Conceptual C++ interfaces:

    auto public_key = game.public_key();
    auto info_key   = game.infoset_key(player);
    auto features   = nnue.accumulate(game.information_state(player));
    auto blueprint  = nnue.blueprint(features);
    auto child_reach = propagate(reach, blueprint, action, observation);
    auto result = search.solve(game, reach, boundary, budget);

Evaluate continuation features at the corresponding child state, not the parent. For poker the public trunk can output a small vector of type-indexed rows. For full Stratego evaluate one structured private assignment as input; never allocate a head with one row per deployment. Local solving may require multiple private contexts, not just the actual hero type.

The implicit graph defines legal transitions. Forward messages carry reach, belief and budgets; backward messages carry CFVs, values and risk certificates; local strategic updates refine policies and memory. Preserve alternating predictive DCFR+ semantics, realization weights and chance factors. NNUE supplies approximate property maps, not a replacement for the strategic update operator.

Topology and a versioned global blueprint can be cached across ranges. Local CFVs and certified solutions require compatible solving context (ranges, boundary commitments, depth and other relevant state). An incompatible entry may still help as a warm start or ordering hint, never as an unjustified cutoff. This is the Stockfish TT analogy.

An implicit graph avoids materializing topology but does not automatically make equilibrium computation on cyclic imperfect-information games finite-dimensional or tractable. Belief functions may be continuous, and perfect recall limits transposition merging.

## 5. Learning architecture and next milestones

The four playing heads remain belief, value, CFV and policy. Parallel readouts from shared features are the working default, not a proven optimal design. Explicit belief-output conditioning is not mandatory; local predictions must still have sufficient belief context. A global blueprint and optional global optimizer-memory heads must not receive live range inputs. Range-dependent heads can receive ranges after the shared public feature path. Training memory and playing inference need not share every layer or optimization schedule.

ReBeL and Student of Games motivate learning search-improved solutions with temporary solver state. DeepNash uses regularized policy learning, not CFR-memory emulation. Deep (Predictive) Discounted CFR is a more relevant precedent for bootstrapped strategic memory, but our deterministic NNUE recurrence is not a reproduction of that algorithm.

References: [ReBeL](https://arxiv.org/abs/2007.13544), [DeepNash](https://arxiv.org/abs/2206.15378), [Student of Games](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/), [Deep (Predictive) Discounted CFR](https://arxiv.org/abs/2511.08174).

Claude: complete #58 controls described above. Codex: finish #56 public-only continuations; if detached improves while deployed stalls, prioritize readout precision rather than more strategic work. Keep exact storage diagnostic, not hidden training infrastructure. Compare both pipelines at charged strategic work, fit work, wall time and memory, with identical payoff conventions. Preserve checkpoint/observer isolation. No new MMD, broad width sweeps, approximate beliefs or elaborate selective controls until core learning and search behavior is understood.

The later goal remains learned allocation: suspense predicts which computation is worthwhile; surprise measures the resulting correction; root-risk reduction per cost determines priority. Retain safe fallback and distinguish predictions from proofs (#45, #54).

## 6. Spatial benchmark ladder

Use one parameterized Stratego environment with nested armies:

| Piece | 4 | 6 | Barrage 8 | Duel 10 |
|---|---:|---:|---:|---:|
| Flag | 1 | 1 | 1 | 1 |
| Spy | 1 | 1 | 1 | 1 |
| Scout | 1 | 1 | 2 | 2 |
| Marshal | 1 | 1 | 1 | 1 |
| Bomb | 0 | 1 | 1 | 2 |
| Miner | 0 | 1 | 1 | 2 |
| General | 0 | 0 | 1 | 1 |
| Fixed-square permutations | 24 | 720 | 20160 | 453600 |

The general is equivalent to an intermediate conventional rank (e.g. sergeant) in these reduced armies. Four pieces already introduce asymmetric combat and long-range scouting; six adds immobile bombs and specialist removal; eight adds a conventional rank and duplicate scouts; ten adds redundancy and corner bomb-enclosed flags. Board ladder: 4x4 no lakes; 6x6 central 2x2 lake; 8x8 two 2x1 lakes; 10x10 two 2x2 lakes. Exact lake orientation, deployment zones for cross-variants, repetition/adjudication rules and horizon are to be specified before implementation. Do not assume official variants match every experimental cross-combination.

First spatial test: 4x4, one full back rank per side, 24 private deployments per player, 576 joint initial deployments. Strategic setup is a choice, not a chance event. Exact beliefs are cheap, but the history tree can still be large. Explore bounded-horizon sequence-form LP as a reference and implicit graph methods as the research target. Enumerate actual states before making tractability claims. Vector-valued continuation functions over beliefs and cyclic solving are open mathematical questions, not established retrograde algorithms.

## 7. Full Stratego generalization

Private states become structured assignments of ranks to persistent piece tokens. Standard army deployment multiplicities imply 40!/(2! 3! (4!)^3 5! 8! 6!) possible fixed-square assignments per player, about 1.4e33. Individual labels are cheap; the distribution over labels is not.

Replace explicit range arrays by a structured distribution with legal count constraints, revealed identities and movement restrictions:

    r(x) proportional to 1_legal(x) exp(sum_i h_i(x_i) + sum_ij J_ij(x_i,x_j) + ...).

Compare marginal/first-order constrained models, pairwise and higher interactions, and autoregressive distributions. Marginals alone lose strategic correlations; hard multiplicity constraints already induce dependencies. Raw dense coefficient counts for 40 tokens and 12 types are 480, 112320 and 17072640 at orders 1, 2 and 3, before reduction. Inference cost, not just parameter count, matters. Autoregressive private placement policies can factor the initial strategic setup into successive legal rank choices without revealing intermediate placements.

Use exact distributions on small armies; compare structured approximations against exact controls on intermediate armies. Enumerate all compatible local rank revelations rather than sampling complete deployments in principal search. When both combat ranks are hidden, joint revelation outcomes may be needed. Exact local revelation enumeration does not make full belief updating exact: opponent action likelihoods can depend on entire private deployments and require structured integration. Approximate inference errors must be measured and not silently treated as safety certificates.

The same graph concepts should support different belief backends, incremental features, legal observations, make/unmake and bounded caches. Full Stratego remains a later milestone, not an immediate implementation assignment.

## 8. Decision log

- Preserve the 1 mBB sustained Leduc gate as a metric, not an indefinite veto on research.
- Keep the two learning tracks distinct; no hidden exact memory or equilibrium labels in principal neural experiments.
- Prioritize exact-leaf search dynamics in #58 before interpreting neural errors.
- Preserve information-state identity independently of ranges and solving context.
- Do not claim arbitrary history merging, exact scalable beliefs, or safe selective search from this design alone.
- No direct pushes to main; documentation and experiments remain separate PRs.
