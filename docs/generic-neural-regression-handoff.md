# Codex handoff: generic neural self-play regression gate

License: Boost Software License 1.0.

## Priority

Stop depth-limited search research until the zero-lookahead neural self-play foundation is verified on MP, RPS, perturbed RPS (RPS*), Kuhn poker (KP), standard fixed-limit Leduc (LP). Use one generic strategic update implementation; game adapters supply rules, chance, information sets, payoffs and feature encodings. No poker-specific optimizer, equilibrium-support oracle or persistent tabular strategic memory in neural arms.

## References and evidence

- PR #21 (separate branch docs/research-constitution): VISION.md, THEORY.md, RESEARCH.md, ROADMAP.md, STATUS.md, AGENTS.md. Read them for architectural intent.
- PR #23: supervised exact feature interpolation in standard Leduc.
- PR #24: width-128 full-row-rank random-feature neural CFR+ with exact least squares; three seeds passed 100 consecutive average checkpoints below 1 micro-BB/hand, current policies did not. See docs/standard-neural-cfr.md and training/standard_neural_cfr.py.
- PR #25: unsafe search negative control.
- PR #26: safe recursive resolving reference, not the intended general Negamix kernel.
- Existing fixtures and controls: training/matrix_ladder.py, training/perturbed_rps_spectrum.py, training/kuhn_ladder.py, training/standard_leduc_spectral.py, training/tabular_leduc.py, training/strategic_acceleration.py.
- Chat experiments explored explicit-history recursive CFR, asymmetric-depth best responses and coupled realization-plan line optimization. These are exploratory and not a prerequisite for this gate. Their source is not included in this PR. Do not treat chat-reported results as independently reproduced evidence.
- Attempts in chat to launch the consolidated neural regression yielded no confirmed execution or traceback. No cause has been established and no new training outcomes are available. Do not infer a dependency or algorithm failure.

## Run order

1. Smoke-test Python, NumPy, SciPy, Numba and the repository imports. Record actual traceback if any step fails.
2. Run MP alone, then RPS, RPS*, KP, LP. Do not wait for all fixtures before reporting validated results.
3. For each game use matched tabular and neural CFR+ and matched tabular and neural signed DCFR. Start with exact least-squares feature projection, float64, and deterministic seeds 0, 42, 43. Use one generic optimizer interface and reusable feature/readout projection machinery.
4. Verify exact projection on every legal strategic row; record rank, condition number, feature width, residual and sign/support effects. No equilibrium policy or teacher may initialize self-play. Frozen random features with full-row-rank readouts are an interpolation feasibility control, not a compression or generalization claim.
5. Check one seat update and complete alternating iteration against tabular references before long runs. Compare counterfactual action values, cumulative regrets, policy, realization averages and exact BR values. Preserve off-path information sets and correct chance weights. Use identical update schedule within each paired comparison.

## Optimizers

CFR+: g=Q-dot(p,Q), Rnew=max(0,R+g), pnew=RM(Rnew). Alternate seats, linear realization averaging.

DCFR(1.5,0.5,2): preserve signed cumulative regrets, discount old positive and negative regrets separately before adding g. For update index t>=1 use positive factor t^1.5/(t^1.5+1), negative factor t^0.5/(t^0.5+1); regret matching uses positive part only. Weighted realization averaging proportional to t^2 (or algebraically equivalent recursive discount). Define indexing, zero initialization, and which profile is averaged exactly; match paired tabular control. This parameterization is an experimental choice, not a claim about a particular paper's convention. Use uniform legal fallback at zero mass, and test floating-point noise around zero without silently changing optimizer semantics.

Neural strategic state: learned regret and realization-average readout weights only; temporary full traversal targets allowed, discarded after each projection. For signed DCFR do not clip the fitted regret head. Decode the averaged realization strategy with correct own reach weighting. No LP supervision, persistent tabular regrets/averages, or search during deployed policy inference. Record static feature caches separately from strategic state.

## Gate and metrics

- Cold starts: independent feature seeds and zero regret head, legal uniform policy; add matched nonuniform initial-policy stress tests for MP/RPS to avoid trivial uniform-equilibrium success. Document exact RPS* matrix from repository fixture; no silent change of rules.
- Exploitability = half NashConv. LP: 2 chips/BB and standard fixture, not capped 8 BB. KP: chips; matrix games: native payoff units. Report explicit units.
- Primary: network-encoded realization-average policy below 1 micro native unit/hand (1 micro-BB for LP) for 100 consecutive checkpoints. Keep current-policy gate and curves separate; do not choose minimum of current/average at each checkpoint.
- Predeclare checkpoint cadence and max iterations per game; report time to first crossing and sustained confirmation, failures/censored runs. Record updates, traversals, projection cost, wall time, model parameter count and residuals. Compare with matched tabular costs; do not claim neural speed advantage from exact interpolation.
- Independent BR evaluation and saved checkpoint rollout; deterministic replay/resume test. Archive configuration, code, traces, seeds and checkpoint hashes, including failures.
- Use small smoke experiments before escalating budgets. If convergence fails, separate tabular dynamics, projection error, averaging, support activation and numerical precision. Report actual observed failures rather than speculative diagnoses.

## Next after this gate

Only after a generic neural regression baseline is established, return to general Negamix recursion: depth zero neural inference; full depth exact strategic updates; perfect-information reduction to negamax; one-ply and deeper strategic search with correct continuation messages and safety. Keep PR #26 as a reference, not an instruction to optimize conventional nested resolving. No special-case Kuhn/Leduc optimizers or enumeration of game-specific coupled directions.

Submit implementation and results via PRs only, no direct pushes to main. Keep the existing PR chain intact and update research ledger with observed results. This handoff is a specification, not a completed or tested implementation.
