# Unified A–E prototype review increment

This increment supersedes the earlier prototype's exact-score-driven stopping rule. The v1 reports and historical certificates retain their recorded interpretation. The experiments here use two small games and analytical fixtures.

## Three separate contracts

1. **Optimizer acceptance.** The adapter sees its own composite loss and proposal row movement. Finite-only accepts finite loss measurements. The optional monotone rule rejects a measured increase beyond its numerical envelope, and retries with reduced admission and step size from a restored checkpoint. Neither path invokes exact best response.
2. **Experimental progression.** A versioned callback accepts only journaled training telemetry. The fixed-budget reference progresses after the full fit budget with every fit accepted. Other adapters can supply a scalable rule based on tracking diagnostics. Progression grants permission to run the next experiment; it does not certify the preceding phase.
3. **External certification.** An optional read-only observer is instantiated separately and evaluates hash-verified completed checkpoints after training. The sidecar cannot affect the training journal or any later update. Without an observer it says Unassessed. Strict certification uses a 32-consecutive-fit terminal window, 128 Adam steps between observations, both seeds, and scores strictly below the threshold in every required context. A fit rejection is ineligible. Archive the whole score series to distinguish a failed terminal window from an earlier transient pass.

The phase-context contract is immutable within a run and included in its journal identity. The v2 default requires all three contexts in all five phases. A separate reference descriptor records LP13 A as own-Bayesian only, B/C as teacher-conditioned plus own-Bayesian, and D/E as all three. Other logged contexts are diagnostic under that descriptor. No archived LP13 qualification, gate, or artifact is rewritten. Historical C/D/E guards that used exact scores for candidate acceptance remain historical evidence and are outside the optimizer baseline here.

Real FP64 Matching Pennies Phase A ran without an observer. Adding the exact observer on the completed run changed the label from Unassessed to Certified and left the SHA-256 of the entire training journal identical. The nine unit tests include an observer-disagreement test that produces identical training endpoints, contract validation, cadence and strict-window checks, resume, trust TV and analytic transition tests.

## Acceptance and roundoff

A strict zero-tolerance composite merit comparison previously stopped Matching Pennies after 6/7 accepted A fits despite strategy scores around 1e-9 native. Accounting for roundoff let that control complete the five phases in the earlier smoke run. The v2 classifier separates nonfinite results, decreases, precision-scale changes and increases. The diagnostic envelope is 32 binary64 ulps at max(1, |before|, |after|). It expresses expected small differences from reductions and subtraction at unit scale. It is not a bound for arbitrary loss kernels, and a larger observed increase remains a real measured merit increase at this resolution. The finite rule accepts genuine finite increases; the optional monotone rule does not. The 1 milli exact gate is unaffected. Repeatability, loss components and a higher-precision reduction should be inspected when the distinction matters on a nontrivial game.

## Admission comparison

The analytical fixture has an opponent choosing a common or rare public branch, followed by a responder choosing a safe or unsafe action. Logged occupancy on the rare branch is 0.001, and exact best response can choose it freely. Starting from the same policy, 32 updates compare fixed alpha 1/4096, max-row TV 1/4096, and the same TV cap plus a decreasing occupancy-weighted merit surrogate. This last arm is a proxy control, not a reconstruction of historical joint neural KL fitting. The historical exact-veto condition is logged retrospectively for every candidate and affects no update.

| Arm | Final max row TV per update | Final reached movement | Final rare error | Final exact half-NashConv | Cumulative positive deterioration |
|---|---:|---:|---:|---:|---:|
| Fixed tiny | 0.00024230 | 4.36e-7 | 0.007783 | 0.003892 | 0.002993 |
| Max TV | 0.00024414 | 4.39e-7 | 0.007812 | 0.003906 | 0.003008 |
| TV and decreasing merit | 0.00024414 | 4.39e-7 | 0.007812 | 0.003906 | 0.003008 |

The reached-error surrogate decreases from 0.0017982 to 0.001786 in the latter paths while strategic loss rises. The TV radius controls actual per-step movement and leaves cumulative strategic deterioration unchecked. A decreasing merit on the observed distribution can miss a rare branch. Production admission safety needs a stronger strategic objective or certificate; the fixture supplies no scalable bound.

## Isolated realization transition

Mix realizations once, then decode one behavioural target with own-realization weights. Every context's forward uses the same labels; zero mixed mass retains the first profile's legal row and gives it zero loss weight. The exact two-decision fixture has two equilibrium strategies: enter then play safe, or exit with a bad continuation at unreachable entry. At the midpoint the decoded realization mixture is an exact equilibrium, while behaviour interpolation has half-NashConv 0.125. The exact tests cover both endpoints and interior mixtures, and the isolated three-context fit compares labels at matched 256 Adam steps. Coherent supervision gives measured half-NashConv 0.00059–0.00091 versus about 0.125 for the behaviour blend. These are toy outcomes. The production transition remains an explicit experimental control.

## Kuhn-3 at equal optimizer work

Both fresh weights at 128/32, the same Phase A fitter and schedule, 40 fits / 5,120 Adam steps per seed. The only change is the frozen teacher: uniform-start 4,096-round PDCFR+ versus the exact archived first-micro teacher from #105 (SHA-256 e358dc2268f96558e4fd68341706ee4621e4d81decb9b7b5553996817804c0cf). All three contexts are evaluated after the batch. The respective worst-context endpoint pairs in mBB are **4.2345 / 4.0962** and **4.2359 / 4.0972**. Swapping the teacher has negligible effect at matched fresh work.

The published passing 128/32 reference's first certification fit is already at 16,512 lifetime Adam steps on each seed. The passing fit 32 is at 20,480 with maxima 0.279 / 0.265 mBB. The incoming seed checkpoints identify 16,384 prior Adam steps before that window. Comparing its 32 observed fits to 40 fits from scratch conceals that work. The bounded replay rules out teacher selection as a large effect under these conditions. It does not show convergence equivalence at matched lifetime 20,480 steps, and the fresh 40-fit miss is not evidence for a width or capacity limit.

## Reproduction and limits

- Run `PYTHONPATH=training python -m unittest -v test_unified_calibration`.
- Run `training/run_unified_calibration.py pennies WORK --width 128 32 --through A --max-fits 32 --no-exact-observer`, then repeat without the final flag to add only the sidecar.
- Run `training/ablate_kp3_teacher.py WORK ARCHIVED_FIRST_MICRO` with the pinned fixture.
- Run `training/audit_unified_admission.py` and `training/audit_unified_transition.py` for the isolated controls.

Generic elements are the context interface, progression/observer separation, exact-window evidence format, movement measure, realization mix and matched experimental harness. Fit budgets, learning-rate clock, the 32-ulp diagnostic envelope, surrogate design, TV radius, retry count and adaptation coefficients remain empirical. Exact exploitability windows, Nash diagnostics and retrospective reference-veto comparisons require the exact observer. The exact full-game teacher itself is a small-game adapter; replacing it with a scalable teacher remains open. Larger games and the active calibration branches are outside this run.
