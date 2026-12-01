# Root security geometry and three convergence processes

This milestone extends PRs #40–41 and Sections 6–7 of the Negamix manuscript. Every private type's initial policy is pinned in the independent sequence-form LP. All continuations in that LP are free. The available resolved or trained continuation only supplies a witness.

For feasible hero and opponent policies, write U for the best-response payoff to the opponent policy and Lp for the minimum payoff to the hero witness with root p. Then Lp ≤ v(p) ≤ v* ≤ U and
`U − Lp = (U − v*) + (v* − v(p)) + (v(p) − Lp)`.
The terms measure game-value uncertainty, intrinsic root loss, and continuation-witness uncertainty. The units are micro-BB/hand for standard Leduc and micro game-payoff units elsewhere.

| Frozen CFR+ current Leduc | Game-value uncertainty | Root loss | Continuation uncertainty | Bound |
| --- | ---: | ---: | ---: | ---: |
| Direct | 354.953 | 1.952 | 829.752 | 1186.657 |
| Adaptive 1,024 | 235.773 | 14.978 | 477.153 | 727.903 |
| Adaptive 16,384 | 2.675 | 0.149 | 3.151 | 5.975 |

The first reduction improved both witness and opponent uncertainty while sacrificing root security. The later empirical reduction lowered all three terms. The replay recomputes the pins for all 1,539 PR #41 records from the saved private-type rows, checks the identity to rounding tolerance, and retains the contemporaneous global exploitability. No training checkpoints are mutated.

From one common deterministic positive start, alternating CFR+, DCFR and conditional-Q moving-magnet MMD each use two seat critic sweeps per update. MMD uses standard published controls, simultaneous seats, and the same payoff units. CFR+ and DCFR use linear and quadratic realization averaging. Matching by critic sweeps does not equalize extra reach passes or Python dispatch. Actual timed updates and separately timed offline LPs are archived. At 2,048 sweeps on standard Leduc, average pinned losses were 0.604 CFR+, 2.337 DCFR and 1,396.82 MMD micro-BB/hand. The corresponding witness uncertainty was 126.00, 248.75 and 43,698.66. These are trajectory diagnostics from one start and parameter choice.

## Polyhedral value

Fix the incoming realization masses r(I) independently of the pinned behaviors. The pinned right-hand sides then have coordinates b(I,a)=r(I)p(a|I), with the ordinary flow equations and dual inequality coefficients unchanged. The joint maximization over the hero plan and the opponent dual can be written as an LP whose feasible right-hand sides depend affinely on p. Hypograph convexity follows by mixing the two feasible joint plans at any two pins. LP duality expresses the value as the minimum over a fixed set of affine dual objectives, so v is concave piecewise-linear on the feasible pin domain. Consequently Δ is convex piecewise-linear. This applies to the whole legal root simplex for each type in the ladder. For multiple pins with endogenous incoming realization mass, behavioral pins have products p(a|I)x(parent(I)). The same conclusion does not follow in those coordinates. Absolute realized masses retain the affine-RHS result on their feasible domain.

The implementation replaces redundant root flow rows by absolute equalities. Negating the minimization LP's equality marginals gives a supergradient of v. Reversing its sign gives a subgradient of Δ. Marginals are gauge-dependent up to row constants, so alignment uses row-centered directions. A single optimal supporting plane at a kink only upper-bounds the change in v. It cannot certify improvement. In the seeded replay 20 displacements had a positive plane prediction and decreased actual v. LP active-support counts and coordinates are retained to examine response switches. Kuhn's equilibrium bluff family yields a flat zero-loss segment. For Leduc and Kuhn the plotted trajectories project onto two root-rank axes with the other ranks fixed for the slice. Off-slice error is reported per point. A plotted contour at a projected point is not the trajectory's true value.

This is parametric linear optimization using the classic sequence-form construction of [Koller, Megiddo and von Stengel](https://doi.org/10.1006/game.1996.0049). The moving and fixed-magnet distinctions follow [Sokota et al.](https://arxiv.org/abs/2206.05825). No novelty claim is made for LP sensitivity or convex polyhedral geometry.

## Reproduce

~~~sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python training/probe_root_security_geometry.py --output study-geometry
python training/report_root_structure.py --experiment geometry --raw study-geometry --output study-geometry-report
python -m unittest test_root_security_geometry test_pinned_root_oracle
~~~

Raw data include 1,925 slice points, 360 optimizer records and the full PR #41 bound replay.
