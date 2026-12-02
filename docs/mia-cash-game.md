<!-- SPDX-License-Identifier: BSL-1.0 -->
# Cash-game Mia

The rules come from the recovered **One-hand Mia Model** (14 July 2026), with the agreed cash stakes and the final private-looking convention. Two fair dice produce 21 unordered outcomes. Doubles have multiplicity one, all others two. The order is

```
31 32 41 42 43 51 52 53 54 61 62 63 64 65 11 22 33 44 55 66 21
```

The opening roller has three throws available. A roller must throw at least once. After a throw they can claim above the preceding rank or use another available throw. Each new throw replaces the dice completely. Looking is private and free, so a roller can reproduce any blind strategy by ignoring what they saw. The reduced game therefore always reveals the current throw to the roller. The receiver knows the public turn state and learns only the announced rank and number of throws used. They can challenge or accept. Accepting swaps roles and uses the announced rank and actual number of throws as the next turn state. Mia must be challenged. A challenge ends play and awards the claimant (+S) if their dice rank is at least the claim, otherwise (-S). The receiver receives the opposite amount. (S=1) for Mia and (S=0.5) otherwise.

## Local flow and global reduction

At an entry ((c,n)), the roller's state is ((j,x)) for throw (j) and observed rank (x). The receiver can use one response for each signal ((j,m)), conditioned on the public entry ((c,n)). Let (f_{j,x,a}) denote the occupation mass assigned to action (a). Incoming flow at ((1,x)) is the true dice weight (q_x). Later incoming flow is (q_xsum_y f_{j-1,y,mathrm{reroll}}). The LP maximizes the sum of one security payoff variable per signal. For signal ((j,m)) its payoff variable is bounded by the challenged payoff (sum_x f_{j,x,m} C(x,m)) and, when legal, the accepted payoff (-V(m,j)sum_x f_{j,x,m}). Free payoff variables produce challenge probabilities from the negative dual multipliers. The sender policy is normalized occupation mass. Empty rows have a documented uniform default.

There is an exact correspondence between feasible flow and reduced behavioral strategies. A history-dependent strategy within one turn can be averaged conditional on ((j,x)) to obtain the same occupation mass and terminal-signal payoffs. Conversely, normalizing the flow at each reachable row realizes that flow by induction in (j). This uses independent fresh throws, absence of retention, and the receiver's inability to observe earlier looks or discarded ranks. For any fixed receiver, the roller's best response also obeys a Bellman recursion at ((j,x)). The receiver has one move and can minimize each signal independently. No arbitrary imperfect-recall merge is needed.

After an acceptance, the next roll is fresh and the claim strictly increases, every possible local continuation is therefore already solved at that stage of backward induction. The independent best-response verifier alternates two different recurrences. Against a fixed defender, it maximizes the roller's continuation through throws. Against a fixed roller, it reconstructs signal masses and minimizes challenge versus acceptance. Its acceptance branch swaps the two recurrences and negates the value. This evaluates the complete assembled policy. Its rational mode converts probabilities to exactly normalized fractions and uses exact dice weights and stakes. The lower and upper best-response values bracket equilibrium independently of LP solver tolerances.

## Sizes and LP reference

Counts are for reduced role-relative states. Chance-before-throw, post-throw and receipt of a claim are distinct phases. Public entry keys are included as the first before-throw key in their turns. Terminal outcomes are four relative-payoff classes.

| Quantity | Count |
| --- | ---: |
| Reachable turn-entry keys | 61 |
| Public before-throw states | 123 |
| Public post-throw states | 123 |
| Receiver public states | 1,323 |
| Nonterminal public states across those phases | 1,569 |
| Roller information states | 2,583 |
| Receiver information rows, including forced Mia | 1,323 |
| Receiver rows with a choice | 1,200 |
| Roller legal actions across information rows | 29,085 |
| Receiver legal actions across information rows | 2,523 |
| Chance outcomes across before-throw states | 2,583 |

The opening LP has 1,428 variables, 63 equalities, 123 inequalities and 4,953 sparse nonzeros. Across 61 LPs there are 30,408 variables, 2,583 equalities, 2,523 inequalities, and 111,933 nonzeros in the sequential solves. The recorded HiGHS run used 7,212 iterations. The maximum primal residual was approximately (5.6\times10^{-17}).

The value to the opening roller is about **0.2224503725673593**. A rational outward enclosure is **[0.222450372567359257, 0.222450372567359411]**. The formula (1-2(17/18)^n) gives the independent terminal-stage control when Mia is the only admissible claim. [LP dimensions, work and certificate](../results/mia/lp.json)

## Reporting units

One big blind (BB) is 0.5 cash units, the ordinary challenge stake. Ordinary challenges pay ±1 BB and Mia challenges pay ±2 BB. Multiply cash values by 2 for BB and 2,000 for mBB. Report equilibrium value and paid utilities in BB, and exploitability (half NashConv) in mBB/hand. The cash-game opening value is 0.4449007451347186 BB (444.9007451347186 mBB), with outward bracket [0.444900745134718514, 0.444900745134718822] BB.

Use this conversion consistently in G1, G2, GT1, GT2 and any Mia runs in N4. Solver inputs, training targets, checkpoint contents, and archived raw counters remain in cash units. The uniform-stakes July regression (#96) is a separate rule set and retains its own reference units.

## Tabular local optimization

CFR+, DCFR+, PDCFR+, H, B and BH were run with the continuation constants pinned to the LP reference. Every local optimizer starts uniformly with zero accumulators and synchronized clocks. The stitched-policy evaluator then allows best responses throughout the full game, so the pinned constants are absent from scoring. The common finite benchmark starts at 970.686 mBB/hand.

The local optimizer uses the occupation-flow performance-difference identity. The roller's (Q) is conditional on ((j,x)). For a fixed comparator, its occupation mass at that state depends only on the comparator and fresh chance, which multiply its centered row advantages. The receiver has one move and its row (Q) includes the actual incoming signal mass. Thus its performance difference is the sum of row contributions. Realization-weighted roller averages satisfy the same linear flow constraints. Averaging the receiver's responses preserves its strategy at every signal. This supplies the two external-regret decompositions and the seat-0 improvement identity used by the local B/BH safeguards. The claim is specific to these local signalling games and the pinned continuations. It does not import a perfect-recall theorem for a generic merged graph, or assert unrestricted alternating P/H convergence.

The implementation subtracts a row reference value before centering. This keeps a constant-value row's advantage exactly zero. A first arithmetic-order probe without this shift produced a monotone account exception during B between 512 and 2,048 rounds. The published runs use the same shifted centering for all six schedules and record any roundoff handling. Local account clipping distinguishes a roundoff-scale residual from a larger failure.

| Schedule | Average at 512 (mBB/hand) | Average at 8,192 (mBB/hand) | Current at 8,192 (mBB/hand) | Optimization seconds |
| --- | ---: | ---: | ---: | ---: |
| CFR+ | 0.534000 | 0.0132200 | 6.38000 | 3.02 |
| DCFR+ | 0.166600 | 0.0147400 | 7.28000 | 3.03 |
| PDCFR+ | 0.310000 | 0.00258000 | 1.41600 | 3.04 |
| H | 0.242000 | 0.000834000 | 0.874000 | 2.98 |
| B | 0.310000 | 0.00258000 | 1.41600 | 3.47 |
| BH | 0.242000 | 0.000834000 | 0.874000 | 3.45 |

Exploitability is half the two-seat best-response gap, reported in mBB/hand. The final average-policy intervals for all six methods were checked with rational best responses. Each schedule made 21,159,936 roller information-state backups and 10,838,016 receiver-row backups. B used full prediction at every one of 499,712 local rounds. BH used half at all 499,712. There were no alternate, monotone or roundoff-clamp events in the published comparison. The first run's 28.36 seconds of Numba compilation and layout warm-up, LP construction and best-response scoring are excluded from optimization times. The 61 numerical LP solves took about 0.3 seconds in total on the measured host.

![Mia optimizer exploitability by local rounds](../results/mia/convergence-mbb.png)

The six-mode benchmark includes Mia immediately after LD6. Mia uses its local-game adapter, with no history-tree materialization and no NNUE.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/training"
python -m unittest -v training/test_mia.py
python training/mia_benchmark.py --output results/mia
python training/plot_mia_convergence.py results/mia/convergence.jsonl results/mia/convergence-mbb.png
```

[Tabular traces](../results/mia/convergence.jsonl) · [Test run](../results/mia/tests.log)
