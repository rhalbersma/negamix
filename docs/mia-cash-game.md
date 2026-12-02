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
