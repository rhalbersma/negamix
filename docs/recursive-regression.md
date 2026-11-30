# Recursive neural self-play regression

The primary protocol evaluates both policies at initialization and every 100
complete alternating iterations. Each run stops after 100 consecutive average
checkpoints strictly below one micro-unit or is censored at 120,000 iterations.
Seeds are 0, 42, and 43 for every game, optimizer and representation. The
120,000-iteration cap and cadence match the archived standard Leduc experiment
and also provide a fixed initial budget for the smaller games.

Each iteration averages the pre-update profile, then updates seat 0 and
reevaluates the profile before updating seat 1. The average stores normalized
sums of own realization weights with weights `t` for CFR+ and `t²` for DCFR,
starting at `t=1`. Averaging can be selected independently of the regret update.
DCFR discounts the old signed cumulative regret by
`t^1.5/(t^1.5+1)` for positive values and `t^0.5/(t^0.5+1)` for
negative values before adding the current regret. This follows the indexing
specified in the handoff. The first update discounts any seeded matrix
regrets. Poker starts with zero regret. Matrix games start with independent
seeded Dirichlet(1) positive regret vectors per seat, yielding asymmetric
behavior without an equilibrium target.

The evaluator uses half NashConv from two exact infoset best responses. Matrix
units are the native units of the archived payoff matrices and Kuhn uses
chips/hand. Standard fixed-limit Leduc uses two chips per BB, an ante of one
chip, street increments of two and four chips, and two raises including the
opening bet per street. The Leduc adapter expands the archived public tree
into private histories using the archived chance probabilities. Its terminal
values divide out the archived chance mass and convert chips to BB.

The planned extension for censored matrix and Kuhn runs is 2,500,000 total
iterations at the same cadence. The matrix pilots at 120,000 iterations reached
about 1.7–15 micro-units, making this cap approximately 20 times the pilot and
giving headroom for a roughly inverse-iteration decline. Runs resume from the
original trial checkpoints, retain their prior evaluations, and use the same
extension in both representations and optimizers.

Brown and Sandholm's [Discounted CFR](https://arxiv.org/abs/1809.04040) defines
the signed factors and describes a family of exponent choices. The [ReBeL
reference](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/csrc/liars_dice/subgame_solving.cc#L596-L660)
uses the same factor formulas. Its raw strategy recurrence multiplies the old
sum by `(t/(t+1))^gamma` and adds the new strategy, which gives power weights
by telescoping. ReBeL produces the updated seat's strategy before discounting
the post-add regret, includes the initial uniform strategy in its count, and
uses a positive regret floor. Here the index and pre-update averaging follow
the Negamix handoff, with uniform fallback at exactly zero positive mass.
