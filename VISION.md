# Negamix: research vision

Status: durable architectural intent, not a claim of an implemented or proven system. See [THEORY](THEORY.md), [RESEARCH](RESEARCH.md), [ROADMAP](ROADMAP.md), [STATUS](STATUS.md), [AGENTS](AGENTS.md).

## Grand goal

Do for imperfect-information games what modern alpha-beta and efficient neural evaluation have done for perfect-information games: a scalable, recursive depth-first strategic search whose sophistication emerges from local operations rather than a global equilibrium solver. Stratego is the ambitious scalability target. Poker and smaller games are laboratories, not the end goal.

## Design commitments

- Recover ordinary minimax/negamax on perfect-information zero-sum games when private information disappears (handle chance as expectation; sign convention follows player-to-move). The reduction to optimized alpha-beta and the exact behavior with chance need explicit proofs.
- Pool histories indistinguishable to the acting player in information sets; respect perfect recall and avoid strategy fusion. Public states organize recursion. Track correlated private-state beliefs or unnormalized reach weights, not just independent marginals where insufficient.
- Prefer depth-first, parent-child communication: downward reach/belief and upward counterfactual values, with local optimizer state. Information-set pooling and shared neural parameters are explicit exceptions to strict edge-local communication. First-order directional messages or selective re-search are candidates only if they earn their cost.
- Discover strategic support, neutral equilibrium freedom, stiffness and useful structure implicitly via action/policy updates. LP, global Jacobians, spectral oracles, explicit Nash polytopes and global Newton are diagnostic instruments, not production prerequisites.
- Learn policy and counterfactual/conditional value estimates from self-play; favor efficient NNUE-style features and incremental inference, while testing capacity rather than dogmatically fixing architecture. No rollout requirement; learned leaf evaluation is the intended depth-limited mechanism.
- Build unbalanced trees depth-first with iterative deepening, ordering, reductions and re-searches, analogous to LMR. Allocate budget using information surprise (realized information gain) and suspense (anticipated uncertainty/information gain) as well as strategic relevance; fully expand feasible reveal outcomes in the initial exact selective-search experiments, not hidden-state sampling. These allocation ideas need formal definitions and ablations.
- Aim for boundedly sound anytime search: explicitly state what is certified at each budget, separate empirical accuracy from guarantees, and establish convergence of increasingly complete search. Safe pruning, error bounds and continual resolving are open work, not presumed.
- Bound persistent memory and develop principled forgetting when resolving changing beliefs/search trees. Avoid an ever-growing tabular strategy archive.
- Favor small composable C++ concepts, with game, traversal, optimizer, neural evaluation, budget and instrumentation decoupled. Use Python for controlled mathematical experiments.

## Research philosophy

CFR+ is a successful foundation, not a failed algorithm. MMD, R-NaD, IREG, optimism, alternative metrics and neural learning are candidate mechanisms. Do not confuse an optimizer milestone with the grand goal. Optimize for total cold-start computational cost, accuracy, scalability and memory, not iteration counts or an attractive late convergence curve alone.

Use global mathematics to design local operations; do not put oracle geometry inside the solver. Shared network weights may provide implicit cross-state communication, but may also interfere destructively. Test both. No claim of superiority without a fair baseline.

## Benchmark family

MP, RPS, perturbed RPS, Kuhn and Leduc are increasing algebraic and strategic tests; use full rules and payoff definitions. Mia and Liar's Dice, Battleship, Texas Hold'em and Stratego probe different information/reveal/setup structures. Perfect-information reductions and small Stratego variants precede full-scale Stratego. The four broader research quadrants are Liar's Dice, poker, Battleship and Stratego.
