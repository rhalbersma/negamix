# Student of Games and ReBeL reference controls in Leduc

PR #67 preserves the balanced depth-limited reference and its full-depth parity, exact-leaf bottleneck and zero-range discontinuity. This study tests the published search and deployment semantics before making Negamix-specific changes. The implementation uses the same standard two-round, two-raise Leduc game. Results are in milli-chips per hand, the convention in SoG Figure 3. The Negamix evaluator stores payoffs in two-chip big blinds, so one reported Negamix mBB becomes two milli-chips here. The exact score is half-NashConv.

## Algorithm audit

| Question | ReBeL | Student of Games | Earlier Negamix experiments |
| --- | --- | --- | --- |
| Beliefs within search | CFR-D queries the current iterate. Appendix I describes CFR-AVG queries at the running realization average and a separate difference-of-averages approximation used in poker. | Simultaneous RM+ traverses the current GT-CFR profile. Expansion samples a mixture of the realized average policy and PUCT. | #58 tried current and direct-average leaf modes with alternating predictive DCFR+. #67 evaluated a fixed balanced cut with live equilibrium LPs. |
| Inference target | A value for each root information state, backed up across iterates. | Values for both seats and a prior for the acting information states. The supplementary guarantee allows a value oracle backed by a low-regret continuation. | #58's exact diagnostic used a finite continuation solver. #67 solved the continuation equilibrium with sequence-form LPs. |
| Values and reach | Conditional type estimates require compatible chance and opponent reach on backup. Own reach stays separate. | PUCT divides action CFVs by opponent counterfactual mass. The gadget takes a counterfactual value for each opponent entry type. | Both earlier PRs distinguished conditional values from counterfactual mass. A selected equilibrium's absent-type values can jump at zero own reach. |
| Zero range | Positive opponent mass can support a deviation value for a hand with zero own reach. The released Liar's Dice code smooths reach and regret normalization with \(10^{-80}\). | Appendix B distinguishes errors to a selected Nash continuation from errors to a low-regret witness. The gadget separately mixes in earlier opponent reach. | #58 used a live mask when composing entire unsupported leaves. #67 retained typed deviations and used no unsupported uniform posterior. |
| Search and training data | Solve a fixed depth subgame. Sample one iterate and a leaf, then continue from its associated belief. Store the root values across iterations and optional policy targets. | CFR updates and simulated growth alternate. Expand all legal children in imperfect-information games. Store query beliefs, solve them for value targets, and train the policy prior on the self-play line. | #58 followed a ReBeL-style episode and replay loop. #67 used frozen weights and supplied no search training targets. |
| Deployment | One sampled iterate per subgame, with downstream beliefs matched to the chosen iteration. Evaluate the resulting realization mixture. | Re-solve at each public decision using the previous search's own range, opponent range and opponent entry CFVs. Expand under the current state and use fresh optimizer state at the next resolve. | #58 reported both sampled-iteration and static composition controls. #67 reported stitched profiles and independent pinned-root certificates. |

References include the original ReBeL paper §§5–6 and Appendices B, G and I, the released Liar's Dice code, and SoG Materials and Methods, Algorithms 1–2 and the supplementary quality and continual re-solving proofs. The public ReBeL repository is a Liar's Dice reference. The available SoG materials supply pseudocode and hyperparameters for HUNL, with no Leduc training configuration or author Leduc checkpoint located. OpenSpiel supplies independent game and CFR references. [ReBeL paper](https://arxiv.org/abs/2007.13544) · [ReBeL recursive code](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/csrc/liars_dice/recursive_solving.cc) · [SoG paper and supplement](https://arxiv.org/abs/2112.03178) · [OpenSpiel](https://github.com/google-deepmind/open_spiel)

### Why the positive and negative results can coexist

SoG's supplement explicitly studies a discontinuity in a selected exact Nash value vector. Almost equal heads and tails frequencies have opposite exact best replies, while a common mixed continuation can have small regret on both sides. The SoG guarantee separately controls continuation regret and error to the values of a low-regret witness. The zero-range discontinuity from #67 therefore applies to the target used in that exact-leaf experiment. It does not rule out a useful value function for growing-tree search. Continued expansion also replaces disputed leaf targets with actual downstream decisions. On Leduc's finite tree, increasing the search budget can expand the whole continuation. Fixed-cut convergence has no such mechanism. Which ingredient explains the measured scaling remains a controlled empirical question.

## Search and continual re-solving

The public layout pools all compatible hidden histories. GT-CFR begins with the requested public observation expanded, and all its legal child observations present as frontier states, including all intervening chance outcomes. The regret pass enumerates those chance outcomes exactly. Each simulated expansion draws a world from the root belief, then follows a half PUCT and half CFR-average mixture until a public leaf is expanded with all its legal children. PUCT consumes the conditional action value and the policy prior. The CPU reproduction uses a PUCT coefficient of 1.25 in two-chip BB units and uses one simultaneous RM+ iteration per expansion simulation. A single observed CFR profile supplies both players' regrets and the linearly weighted realization averages. The last policy and cap readout uses the last evaluated tree, before the final expansion.

At each public transition the resolver stores its own reach, the previous opponent reach, and opponent CFVs grouped by entry type. The default cap is the linearly weighted mean of the per-iterate CFVs. At an entry history \(h\) with foe type k, the accumulated term is \(t c(h)x_{hero,t}(h)u_{foe,t}(h)\). Division by the total iteration weight and summation over type k give the gadget's terminate value. The opponent can follow or terminate per private type. The follow component mixes 50:50 with the previous opponent realization factor in this reference. The original paper specifies the mixture coefficient. The realization-factor scaling and PUCT coefficient are explicit implementation choices. Because every immediate public successor is included in the initial Leduc search tree, the paper's closest-previous-ancestor rule always selects that immediate predecessor in this protocol. The cap ablation forms the same type sums from the backed-up averaged profile instead. Seat order, random seed streams, expansion, network weights, regret recurrence and budgets are identical in the paired evaluation.

This is a numerical implementation of the mixed gadget. It does not certify monotonically decreasing exploitability at finite budgets. Diagnostics use independent global best responses to both deployed seat policies.

## Exact evaluation and learning protocol

Use the paper's budgets of 33, 100, 300 and 1,000 simulations with one CFR update per simulation, and add zero search. At each checkpoint the same evaluation seed IDs are reused for every budget. Construct each hero's complete policy by resolving in breadth-first order, carrying that hero's own previously computed summaries down each branch. At opponent nodes each resolver still updates beliefs and re-solves. Only the acting hero's policy is deployed. The logs contain exact best-response exploitability for every constructed seed and the Figure 3 minimum, mean and maximum.

A separate score gives exact exploitability for the finite deployment agent that draws uniformly from the 50 fixed evaluation seeds. It first averages each seat's own sequence-realization weights over those seeds and then takes the two full-game best responses. Averaging the 50 exploitabilities computes the ribbon centre, which is an upper bound on this mixture value by convexity. The exact finite-deployment score applies to the declared seed distribution. The paper's arbitrary-random-seed distribution can still differ. The zero-search branch rolls out the policy prior directly with its own propagated ranges.

The tabular control supplies exact conditional history values from a fixed tabular suffix and its policy prior. A ladder of CFR checkpoints controls the quality of this source. It isolates test-time search without NN approximation. Those checkpoints count teacher rounds, and the graph shows the neural training run separately.

The neural experiment starts from random hidden weights and zero output heads. It uses a two-hidden-layer FP64 ReLU CVPN with public observation embeddings and both exact range vectors, a Huber value loss, and policy cross-entropy against search targets. Each self-play game freezes the network and uses SoG(100, 1) at each public state with 10% behavior exploration. Reservoir sampling gives one eligible leaf query from each acting search. A 128-round full-depth simultaneous RM+ teacher supplies typed values from a coherent approximate policy. The value head stores the conditional coordinate and restores opponent counterfactual mass during backup. The training loop draws separate value and policy minibatches from replay and applies four Adam steps per episode. The earlier exact-LP target pilot and averaged-profile-cap pilot remain archived. The production study used asynchronous actors, a CVPN query solver and training resources beyond the public Leduc results. This CPU reference uses a synchronous replay loop and a full-depth query solver, so the resulting curves are a qualitative reproduction rather than the paper's training-step or runtime numbers.

The ReBeL diagnostic uses all 15 Leduc board leaves, linear alternating CFR with exact typed LP messages at the root cut, and a finite continuation solve at each sampled branch. It evaluates exact iteration mixtures and average-profile continuation separately. The direct-running-average-belief arm is a heuristic control for #58's input choice. The published modified CFR-AVG difference formula is a distinct algorithm. ReBeL controls are secondary to the SoG milestone.

## Reproduction

From the repository root, use an environment with NumPy, SciPy, Numba, Matplotlib and PyTorch. The results include raw numbered-seed traces, checkpoint weights and policy/value replay state, a Figure 3 analogue, paired cap differences and censored comparisons to #58 and #67.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
out=/tmp/negamix-sog
python training/run_sog_reference.py tabular --checkpoints 0 32 256 --output "$out/tabular"
python training/run_sog_reference.py neural --checkpoints 0 32 128 512 2048 \
    --seeds 8 --simulations 33 100 300 --output "$out/neural-finite"
for readout in iterate profile; do
    python training/run_sog_reference.py neural-eval \
        --weights "$out/neural-finite/cvpn-0.pt" "$out/neural-finite/cvpn-128.pt" "$out/neural-finite/cvpn-512.pt" \
        --seeds 50 --simulations 0 33 100 300 1000 --caps "$readout" --output "$out/published-$readout"
done
python training/run_sog_reference.py rebel --checkpoints 16 32 64 --output "$out/rebel-board"
python -m unittest -q test_sog_reference test_recursive_depth
```

[Measured results](../results/sog-leduc-reference/)
