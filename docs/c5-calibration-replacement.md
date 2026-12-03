# Classification of the implemented proposal replacement

This note uses the definitions in [C5, §1](https://github.com/rhalbersma/negamix/blob/6999d25/docs/c5-proposal-replacement.md). It covers the #105 materialized PDCFR+ calibration path, including the `negamix` BPV LD6 lane and the explicitly-labelled exact-range controls.

## Read and write order

The tuple produced by `cfr_optimizer.state_from` is `(current, cumulative_regret, realization_average, innovation)`. At a batch boundary `NNUELoop.update` copies the old current policy only for its proposal-error diagnostic, then writes the proposed rows into `state[0]`. It does not copy the weights of either network into strategic rows, regrets or innovations. The write makes the current-policy array inconsistent with the normally reconstructed PDCFR+ iterate until that seat next updates.

Each half-round in `cfr_optimizer.step` reads the current array at that instant for `forward`, `evaluate` and `realization`. The latter uses own realization reach times each action probability. Then `apply_seat` reads that seat's policy row for the baseline `sum(p*q)` and adds the actual pre-update realization weights to the faded average. It writes the resulting centered payoff `q - baseline` into innovation, applies discount and clipping to the existing cumulative regrets, and reconstructs the new seat policy from the discounted resulting regret plus the innovation. Seat 1 traverses after seat 0 has changed. There is one external insertion per 17-round batch, so these rows revert to the kernel's own reconstruction as their seats update.

The separate proposal fit in C and D reads the teacher's post-batch current array and updates only that proposal model. The playing fit uses a newly generated snapshot of the appropriate target and updates only the playing model and its optimizer. Both fits leave the exact teacher tuple unchanged. E feeds the playing model's next inference through the same single `state[0]` overwrite. It never directly transforms neural weights into a replacement `R` or `innovation` tensor.

| Phase | Traversal and regret baseline at admission | Innovations, regret and average writes | Playing target and deployment |
| --- | --- | --- | --- |
| C | Separate policy-only proposal from public features, decoded to the same information-set rows. The kernel uses the inserted policy for both traversal and the actor's baseline until that actor updates. | Standard centered gains from the played baseline update exact innovation and regret. The average accumulates the actual realized action weights. | Teacher realization average. The playing fit consumes exact teacher ranges. The ordinary reported deployment uses teacher-conditioned ranges. |
| D | Same proposal network and played-baseline route as C. | Same exact recurrence. Learned beliefs are inputs to the playing network and do not write teacher accumulators. | Teacher realization average. The ordinary playing fit and designated deployment consume learned beliefs. |
| E | The playing network's autonomous policy becomes the batch proposal. In the BPV path and its learned-range controls this is the untrembled learned-belief policy. The exact-range policy and SoG-PV controls use their own Bayesian ranges. Traversal and the actor's baseline are initially played. | Same exact recurrence. The next neural proposal rewrites the current policy buffer at the next batch boundary. Strategic regret, innovation and average are carried forward and normally updated. | Post-batch reconstructed teacher current policy. The ordinary playing fit and deployment consume learned beliefs. |

For the explicit exact-range PV control, the designated deployment uses own-strategy Bayesian ranges in all phases. The three diagnostics remain teacher-conditioned, own-strategy Bayesian, and learned beliefs, using the existing quantal/log policy evaluation. The proposal fed to the kernel should not be confused with the perturbed evaluated deployment profile. The reported exact teacher current and realization-average exploitability come directly from separate tabular arrays.

**All three implemented phases are Played under C5's definitions.** They also preserve the accumulators at the instant of proposal admission. Calling E State solely because the playing network supplies the current proposal would misclassify the implemented reads and writes. Subsequent normally computed regret and innovation can differ sharply from B because traversal, reach and centering changed. This is a strategic consequence of the played-policy route.

Sources at the audited #105 base:
- [Setup and NNUELoop transition](https://github.com/rhalbersma/negamix/blob/6051f6d1/training/nnue_loop.py#L411-L518)
- [Materialized dispatch](https://github.com/rhalbersma/negamix/blob/6051f6d1/training/closed_loop_graph.py#L49-L75)
- [PDCFR+ recurrence](https://github.com/rhalbersma/negamix/blob/6051f6d1/training/cfr_optimizer.py#L39-L91)
- [Proposal network fit](https://github.com/rhalbersma/negamix/blob/6051f6d1/training/closed_loop_cfr.py#L77-L120)
- [Exact-range and learned-range branches](https://github.com/rhalbersma/negamix/blob/6051f6d1/training/nnue_sog_loss.py#L64-L98)

## Experimental controls

The original Played recipe remains unchanged. The new **Shadow** diagnostic keeps a separate played buffer. Traversal and average weights use that played buffer. Regret centering reads the internal policy, and the same exact kernel applies the gain to the existing regret and innovation. The played rows are then updated for the active seat with the newly reconstructed internal policy, matching the original one-shot admission cadence. It is an experimental control for the baseline dependency. It does not validate the proposed local ledger or transfer C5's full guarantee to this extensive-form implementation.

All experiments fork a certified B checkpoint and log explicit state-delta counts and magnitudes at admission and after each round. They compare to a matched exact B per-round reference, report exact current and averaged exploitability at each round, and separate terminal payoffs from proposed-policy errors. The pretraining trace logs each 128-step fit with its wall time and fixed round; pretraining executes zero teacher rounds. The trace reports both the unnormalized per-seat own-reach sum used in C5 and the earlier normalized joint-reach statistic. They are different quantities. No bound is evaluated by substituting the latter for the former.
