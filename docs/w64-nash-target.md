# Width-64 Nash-reference continuation

This continuation starts from the complete epoch-220 replay, model, magnet,
and RNG state, with the original constant regularization and no decision-time
search. It preserves the source archive. The exact evaluator records both
Nash-reference loss and Ivey exploitability after every 100,000 self-play
hands. Progress is published to the draft PR every ten epochs.

The first threshold is Nash-reference loss at or below 1 mbb/hand. A
second stage resumes from that checkpoint toward 0.1 mbb/hand. Nash-reference
loss is seat-averaged loss against a fixed LP equilibrium strategy. Exact
Ivey uses the best response to the candidate in each seat. A low value on
the first metric can coexist with a large value on the second.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python training/neural_wide.py --resume --output "$FORK" --nash-target 1
python training/neural_wide.py --resume --output "$FORK" --nash-target .1
python training/plot_neural_wide.py "$FORK/results.json" results/w64-nash-target/curves.svg --nash-milestones
```

Use a separate copy of the trusted run directory for `FORK`. Omitting the
epoch limit lets the Nash threshold stop the run. Existing invocations
without a Nash target keep the default epoch limit of 20.
