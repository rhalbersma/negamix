# Pinned root-policy security loss

This milestone follows Sections 6 and 7 of the archived Negamix manuscript, paper/negamix.tex at 6c6ec99f1a11630d66c236661389a7d61b271c7f on docs/research-handoff. The player being measured is the initial acting seat. Every private type's legal behavioral distribution at that public decision is pinned. Both seats' descendants and the entire opponent policy are free in the LP. A global best response to the deployed profile remains a secondary safety diagnostic.

## Independent oracle

Let x and y be the hero and opponent realization plans, E x = e and F y = f be their flow equations, and A be the hero payoff matrix. A terminal contributes its absolute chance times hero utility to its two final sequence coordinates. Flow constraints include empty-sequence mass 1. Pin each root information-set action with x(I,a) = p(a|I) x(parent(I)). The behavioral normalization implies the replaced flow row. Removing that redundant row improves conditioning, and the original equations are still checked. This also handles a zero-probability action or a later pin at zero own reach. Result probabilities in rows elsewhere never enter the constraint matrix.

For fixed x, minimizing xᵀAy over y has dual max fᵀq with Fᵀq ≤ Aᵀx. Optimize x and q together, with q free and x nonnegative. Solve both the unconstrained and pinned LPs. Their value difference is the root loss. This is a finite exact-enumeration oracle solved in double precision, independently of the search and certificate implementation. Optional checks solve separate best replies to the extracted hero and opponent plans. The recovered optimal pinned completion is independently checked by the existing complete-policy best responder. Kuhn's value is −1/18, and Matching Pennies has analytic pinned loss |2p−1|. The opposite seat's unconstrained value has the opposite sign.

## Replay

The final archived policies use seeds 0 and 42 and both optimizers for realization averages, plus seed 0 current policies. Include exact-Nash diagnostics. The direct cost is archived-weight inference of one row for the actual private type. The exact diagnostic pins all type rows. Search times charge complete blueprint inference, adapter construction and search, separate from the offline LP. The PR #30 root operator is replayed with depth 1, 2, 3 and full, independently crossed with 1, 4, 16 and 64 iterations. The implicit backend replays root-only, nested, persistent and selective search with the existing safety certificate.

Saved tabular endpoints are scored directly. The historical further-neural and further-tabular follow-ups contain only timing and global exploitability. Their root rows cannot be recovered from those scalars, so their pinned losses are null in the archive and the controls appear only in the global panel. No archived network or training state was updated.

Of 968 search replays, 418 improved global exploitability by more than 0.001 micro-units. Of those, 23 worsened pinned root loss by more than that same tolerance. There were 249 material pinned-root improvements. The highest LP residual over the replay was 1.12e-10 payoff units. All exact-Nash records had pinned loss below 1.60e-10 micro-units. In standard Leduc the four frozen realization averages had median direct pinned loss 0.0418 µBB/hand at roughly 9 µs per row. Nested search kept that median near 0.0418 at 274 ms while lowering median complete-policy exploitability. The two frozen current policies had median direct pinned loss 25.02 µBB/hand and global exploitability 1,073.06 µBB/hand.

## Reproduce

~~~sh
mkdir -p inputs
for archive in results/generic-neural-ladder/*-checkpoints.zip; do
  unzip -oq "$archive" -d inputs
done
cp results/generic-neural-ladder/*-raw.json.gz inputs/
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python training/probe_pinned_root.py --inputs inputs --game all --output root-baseline
python training/report_pinned_root.py --experiment baseline --raw root-baseline \
  --output root-baseline-report
PYTHONPATH=training python -m unittest test_pinned_root_oracle
~~~

Both latency figures and raw pinned policies are under results/negamix-root-baseline. Positive floors in the plots are for the logarithmic axes.

