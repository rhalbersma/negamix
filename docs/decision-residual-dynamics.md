# Local residual dynamics at frozen blueprints

Keep the existing policy and use one gauge-fixed logit per nonreference supported action. A frozen neural realization-average readout is the starting blueprint, alongside constructed controls. A controlled defect moves a chosen root row 3% toward uniform, activating zero actions where applicable. Compare alternating CFR+, DCFR, moving-magnet and fixed-magnet MMD, a short joint Krylov correction, a matrix-free descendant solve, and a paid adjoint reference. Record both raw proposals and strict relative deployment against the same fixed rival.

Let g(z) denote the centered conditional-Q force. This study approximates a regularized Newton correction by solving (Dg−μI)d=−g at the current blueprint and clips it to a 0.25-logit trust box. The two-sided JVP costs two force evaluations on the exact enumerated game. Each force uses two seat critic sweeps plus reach. GMRES is capped and reports failure to meet tolerance separately from the quality of its finite iterate. The Schur method uses that same operator for the descendant solve with each root right-hand side. It explicitly forms only the small root matrix from the approximate descendant responses. A pseudoinverse for that root solve does not establish invertibility of the unregularized descendant problem. The positive shift can materially change the answer. The adjoint uses a charged dense column reconstruction to compute a root-weighted residual estimate against one feasible rival plane. It is a cost reference rather than a matrix-free performance claim. These approximations follow the singularity and interaction controls of PR #43, and they use the affine witness and relative safety interface of the previous milestone.

The finite-time MMD probe freezes the local Jacobian at the initial blueprint and compares J^t and its root projection to two actual perturbed trajectories. This is not a stationary-point spectrum. In Leduc, after 16 updates, the frozen global norm is 6.52 and the projected root norm is 0.713. The selected perturbation actually amplifies 0.684 in root coordinates, and the unperturbed logit orbit has itself moved 54.5. Slow modes and regularization around a solution cannot be inferred from this high-drift setting. Restricted logits do not change support, while full legal control paths and the injected defect can do so. Pinned loss is recomputed by the exact LP to check whether a residual reduction or a small coordinate disturbance actually helps.

## Findings

In 54 evaluated short Krylov proposals, 50 lowered raw pinned loss and 12 satisfied strict replacement. The approximate Schur and dense-adjoint controls also passed 12. On the defective Leduc blueprint at the tested effort-eight checkpoint, direct loss was about 96.07 µBB/hand. Joint Krylov used 44 critic sweeps and proposed 96.02. Schur used 184 sweeps, proposed 93.22 and missed every requested descendant tolerance. The paid adjoint cost 1,404 sweeps. None of the three changed the deployed Leduc root at that checkpoint. The same setup recorded cases where a moving or fixed magnet lowered the force residual while increasing pinned loss. The logs separate JVP, BR and elapsed cost from the diagnostic LP. The transient probe is an offline explanatory computation with a diagnostic clock, which includes its own independent LP checks.

These results justify evaluating local residual proposals, while offering no evidence that these solve costs beat cheaper strategic updates at equal deployed quality. A small projected power, small descendant residual or small coupling remains insufficient to prune. A fixed magnet can stabilize a correction while leaving the underlying Nash targets biased. The appropriate comparison is pinned quality and dual residual under the actual candidate, not the damped residual alone.

## Reproduce

~~~sh
export PYTHONPATH=training OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p study-residual
python training/probe_decision_residual.py --output study-residual/residual-release.jsonl.gz
python training/report_decision_research.py --experiment residual --raw study-residual/residual-release.jsonl.gz --output study-residual-report
python -m unittest test_decision_residual
~~~
