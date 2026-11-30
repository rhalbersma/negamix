# Mathematical research ledger

Labels: **Derived** = derivation under stated assumptions; **Conjecture** = unproved extension; **Preliminary** = numerical claim awaiting independent reproduction; **Open** = unresolved. This file is a conceptual map; detailed experiments live in [RESEARCH](RESEARCH.md) and linked PRs.

## T1. Equilibrium geometry and counterfactual updates

**Derived (finite two-player zero-sum, perfect recall):** sequence-form saddle problem max_x min_y x^T A y subject to Ex=e, Fy=f, x,y>=0. Optimal realization sets are convex polytopes and their Cartesian product is the Nash set. Behavioral coordinates can be singular at zero own reach; dual degeneracy and primal equilibrium freedom are distinct. At a smooth interior fixed-point manifold its tangent has unit eigenvalue for the update map, or zero eigenvalue for the stationary force. Other neutral modes need not be genuine equilibrium freedom. At boundaries use tangent cones and complementarity.

CFR counterfactual action values Q exclude own incoming reach but include opponent and chance reach. Pool over indistinguishable histories before committing a policy update. g=Q-<p,Q>1. CFR+ r'=[r+g]_+, p'=RM(r'), with uniform fallback at zero. Alternating seat updates and realization-weighted linear averaging are our baseline. Classical regret bounds are not universal O(1/T) bounds; bounded cumulative regrets can imply stronger average rates under the appropriate weighting/accounting.

## T2. Kuhn exact restricted face

For standard Kuhn (one-chip ante and bet), interior equilibrium parameter alpha in (0,1/3): P0 bet J=alpha, bet K=3alpha, call Q after check=1/3+alpha. P1 call Q facing bet=1/3, bet J after check=1/3; other actions fixed at their equilibrium pure choices. Center x=(j,k,c-1/3), y=(d-1/3,b-1/3) with d=P1 Q call and b=P1 J bet.

**Derived:** u=-1/18+x^T M y, M=[[-3,0],[1,-1],[0,3]]/6. Singular values 1/2, sqrt(11)/6. Skew strategic operator L=[[0,M],[-M^T,0]] has two rotational planes and null vector (1,3,1) on P0 side. Unit-metric transverse frequency ratio sqrt(11)/3. For fixed diagonal positive metrics D_x,D_y, replace M by D_x^(1/2) M D_y^(1/2). Constant metric invariant v^T D_x^(-1)x; evolving metric derivative v^T (dD_x^(-1)/dt)x. Equal local regret norms do not imply equal mobility: two-action RM gain [p^2+(1-p)^2]^(3/2)/||r||. Positive diagonal scaling can approach but not attain equal singular values on this restricted face (off-diagonal Gram term from K betting remains nonzero).

**Derived, conditional:** signed regret differences obey v^T Delta d=0 on the restricted face before clipping/discounting. CFR+ clipping adds exact signed clipping increments; DCFR with discount-before-add and positive/negative factors a,b obeys C'=a C^+ + b C^- on this face. For positive exponent >1 the infinite product of positive discounts is nonzero. Entropic logit updates with compatible reference dynamics preserve v^T logit(p); uniform restricted initialization predicts the root of logit(alpha)+3 logit(3alpha)+logit(1/3+alpha)=0. Do not reuse historical decimal roots without checking. This is not a prediction for full extensive-form MMD/R-NaD. IREG preserves regret differences before projection in the same restricted setting. Full cold-start equilibrium selection, off-face terms and endpoint freedom remain open.

## T3. Rotation, damping and metric

**Derived, frozen interior linear model only:** L similar to real skew-symmetric, frequencies omega. Simultaneous Euler 1+z expands on imaginary axis; extragradient 1+z+z^2 has squared modulus 1-q^2+q^4 at z=iq. Alternating two-seat symplectic Euler G=[[1,q],[-q,1-q^2]] preserves x^2+qxy+y^2, det G=1, stable oscillation for 0<q<2. G+G^(-1)-2I=-q^2 I. Clipped CFR+ is not reversible. Backward regret updates can revive strictly inferior actions at Nash; reject methods not preserving Nash fixed points.

Optimistic readout r'=[r+g]_+, p'=RM([r'+lambda g]_+). Frozen equal-parameter alternating modal polynomial z(z-1)^2+q^2[(1+lambda)z-lambda]^2=0, strict stability for lambda>0 and 0<q<2/(1+2lambda); slow damping 1-lambda q^2+O(q^4). This is not a global nonlinear convergence proof. A preliminary trust rule lambda=0.5/(1+||g||/(||r||+eps))^2 uses only local signals.

IREG-PRM+: p=RM(r), predictor h=r+Q-theta*1 with ||[h]_+||=||r||, q=RM([h]_+), evaluate U at predicted profile; r'=[h+(U-Q)-<q,U-Q>1]_+. Preserve unclipped h in correction. Positive norm initialization; direct active-prefix quadratic projection (see PR #20). Norm-preserving predictor does not imply norm-preserving full update. Verify variants and literature conventions. Local block mobility is controlled by regret scale. Spectral sensitivities for L(x)=L diag(exp(-x_I)): simple eigenvalue derivative -lambda w*E_I v/(w*v). Diagonal metric optimization is diagnostic; no online optimality guarantee.

**Derived:** fixed real polynomial P with P(0)=1 has no linear-in-frequency damping near zero; leading damping is at best quadratic for fixed coefficients. Backward Euler (I-hL)^(-1) has modulus 1/sqrt(1+h^2 omega^2), but inner solves cost work. -L^2 positive semidefinite for skew L; Chebyshev on its positive spectrum improves condition-ratio dependence from quadratic to linear (frequency ratio), given valid bounds. Pure DF F may vanish away from F=0 in nonlinear clipped systems. No claim of global acceleration.

## T4. Recursive communication

**Derived:** fixed-policy expectation V=sum p_a V_a; directional response dV=sum(dp_a V_a+p_a dV_a). Reach b_a=b*p_a gives db_a=db*p_a+b*dp_a. This permits matrix-free JVP via recursive messages of constant-factor size, not automatically the derivative of a reoptimized subgame. Matrix-game Q is linear; finite differences equal exact JVP. In extensive-form behavioral coordinates higher-order reach products matter. Own-seat bottom-up updates can use frozen opponent reach; interleaving both seats changes reach consistency and needs proof or corrections.

**Conjecture:** recursive local relaxation, richer directional messages and shared neural weights could approximate collective strategic elimination without dense matrices. Subgame boundary CFVs and reach are natural interfaces; a Schur complement describes local elimination if reduced systems are invertible, but is diagnostic, not mandatory. Public-subgame affine decompositions do not alone prove feasible product factorization.

## T5. Certification and search

**Derived:** sequence-form complementarity with slacks s=E^T u-Ay, t=A^T x-F^T v and x*s=y*t=0. LP/best response supplies external certificates. Fischer–Burmeister smoothing and Newton are diagnostics: use actual derivative bounds, feasibility and residual checks; singular Jacobian pseudoinverse is not automatically a Kantorovich proof. A reduced active affine branch permits direct residual checks. Safe resolving must preserve appropriate opponent counterfactual constraints; pruning both candidates and deviations is not a certificate.

**Open:** prove balanced recursive negamax+CFR correctness and convergence, then iterative deepening, selective reductions, re-search and bounded anytime errors. Generalize to reveal outcomes, correlated beliefs, learned leaves and forgetting. Distinguish exact fixed-point preservation, local stability, global convergence and finite-budget certification.
