<!-- SPDX-License-Identifier: BSL-1.0 -->
# Alternating PDCFR+: proof ledger, December 2026

Research draft for adversarial proof audit. Unrestricted convergence is OPEN.
Principal unrestricted conditional result: the collapse-cost theorem (section 3a).
Independent audit, instrumentation and searches: [pdcfr-proof-audit.md](pdcfr-proof-audit.md).
Exact arithmetic, finite two-player zero-sum perfect-recall EFG, fixed game,
no neural overwrites, horizon changes, restarts or pruning. The reference
implementation is [optimizer.hpp at eb16c512](https://github.com/rhalbersma/negamix/blob/eb16c5123238ee3ee5fafce8930131a4a6b25758/cpp/include/negamix/optimizer.hpp).
This note consolidates the conversation; no claim of novelty or independent
peer review. Computational claims must be reproducible, not inferred from chat.

## 1. Exact recurrence and ordinary regret

Round t: (x_t,y_t) -> (x_{t+1},y_t) -> (x_{t+1},y_{t+1}).
Player 0 maximizes bilinear sequence-form payoff u. Each half-round freezes
its profile while computing all counterfactual values Q (including chance
and opponent reach, not own reach). At each information set write
g_t=Q_t-<p_t,Q_t>1, hence <p_t,g_t>=0. Let d_0=0,
d_t=t^alpha/(1+t^alpha), w_t=t^gamma, W_T=sum w_t.
Actual alpha=2.3, gamma=5. Assume alpha>1, gamma>=1.
R_t denotes accumulator AFTER update t; zero initialization.

$$
b_t=d_{t-1}R_{t-1},\quad R_t=[b_t+g_t]_+,\quad
Z_{t+1}=[d_tR_t+g_t]_+,\quad p_{t+1}=RM(Z_{t+1}).
$$

RM normalizes nonnegative mass, uniform at zero. Coordinatewise,
Z_{t+1}=[d_tb_t+(1+d_t)g_t]_+=[(1+d_t)R_t-b_t]_+:
if R_t>0 substitute g_t=R_t-b_t; otherwise g_t<=-b_t.

Let ||g_t||_2<=G. For t>=2, Z_t=[b_t+g_{t-1}]_+, so
||Z_t-b_t||<=G. Centering gives <Z_t,g_t>=0 even at zero mass.
Projection yields

$$
\|R_t\|^2\le\|b_t\|^2+2\langle b_t-Z_t,g_t\rangle+\|g_t\|^2
\le\|R_{t-1}\|^2+3G^2.
$$

Thus ||R_t||<=G sqrt(3t), first round directly. Define strict accumulator
clipping k_t=[-b_t-g_t]_+; distinguish from predictive clipping.
g_t=R_t-d_{t-1}R_{t-1}-k_t. Exact signed weighted ledger:

$$
\sum_{t=1}^T w_t g_t=w_TR_T-
\sum_{t<T}(w_{t+1}d_t-w_t)R_t-\sum_t w_t k_t.
$$

w_{t+1}d_t>=w_t since (1+1/t)^gamma>=1+1/t^alpha.
Each coordinate therefore has upper bound O(T^{gamma+1/2}).
This is an upper bound, not an absolute bound.

For comparator realization plan z, write z(I,a) for its sequence weight.
Perfect recall performance difference (PD), telescoping own behavioral
replacements with comparator own reach, gives

$$
D_t^x(z)=\sum_{I,a}z(I,a)g_t^x(I,a)=u(z,y_t)-u(x_t,y_t),
$$
$$
D_t^y(z)=\sum_{I,a}z(I,a)g_t^y(I,a)=u(x_{t+1},y_t)-u(x_{t+1},z).
$$

No division by zero own reach. sum_a z(I,a)<=1. Maximize the signed ledger
recursively over the sequence tree (choose max_a of local ledger plus
children's maxima). External regret R_i^ext=max_z sum w_t D_t^i(z)
has upper bound O(T^{gamma+1/2}). Simultaneous updates therefore give
O(T^-1/2) NashConv by standard bilinearity. Alternation needs more.

## 2. Alternating identity: exact, not a convergence proof

J_t^x=u(x_{t+1},y_t)-u(x_t,y_t);
J_t^y=u(x_{t+1},y_t)-u(x_{t+1},y_{t+1}).
Staggered realization averages Xplus=avg_w x_{t+1}, Ybar=avg_w y_t.
By expanding both external regrets,

$$
W_T NC(Xplus,Ybar)=R_x^{ext}+R_y^{ext}-\sum_t w_tJ_t^x.
$$

J_t^x-J_t^y=u(x_{t+1},y_{t+1})-u(x_t,y_t); weighted sums differ
by O(w_T) by summation by parts. Shifting Xplus to the code's
pre-update average costs O(w_T/W_T)=O(1/T).
Sufficient: liminf avg_w J^i>=0 for either player. Not necessary:
external regrets may be substantially negative. Last iterate is separate.

## 3. Local potential and nine-action theorem (audit requested)

V_t=Z_t-b_t, s_t=||Z_t||_1, j_t=<p_{t+1},g_t>.
Projection against d_t Z_t and centering give

$$
2(1+d_t)s_{t+1}j_t\ge
\|Z_{t+1}-d_tb_t\|^2-d_t^2\|V_t\|^2+
\|Z_{t+1}-d_tZ_t\|^2.
$$

Coordinatewise |Z_{t+1}-d_tb_t|>=(1+d_t)|V_{t+1}| (inspect clipping).
Set Psi_t=||V_t||^2/s_t. Then

$$
j_t\ge {1+d_t\over2}\Psi_{t+1}
-{d_t^2\over2(1+d_t)}{s_t\over s_{t+1}}\Psi_t+
L_t,\quad L_t={\|Z_{t+1}-d_t Z_t\|^2\over2(1+d_t)s_{t+1}}\ge0.
$$

For t>=2, b_t>=kappa_t Z_t where kappa_t=d_{t-1}/(1+d_{t-1}),
since g_{t-1}<=R_{t-1}. Thus
<Z_t,Z_{t+1}> >= d_t kappa_t ||Z_t||^2. For n actions,
||z||^2/(||z||_infty ||z||_1)>=2/(1+sqrt(n)) (normalize max to one,
minimize remaining equal coordinates by Cauchy).
Hence s_new/s>=2d_t kappa_t/(1+sqrt(n)). Negative coefficient tends
to (1+sqrt(n))/4, <=1 if n<=9, with summable discount error.

Bounded Psi argument: ||V_t||<=G, b_t<=(b_{t-1}+Z_t)/2.
Norm lower contraction ||Z_{t+1}||>=d_t kappa_t||Z_t||
implies ||Z_{t-k}||<=C_alpha 2^k||Z_t|| (summable discount losses).
Unroll b inequality k steps with ||b_{t-k}||<=s_{t-k}+G;
choose k about log2(G/s_t), or stop at first activation. Then
||b_t||=O(s_t(1+log(G/s_t))) at small mass,
Psi=O(s_t(1+log(G/s_t))^2); at large mass Psi<=G^2/s_t.
Before first positive prediction zero-initialized R=Z=0 and g=0
except activation; positive mass cannot collapse at later steps.
Activation has nonnegative improvement. Audit endpoints explicitly.

For n<=9, telescope bounded Psi with polynomial weights:
sum w_t j_t>=-O(w_T). Thus O(T^-1/2) average convergence in
matrix games if either player has <=9 actions, and asymmetric EFGs
if that player has <=9 actions per row and unit own reach at every row.
Not a general branching threshold; concentration ||p||^2/||p||_infty
>=1/2 also suffices for the limiting coefficient. L_t may sharpen it.

Other local bounds: H=[d_t Z_t+g_t]_+ has <g_t,H>>=0;
||Z_new-H||<=d_t||g_t-g_{t-1}|| by nonexpansiveness and
positive-part semigroup for same-sign increments. Consequently
[-j_t]_+<=d_t G||g_t-g_{t-1}||/s_new. Positive next prediction implies
g_t(a)>-d_tb_t(a)/(1+d_t), so [-j_t]_+<=||b_t||_infty/2.
Together these imply convergence if mean weighted feedback variation
vanishes at all rows of either player (small mass, intermediate mass,
large mass split). No dimension restriction.

## 3a. Collapse-cost theorem (principal unrestricted conditional result)

Audited in pdcfr-proof-audit.md B1. Per row I: Zhat_t is the played prediction,
Zhat_1:=0, s_t=||Zhat_t||_1, V_t=Zhat_t-b_t (V_1=0 for every R_0, since d_0=0),
e_t=<g_t,Zhat_{t+1}>, a_t=(1+d_t)/2, beta_t=d_t^2/(2(1+d_t)), r_t own reach.
Lemma 1: for ANY played history with <g_t,Zhat_t>=0,
e_t >= a_t||V_{t+1}||^2 - beta_t||V_t||^2 (+ movement term). No mass,
dimension or reach assumption. Lemma 2: s_{t+1}=0 only before first activation,
where g_t=0; afterwards mass stays positive.
With om_t(I)=w_t r_{t+1}(I)/s_{t+1}(I) (0 if s_{t+1}=0 or r_{t+1}=0):

$$
\sum_t w_tJ_t^i\ge-\Gamma_T^i,\quad
\Gamma_T^i=\sum_{t\ge2}\sum_I[\beta_t\omega_t(I)-a_{t-1}\omega_{t-1}(I)]_+\|V_t(I)\|^2,
$$

hence NC(Xplus,Ybar) <= O(T^-1/2) + min_i Gamma_T^i/W_T. A term is positive iff
(w_t/w_{t-1})(r_{t+1}/r_t)(s_t/s_{t+1}) > theta_t=(1+d_{t-1})(1+d_t)/d_t^2.
theta_t -> 4 but is not monotone (theta_2=3.976); the effective reach x mass
threshold is 4(1-gamma/t+O(t^-2+t^-alpha)), only asymptotically fourfold.
Normalization collapse needs s_t <~ 8||g_t^-||_1 (s_{t+1}>=d kappa s_t-(1+d)||g^-||_1).
Sections 3 (n<=8 strictly; n=9 needs bounded Psi) and 4 (reach part) are corollaries.
Measured Gamma/W is negligible on KP3, KP13, Leduc, LD6 (audit B3).
Unrestricted convergence <=> showing Gamma=o(W_T) via game coupling: OPEN.

## 4. Extensive-form activation debt

PD gives J_t=sum_I r_new(I) j_t(I), r own reach.
Phi_t=sum_I r_t(I)Psi_t(I) yields
J_t>=Delta Phi+sum r_new L_t-A_t-E_t with
A_t=sum_I (r_new-r_old)Psi_t(I), E summable discount error.

Factor product difference along own sequences (new ancestor factors,
old descendant factors):
A_t=sum_K r_new(K)<Delta p(K),D(K)> where D(K,a) sums downstream
Psi weighted by intervening old own probabilities, without division.
A_t<=1/2 sum r_new ||Delta p||_1 span(D).
With h=Z_new-d_t Z, Dtilde=D-<p,D>1, Delta p dot D=h dot Dtilde/s_new.
Complete square to bound A_t-sum r_new L_t by
sum r_new(1+d_t)||Dtilde||^2/(2s_new).
Pointwise credit domination for arbitrary D fails:
b=Z=(1,1), g=(epsilon,-epsilon), D=(c,0) in undiscounted case gives
activation c epsilon vs movement credit epsilon^2.
Not a game witness. Conditional convergence for <=9 rows if the
weighted span bound vanishes, e.g. growing mass at nonterminal rows
(||Delta p||_1<=min(2,6 sqrt(n)G/s_new)).
Can select either player's proof potential on square-index blocks;
weighted switching penalty O(T^{gamma+1/2}). Sufficient if sum of
positive parts of smaller block residual debts is o(W_T). Unproved generally.

## 5. Periodic local obstructions, not coupled counterexamples

Here r_t is BEFORE-update accumulator, v_t=r_{t+1}-r_t,
z_t=[2r_t-r_{t-1}]_+ (undiscounted). g_t=v_t-k_t; k_t>=0
only at r_new=0. Necessary <z_t,v_t>>=0. Choosing g=v if centered
is valid. Scalar cyclic energy
sum v_t z_t=-1/2 sum v_t^2+sum v_t h_{t-1}, h_{t-1}=z_t-r_t
has sign of preceding increment and no larger magnitude.
Prior sign-run analysis excludes nonconstant periods 2–4 and
classifies period 5 up to rotation/scale as (0,a,2a,2a,a);
**audit entire sign-pattern classification**, including reversal,
zeros and clipping equality. The explicit five-cycle is valid:
v=(a,a,0,-a,-a), z=(0,2a,3a,2a,0).
Five cyclic copies yield centered feedback and mass 7a.
Add arbitrary K debt to final phase, where current/next prediction zero.
For a=1 scale by 1/(1+K); bounded feedback, near-unit clipping and
arbitrarily small reactivation incentive. Local debt amortization fails.

Six-phase witness:
| a | q | r_0..r_5 |
|---|---:|---|
| A | 50 | 3,0,2,5,6,6 |
| B | 47 | 3,2,3,5,6,6 |
| C | 83 | 5,5,6,6,5,5 |
| D | 77 | 6,6,5,3,0,3 |
| E | 20 | 6,6,6,3,0,3 |

Scale rows by sqrt(q). Sum q*v*z=0 phasewise; improvement numerators
(-47,861,1704,347,1746,2619). Add copy rolled one phase, scaled 0.1.
Replicate A in each copy N times with scale 1/sqrt(N), preserving
quadratic contributions while increasing mass by sqrt(N). Next-mass
patterns (0,4,8,7,6,0) and (0,0,4,8,7,6) vanish together only at phase 0.
Its numerator -20.81 stays negative, other normalized improvements
vanish as N->infty. Finite N therefore suffices for strictly negative
cumulative local improvement. This precludes universal bounded local
telescoping potentials for arbitrary centered feedback in all dimensions.
No strict debt when g=v. No proof of realization by fixed zero-sum game,
actual discount schedule or zero initialization. Prior chat numerical
LP/interval claims are NOT relied on; verify with companion script.

## 6. Temporal integrability and embedding

Prescribed periodic matrix policies X=[x_s],Y=[y_t]; U_st=x_s^T M y_t.
Coupled feedback implies
C_st=<x_s,g_t^x>+<y_t,g_{s-1}^y>=U_{s,s-1}-U_tt.
All rectangular mixed differences vanish. Full-column-rank X,Y:
condition sufficient. If C_st=a_s-b_t, set F_t=g_t^x+b_t 1,
H_s=-g_{s-1}^y+a_s 1. Then X^T F=H^T Y and
M=F Y^dagger+(X^dagger)^T H^T(I-Y Y^dagger) realizes both.
Rank-deficient case needs kernel consistency too.
For centered increments, admissible debts at zero current prediction
and zero next accumulator; rectangular feasibility is linear in debts
for fixed policies. Cyclic correlations A_h=sum_t <x_{t+h},g_t^x>,
B_h=sum_t <y_{t+h},g_t^y> satisfy A_h+B_{1-h}=J=sum J_t.
Every permutation pi has sum_s C_{s,pi(s)}=J.
Replace g by v=g+k, get C_hat>=C, J<=min_pi sum C_hat;
slack exactly equals clipping exposed by rematching. Upper bound on J,
NOT lower. For identical six-period witness use lag 4 and 3;
companion script verifies exclusion for all relative rotations.
General EFG replace inner products by PD functionals with comparator
realization plans. Arbitrary finite block s=a+1..b+1,t=a..b and
v_t=R_t-d_{t-1}R_{t-1}: every bijection has true payoff sum J_B.
Weighted version is transport with equal temporal marginals.

## 7. Global clipping ledger (strongest exact reduction)

Let G_T=avg_w g_t, c_T=avg_w k_t coordinatewise. Telescoping
R_t-R_{t-1} costs O(T^-1/2) after normalization by W_T.
Discount correction avg_w(1-d_{t-1})R_{t-1}=O(T^-1/2) for alpha>1.
Therefore uniformly across the finite game

$$
G_T=-c_T+O(T^{-1/2}).
$$

Define C_i(z)=sum z(I,a)c_T^i(I,a). PD and uniformity over comparator
polytope give the exact asymptotic characterization

$$
NC(Xplus,Ybar)=\sum_i[C_i(\bar z_i)-\min_{z\in X_i} C_i(z)]
+O(T^{-1/2}).
$$

Also avg_w J=-sum_i C_i(bar z_i)+O(T^-1/2) by PD and bilinearity.
These identities bypass activation debt and include divergent accumulators.
They express, not prove, convergence. Recursively m_I=min_a
[c_I(a)+sum_child m_J], reduced cost lambda_I(a)=c_I(a)+sum_child m_J-m_I.
Then C_i(z)-min C_i=sum z(I,a)lambda_I(a). Thus convergence iff
average realization weights times reduced clipping costs vanish.
Negative J alone is insufficient because minimum clipping cost may be positive.

## 8. Support turnover and temporal exposure

For a block B=[a,b], let zbar_B be staggered weighted averages within it.
Exact PD identity J_B=sum_i sum_t w_t D_t^i(zbar_B).
Replace feedback by increment minus debt. With
M_B=sum_{i,I} max_{a-1<=t<=b} ||R_t(I)||_infty,
K_B=sum_i sum_t w_t <zbar_B^i,k_t^i>,
summation by parts, discarding positive discount corrections, gives
J_B>=-w_b M_B-K_B.
If all supports stable INCLUDING endpoints, K_B=0: strict clipping
zeros next prediction, which cannot collapse after first activation.
Handle never-activated zero rows separately (g=0).
S_T rounds of support changes, M_T global envelope, |u|<=U imply
NC<=O(T^-1/2)+O(((S_T+1)M_T+US_T)/T).
Thus bounded mass with S_T=o(T) or general mass with S_T=o(sqrt(T))
suffices. Arbitrary partition gives sum_B(w_b M_B+K_B)/W_T error.
For bounded M, define E_T(h)=avg_w sum_i <z_{t+h}^i,k_t^i>
(valid indices only), z_t^x=x_{t+1},z_t^y=y_t. Average fixed-length
L block partitions over offsets; weights asymptotically uniform
inside fixed blocks. Then
NC_T<=M/L+(1/L)sum_{|h|<L}(1-|h|/L) E_T(h)+o(1).
Vanishing every fixed-lag exposure suffices by L->infty.
Nonconvergence with bounded mass requires some positive limsup
fixed-lag exposure. Not necessary for convergence.

## 9. Stationary limiting measures (candidate framework; formal audit)

Compactify each accumulator coordinate R/(1+R), retain p,g,k explicitly.
Use polynomial-weighted occupations of two-sided shifted trajectories,
arbitrary padding for finite initial segment; diagonal subsequence in
compact product. Shift invariance follows from boundary/weight variation
O(w_T/W_T). Discount correction tends to zero by section 1.
Normalization discontinuous at zero: retain closed relation Z=s p,
do not impose uniform fallback on limiting zero mass. Small mass bounds
control negative improvement there. Infinite coordinate stays infinite
under bounded increments; if any coordinate infinite at a row, normalized
policy frozen over finite shifts, supported only on infinite coordinates.
Strict clipping zero on infinite coordinates. Formalize using limiting
relations, not arithmetic infinity minus infinity.

In each ergodic component omega, finite rows have stationary
g=Delta R-k. Even without integrability truncate R at L and use bounded
increments/dominated convergence to obtain E[g|omega]=-E[k|omega].
Frozen rows contribute zero PD for comparators with frozen behavior.
Let z_i^omega be mean realization plan, c_i^omega=E[k|omega].
Component mean J=-sum <z_i^omega,c_i^omega>: use PD with frozen
comparator at infinite rows and zero clipping on its support.
Global ledger implies E[J]=-sum <E z_i^omega,E c_i^omega>.
Therefore combined covariance cancellation
sum <E z,E c>=E sum <z,c>.
With Delta_i^omega=<z_i^omega,c_i^omega>-min_{z in FULL X_i}<z,c_i^omega>
and Lambda_i=min_z<z,E c>-E min_z<z,c> >=0 (concavity),

$$
NC(\bar x,\bar y)=E_\omega[\Delta_x^\omega+\Delta_y^\omega]
-\Lambda_x-\Lambda_y.
$$

Thus full-game clipping optimality of all attainable stationary components
would suffice; restricted-game optimality alone is NOT enough.
Nonconvergence forces component with negative mean J, hence both players
have active finite rows (if either realization plan constant, stationarity
gives mean J=0). This is a necessary condition, not a counterexample.

Undiscounted unnormalized local energy from section 3:
4<g,Z_new>>=4||V_new||^2-||V||^2+||Z_new-Z||^2.
Stationarity gives E[s_new j]>=3/4 E||V||^2+1/4 E||Z_new-Z||^2>=0
when the expectation exists; audit integrability or truncate.
If bounded mass and E[j]=-eta, Cov(s_new,j)>=eta E[s_new]+energy.
General EFG actual weight is own reach r_new, not mass s_new.
If r_new proportional to s_new at every active row of either player,
nonnegative mean J forces zero combined realized clipping, sufficient
for convergence (under stationary framework). This is conditional only.

## 10. Candidate modifications and wider proof roadmap

Do not substitute modifications for a proof of the original algorithm.
Monotone prediction candidate: after original accumulator update take
b=d_t R_t, z=[b+g]_+. If z dot g<0, increase lambda>=1 until
[b+lambda g]_+ dot g=0 (piecewise linear monotone root).
Equivalently projection onto nonnegative cone intersect {z:g dot z>=0}
when correction needed. Zero prediction fallback retain old policy.
Ensures local j>=0, hence global J>=0. Need independently audit
ordinary regret potential for corrected prediction (distance to b
bounded by G via contraction of distance to halfspace, candidate).
Half prediction / discount-consistent variant: scale R by a_t with
a_{t+1}=a_t/d_t for t>=1; bounded product for alpha>1. Standard prediction
in scaled coordinates has changing coefficient; half prediction
[d_t R_t+0.5 d_t g_t]_+ gives exact half coefficient on scaled feedback.
Do not import normal-form alternating or regularized simultaneous
results as unrestricted EFG results. Literature leads:
Xu et al., IJCAI 2024 weighted CFR/OOMD; Nguyen et al.,
arXiv:2611.02521 (alternating regret matching); OpenReview 2u0MFYC5BB
(parameter-free regularized/perturbed CFR, simultaneous theorem).
Check original papers and assumptions before citation.

Full-depth procedural equivalence is separate (PRs #67/#73/#83):
induct on recursive counterfactual backup, then same frozen row updates,
same clocks/averaging. Depth-limited handoff must average complete
realization plans actually used, not resolve at average belief.
Zero-range CFVs discontinuous; ordinary ranged gap does not bound
conditional errors. Exact unchanged-problem resume is distinct from
heuristic transfer; approximate feedback needs explicit error budget,
selective skips must account for omitted regret, no free pruning on low
own reach. Iterative deepening, corrective re-search, bounded memory and
last-iterate convergence are separate open milestones. See #83/#84.

## 11. Handoff priorities

A. Independently audit sections 1–9, correct every indexing/sign/endpoint
error, mark theorem/conditional theorem/obstruction/conjecture separately.
B. Run companion witness; independently audit five-period classification.
Search for two different compatible harmful cycles using rectangular
constraints (LP for fixed trajectories, nonlinear search for both).
Use exact or interval certificates, not solver status alone.
Positive Nash gap, not just negative J, is the target. An undiscounted
warm-state cycle is not a zero-start discounted counterexample.
C. Attack stationary minimum-cost complementarity via coupled feedback,
or construct an attainable counterexample. Consider arbitrary dimensions
and EFGs; no assumption of nine actions, stable support or bounded regrets.
D. If unrestricted theorem fails, isolate weakest modification with proof.
Keep experiments separate from S2/S3, no production optimizer changes.
Report precise assumptions, counterexamples and failed proof attempts.
