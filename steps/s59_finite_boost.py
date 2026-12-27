"""S59 -- Spacetime-magnetic term for a FINITELY boosted hypersurface (Sec. IV B).

Claim: "for finite boosts of the hypersurface, which mix hfrak_00 and hfrak_ij with the spacetime-magnetic
components hfrak_j0, this particular spin-connection contribution is modified or even vanishes".  The rest of the sentence, that the
complete physical effect is redistributed among the remaining terms, is not tested here.
Setup: Minkowski + eps hfrak (symmetric generic functions), symmetric-gauge laboratory vierbein E = 1 - eps eta hfrak/2, foliation
c t = nbar_I x^I with the finite boost nbar = (17/8, -15/8, 0, 0) (rapidity with rational half-angle data, T^{-1}_0 = 5/4 + 3/4 g^0 g^1).
L_sm = (i hbar c/2) N chibar{Gamma^(chi)_mu, gamma_chi^mu} chi computed to O(eps) with the exact T_{gamma0}(E^(n)(x)) (C^+ formula, Sec. III),
Gamma^(chi) = T Gamma T^-1 + T d T^-1 (S35 g / S37).
Tests:
 (1) 'modified': with laboratory hfrak_0j = 0 the term is nonzero for the boosted foliation (it vanishes for the lab constant-time one).
 (2) Comparison with the constant-time result of S41 written in comoving coordinates x' = Lbar x (hfrak' = Lbar^-T hfrak Lbar^-1):
     the two chi frames (lab vierbein boosted by T_{gamma0}, and comoving symmetric-gauge vierbein boosted by its own T) both satisfy the
     Schwinger time gauge, so they differ by a local spatial rotation R = 1 + eps r(x) (Thomas-Wigner).  Expected and tested:
        L_sm(lab, boosted foliation) = L_sm(comoving, constant time) + (i hbar c/2) gamma^0 sum_mu { S d_mu S^-1, gamma_chi^mu(0) },
     S the spinor image of R.  This is an exact algebraic check at O(eps), with R and S computed, not assumed.
 (3) 'or even vanishes': for a metric with hfrak'_{j0} = 0 in comoving coordinates the term vanishes for the boosted foliation, although the
     laboratory constant-time term of the same metric does not.
"""
import sys, os
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # repository root (common.py)
sys.path.insert(0, ROOT)
from common import gamma, eta, IDX, I4, comm, acomm, Ledger, gamma_world, christoffel, spin_connection_paper, gamma5
import sympy as sp
from sympy import Matrix, Rational, zeros, symbols, I as iu
from sympy.matrices import MatrixBase


def exact(z):
    z = sp.expand(z)
    if z == 0:
        return sp.Integer(0)
    return sp.expand(sp.numer(sp.together(z)))


def iszero(z):
    if isinstance(z, MatrixBase):
        return all(exact(w) == 0 for w in z)
    return exact(z) == 0


L = Ledger("S59", "Finite boost of the hypersurface in the spacetime-magnetic term (Sec. IV B)")
CTRL = {"KILLED": 0, "SURVIVED": 0}


def chk(label, z):
    return L.check(label, z, simp=exact)


def ctrl(label, z):
    L.n += 1
    v = "SURVIVED" if iszero(z) else "KILLED"
    CTRL[v] += 1
    if v == "SURVIVED":
        L.fails += 1
    print(f"  [CTRL {v}] {label}")


eps = symbols("eps")
X = symbols("x0:4", real=True)
hbar, c = symbols("hbar c", positive=True)
hf = Matrix(4, 4, lambda i, j: sp.Function(f"h{min(i, j)}{max(i, j)}")(*X))


def on(z, k):
    if isinstance(z, MatrixBase):
        return z.applyfunc(lambda w: on(w, k))
    return sp.diff(z, eps, k).subs(eps, 0) / sp.factorial(k) if k else sp.sympify(z).subs(eps, 0)


def trunc(M):
    return on(M, 0) + eps * on(M, 1)


g = eta + eps * hf
ginv1 = eta - eps * eta * hf * eta
E = sp.eye(4) - eps * Rational(1, 2) * eta * hf
chk("E eta E^T = g^{mu nu} at O(eps)", on(E * eta * E.T - ginv1, 1))
Gam = christoffel(g, ginv1, X)
om = spin_connection_paper(E, g, Gam, X)
om1 = [[[sp.expand(on(om[m][I][J], 1)) for J in IDX] for I in IDX] for m in IDX]
G1 = [sum((om1[m][I][J] * comm(gamma[I], gamma[J]) / 8 for I in IDX for J in IDX), zeros(4)) for m in IDX]
gam = gamma_world(E)
nab = Matrix.vstack(*[on(sp.diff(gam[nn], X[mm]) + sum((Gam[nn][mm][l] * gam[l] for l in IDX), zeros(4)) + comm(eps * G1[mm], gam[nn]), 1)
                      for mm in IDX for nn in IDX])
chk("invariant: nabla_mu gamma^nu = 0 at O(eps), all 16 (mu,nu)", nab)


def Lambda_explicit(En):
    """M[I, J] = Lambda_J^I from the explicit components of Sec. III (algebraic in E^(n), no square roots)."""
    E0n, Ev = En[0], [En[1], En[2], En[3]]
    Mb = zeros(4)
    Mb[0, 0] = E0n
    for j in range(3):
        Mb[0, j + 1] = -Ev[j]
        Mb[j + 1, 0] = eta[j + 1, j + 1] * Ev[j]
        for i in range(3):
            Mb[i + 1, j + 1] = (1 if i == j else 0) - Ev[j] * Ev[i] * eta[i + 1, i + 1] / (E0n + 1)
    return Mb


def T_of(En):
    """T^{-1} = C^+_I g^0 g^I (Sec. III) and T = C0 - C_i g^0 g^i, truncated at O(eps)."""
    E0n, Ev = En[0], [En[1], En[2], En[3]]
    Emag = sp.sqrt(sum(v**2 for v in Ev))
    C0 = sp.sqrt((E0n + 1) / 2); Cm = sp.sqrt((E0n - 1) / 2)
    Cv = [-Cm * v / Emag for v in Ev]
    Tinv = C0 * I4 + sum((Cv[i] * gamma[0] * gamma[i + 1] for i in range(3)), zeros(4))
    T = C0 * I4 - sum((Cv[i] * gamma[0] * gamma[i + 1] for i in range(3)), zeros(4))
    return trunc(T), trunc(Tinv)


# ----------------------------------------------------------------------------- boosted foliation, lab vierbein
nbar = Matrix([Rational(17, 8), Rational(-15, 8), 0, 0])
chk("nbar_I nbar_J eta^IJ = 1", (nbar.T * eta * nbar)[0, 0] - 1)
Nb = 1 / sp.sqrt((nbar.T * ginv1 * nbar)[0, 0])
n_lo = Nb * nbar
En = E.T * n_lo
T, Tinv = T_of(En)
chk("zeroth order T^-1 = 5/4 + (3/4) gamma^0 gamma^1", on(Tinv, 0) - (Rational(5, 4) * I4 + Rational(3, 4) * gamma[0] * gamma[1]))
chk("T T^-1 = 1 and T n_mu gamma^mu T^-1 = gamma^0 through O(eps)",
    Matrix.vstack(on(T * Tinv - I4, 0), on(T * Tinv - I4, 1), on(T * sum((n_lo[m] * gam[m] for m in IDX), zeros(4)) * Tinv - gamma[0], 0),
                  on(T * sum((n_lo[m] * gam[m] for m in IDX), zeros(4)) * Tinv - gamma[0], 1)))
gam_chi = [T * gam[m] * Tinv for m in IDX]
Gchi = [T * (eps * G1[m]) * Tinv + T * sp.diff(Tinv, X[m]) for m in IDX]
Msm = (iu * hbar * c / 2) * Nb * gamma[0] * sum((acomm(Gchi[m], gam_chi[m]) for m in IDX), zeros(4))
chk("O(eps^0) part of L_sm vanishes", on(Msm, 0))
M1 = on(Msm, 1).applyfunc(sp.expand)

# (1) modified
M1_noGM = M1.xreplace({hf[0, j]: 0 for j in (1, 2, 3)}).doit()
target_lab_noGM = zeros(4)                                     # S41 constant-time result with lab hfrak_j0 = 0
ctrl("(1) 'modified': with lab hfrak_0j = 0 the boosted-foliation term equals the lab constant-time value 0", M1_noGM - target_lab_noGM)

# (2) comoving coordinates x' = Lbar x, Lbar^0_nu = nbar_nu
gb, bgb = Rational(17, 8), Rational(15, 8)
Lbar = Matrix([[gb, -bgb, 0, 0], [-bgb, gb, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
Linv = Lbar.inv()
chk("Lbar Lorentz and x'^0 = nbar_I x^I", Matrix.vstack(Lbar.T * eta * Lbar - eta, Lbar[0, :] - nbar.T))
hp = Linv.T * hf * Linv                                          # hfrak'_{mu nu}
dprime = lambda f, i: sum(Linv[al, i] * sp.diff(f, X[al]) for al in IDX)
pred = sum((iu * hbar * c / 4 * comm(gamma[i], gamma[j]) * (-dprime(hp[j, 0], i) / 2) for i in (1, 2, 3) for j in (1, 2, 3)), zeros(4))
resid = (M1 - pred).applyfunc(sp.expand)      # value (exact() is a zero test only: it returns a rescaled numerator)
L.note(f"naive covariance (lab result == S41 formula in comoving coordinates): {iszero(resid)}")
# the two chi frames and their relative rotation
Ep = trunc(Lbar * E * Linv)                                       # comoving symmetric-gauge vierbein E'[mu', I]
chk("E' = Lbar E Lbar^-1 is the comoving symmetric-gauge vierbein 1 - eps eta hfrak'/2", Ep - (sp.eye(4) - eps * Rational(1, 2) * eta * hp))
np_lo = Linv.T * n_lo                                             # n'_mu' = (Linv)^nu_mu' n_nu
chk("comoving normal n'_mu = N delta^0_mu (constant-time foliation in x')", np_lo - Matrix([Nb, 0, 0, 0]))
Enp = Ep.T * np_lo
chiE_lab = trunc(E * trunc(Lambda_explicit(En)))
chiE_p = trunc(Ep * trunc(Lambda_explicit(Enp)))
P0, P1 = on(chiE_p, 0), on(chiE_p, 1)
P0i = P0.inv()
chiE_p_inv = P0i - eps * P0i * P1 * P0i
Rm = trunc(chiE_p_inv * Lbar * chiE_lab)                          # Lbar chiE_lab = chiE_p R
chk("relative frame R = 1 at O(eps^0) (zeroth-order frames coincide)", on(Rm, 0) - I4)
R1 = on(Rm, 1).applyfunc(sp.expand)
chk("R1 has no boost part (R1[0,:] = R1[:,0] = 0): both frames are in Schwinger time gauge", Matrix.vstack(R1[0, :], R1[:, 0].T))
chk("R1 spatial block antisymmetric: a local rotation", R1[1:, 1:] + R1[1:, 1:].T)
L.note(f"Thomas-Wigner rotation generator R1 (spatial block) = {[[sp.factor(R1[i, j]) for j in (1, 2, 3)] for i in (1, 2, 3)]}")
# spinor image: [s, gamma^J] = sum_K R1[J, K] gamma^K  for  S gamma^J S^-1 = R[J,K] gamma^K  (S = 1 + eps s)
cs = symbols("s12 s13 s23")
s_sp = cs[0] * comm(gamma[1], gamma[2]) + cs[1] * comm(gamma[1], gamma[3]) + cs[2] * comm(gamma[2], gamma[3])
eqs = []
for J in IDX:
    eqs += list(comm(s_sp, gamma[J]) - sum((R1[J, K] * gamma[K] for K in IDX), zeros(4)))
sol = sp.solve([sp.expand(e_) for e_ in eqs if e_ != 0], cs, dict=True)
chk("spinor rotation s solving [s, gamma^J] = R1[J,K] gamma^K exists", len(sol) == 1)
s_sp = s_sp.xreplace(sol[0])
gam_chi0 = [on(gm, 0) for gm in gam_chi]
delta = (iu * hbar * c / 2) * gamma[0] * sum((acomm(-sp.diff(s_sp, X[m]), gam_chi0[m]) for m in IDX), zeros(4))
chk("(2) L_sm(lab, boosted foliation) = S41 result in comoving coordinates + (i hbar c/2) g^0 sum{S d S^-1, gamma_chi(0)}  (Wigner gauge term)",
    resid - delta)
ctrl("control: residual without the Wigner gauge term", resid)
ctrl("control: Wigner term with the opposite sign", resid + delta)
# diagnostic: compute both chi frames' L_sm directly in lab coordinates through Eq.(modSpin) (no S41 formula, no S35g form)
def Lsm_modspin(Fr, tag):
    Fr = trunc(Fr)
    omF = spin_connection_paper(Fr, g, Gam, X)
    GF = [sum((on(omF[m][I][J], 1) * comm(gamma[I], gamma[J]) / 8 for I in IDX for J in IDX), zeros(4)) for m in IDX]
    gF0 = gamma_world(on(Fr, 0))
    chk(f"[{tag}] frame is orthonormal: Fr eta Fr^T = g^{{mu nu}} at O(eps)", on(Fr * eta * Fr.T - ginv1, 1))
    chk(f"[{tag}] zeroth-order connection vanishes (constant frame)", Matrix.vstack(*[sum((on(omF[m][I][J], 0) * comm(gamma[I], gamma[J]) for I in IDX for J in IDX), zeros(4)) for m in IDX]))
    return ((iu * hbar * c / 2) * gamma[0] * sum((acomm(GF[m], gF0[m]) for m in IDX), zeros(4))).applyfunc(sp.expand)


M_lab_ms = Lsm_modspin(chiE_lab, "lab chi frame")
chk("[diag] lab chi frame: modSpin route reproduces M1 (T Gamma T^-1 + T dT^-1 route)", M_lab_ms - M1)
M_p_ms = Lsm_modspin(Linv * chiE_p, "comoving chi frame in lab coords")
chk("[diag] comoving chi frame computed in lab coordinates == S41 formula in comoving coordinates (pred)", M_p_ms - pred)
chk("[diag] difference of the two frames == Wigner gauge term delta", M_lab_ms - M_p_ms - delta)
dd = (M_lab_ms - M_p_ms - delta).applyfunc(sp.expand)
basis = {"1": I4, "g5": gamma5, **{f"g{I}": gamma[I] for I in IDX}, **{f"g{I}g5": gamma[I] * gamma5 for I in IDX},
         **{f"[g{I},g{J}]": comm(gamma[I], gamma[J]) for I in IDX for J in IDX if I < J}}
for nm, B in basis.items():
    coef = sp.together(sp.expand((dd * B.inv()).trace() / 4))
    if not iszero(coef):
        L.note(f"[diag] residual component along {nm}: {sp.factor(coef)}")
g5 = (delta * gamma5).trace() / 4
L.note(f"gamma^5 coefficient of the Wigner term (from spatial gradients of r): {sp.factor(sp.together(sp.expand(g5)))}")
L.note(f"Wigner term has a [gamma^i,gamma^j] (spin-rotation) part from n^mu d_mu r: {not iszero(delta - g5 * gamma5)}")

# (3) 'or even vanishes': the Wigner generator is sourced by the comoving gravito-magnetic potential hfrak'_{j0}
kap = symbols("kappa")
solk = sp.solve([sp.expand(R1[1, j] + kap * hp[j, 0]) for j in (2, 3)], kap, dict=True)
chk("(3) R1[1,j] = -kappa hfrak'_{j0} (j = 2,3) for one rational kappa  (Wigner rotation sourced by hfrak'_{j0})", len(solk) == 1 and solk[0][kap].is_Rational)
L.note(f"kappa = {solk[0][kap] if solk else None}")
solh = sp.solve([hp[j, 0] for j in (1, 2, 3)], [hf[0, 1], hf[0, 2], hf[0, 3]], dict=True)[0]
chk("(3) hfrak'_{j0} = 0 imposed via lab hfrak_0j (solved):  hfrak'_{j0} vanish", Matrix([hp[j, 0].xreplace(solh) for j in (1, 2, 3)]))
M1_v = M1.xreplace(solh).doit()
chk("(3) with hfrak'_{j0} = 0 (comoving source without gravito-magnetic potential) L_sm vanishes for the boosted foliation", M1_v)
lab_ct = sum((iu * hbar * c / 4 * comm(gamma[i], gamma[j]) * (-sp.diff(hf[j, 0], X[i]) / 2) for i in (1, 2, 3) for j in (1, 2, 3)), zeros(4))
ctrl("(3) control: for the same metric the LAB constant-time term (S41) vanishes too", lab_ct.xreplace(solh).doit())

print(f"  controls: {CTRL}")
L.finish()
