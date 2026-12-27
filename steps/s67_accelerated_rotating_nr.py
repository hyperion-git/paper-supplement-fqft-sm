"""S67 -- Accelerated and rotating observer: non-relativistic limit via Eq. (NR), leading to Eq. (InertialNR); exact in a and Omega;
Hamiltonian-picture cross-checks; all-orders (exact Foldy-Wouthuysen) structure.  Setting, frame and H of S66.

Claims:
 (d) With kappa = N, E_chi = i hbar (Dfrak_0/N + chiE^i_0 Dfrak_i) gamma^0, O_chi = i hbar chiE^i_khat Dfrak_i gamma^khat (Cartesian
     Eulerian frame, chiE^i_khat = delta, chiE^i_0 = n^i = -(Omega x y)^i/(cN)), single-arrow products = ordinary compositions:
       H^NR = beta[N m c^2 + (1/2m) p.N p + (hbar/(4 m c^2)) Sigma.(a x p)] - Omega.(L + S)   up to a spatial divergence,
     upper block m c^2 + m a.y + (1/2m) p.(1 + a.y/c^2) p + (hbar/(4 m c^2)) sigma.(a x p) - Omega.(L + S).
     S43 odd remainder: odd and a divergence.  Boost part of Gamma_0 drops.  Generic lapse: extra -(hbar^2/8m) beta lap N (zero here).
     Cross-checks: (i) e^X H e^-X with the manuscript's generator X = beta alpha.p/(2mc) on the S66 operator, exact operator identities;
     (ii) textbook FW formula (E incl. beta m a.y) to first order in a.
 (e) (i) a = 0 exact (S64); [Omega.J, H_0] != 0 for a not parallel to Omega.  (ii) {i gamma^5 beta, H_0} = 0; H_0^2 exactly; H_0^2 not
     even; Eriksen-type route via U1 = (1 + i gamma^5)/sqrt 2; H'^2 even; beta sqrt(H'^2) expanded to O(1/m^2); its O(1/m) form related to
     (d) by the even unitary exp(-i Sigma.p/(2mc)).
Method: spinor components chi_a(x0, y), chi*_a(x0, y) independent sympy Functions; densities with up to second derivatives; "equal up to a
total derivative" decided by the Euler operator (S64).  Hamiltonian-picture checks: operators applied to a generic 4-spinor function
f(y), exact expand.  Rational generic a = c^2 alpha, Omega = c omega (not parallel); y symbolic.  No simplify, no floats, no nsimplify.
"""
import os
import sys
import time

T0 = time.time()
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets53 import Ledger3                                                # noqa: E402
from common import (gamma, gamma5, eta, IDX, I4, comm, acomm, christoffel, spin_connection_paper, Gamma_spinor,   # noqa: E402
                    sigma_x, sigma_y, sigma_z)
import sympy as sp                                                         # noqa: E402
from sympy import Matrix, Rational, zeros, eye, symbols, sqrt, I as iu     # noqa: E402

L = Ledger3("S67", "accelerated + rotating frame: Eq. (NR) exact in a, Omega; BCH and textbook FW cross-checks; exact FW structure")

hbar, c, m = symbols("hbar c m", positive=True)
x0, y1, y2, y3 = symbols("x0 y1 y2 y3", real=True)
coords = [x0, y1, y2, y3]
Y = (y1, y2, y3)
Yv = Matrix(Y)
SP = (1, 2, 3)
g0m = gamma[0]
beta = g0m
alpha_D = [None] + [g0m * gamma[k] for k in SP]
Sig = [None] + [sp.diag(s_, s_) for s_ in (sigma_x, sigma_y, sigma_z)]
sig2 = [None, sigma_x, sigma_y, sigma_z]
Z41 = zeros(4, 1)
Z14 = zeros(1, 4)
LC = sp.LeviCivita


def Z(x):
    if isinstance(x, (list, tuple)):
        return all(Z(w_) for w_ in x)
    if hasattr(x, "applyfunc"):
        return all(Z(w_) for w_ in x)
    e_ = sp.expand(x)
    if e_ == 0:
        return True
    return sp.expand(sp.numer(sp.together(e_))) == 0


def cross(u, v):
    return Matrix([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])


# ============================================================================= background (S66, constant generic data)
al_c = Matrix([Rational(1, 5), Rational(-2, 7), Rational(1, 3)])      # a/c^2
om_c = Matrix([Rational(2, 9), Rational(1, 4), Rational(-3, 10)])     # Omega/c
Nf = 1 + (al_c.T * Yv)[0, 0]
w = cross(om_c, Yv)                                                   # (Omega x y)/c
g = zeros(4)
ginv = zeros(4)
g[0, 0] = Nf**2 - (w.T * w)[0, 0]
ginv[0, 0] = 1 / Nf**2
for i in range(3):
    g[0, i + 1] = g[i + 1, 0] = -w[i]
    g[i + 1, i + 1] = -1
    ginv[0, i + 1] = ginv[i + 1, 0] = -w[i] / Nf**2
    for j in range(3):
        ginv[i + 1, j + 1] = -(1 if i == j else 0) + w[i] * w[j] / Nf**2
assert Z(g * ginv - eye(4))
Gam = christoffel(g, ginv, coords)
n_up = ginv * Matrix([Nf, 0, 0, 0])
E_eul = zeros(4)
E_eul[:, 0] = n_up
for k in SP:
    E_eul[k, k] = 1
om_ = spin_connection_paper(E_eul, g, Gam, coords)
om_ = [[[sp.cancel(om_[mu][a][b]) for b in IDX] for a in IDX] for mu in IDX]
Gs = Gamma_spinor(om_, +1)
Gs = [G_.applyfunc(sp.cancel) for G_ in Gs]
G0_rot = sum((om_[0][i][j] * comm(gamma[i], gamma[j]) / 8 for i in SP for j in SP), zeros(4))
G0_boost = Gs[0] - G0_rot
L.check("background (S66): Gamma^(chi)_k = 0 (k spatial), Gamma^(chi)_0 = -(i/2) omega.Sigma + (1/2) alpha_j gamma^0 gamma^j (constant)",
        all(Z(Gs[k]) for k in SP) and Z(G0_rot + iu / 2 * sum((om_c[k - 1] * Sig[k] for k in SP), zeros(4)))
        and Z(G0_boost - sum((al_c[j - 1] * g0m * gamma[j] for j in SP), zeros(4)) / 2))
Omv = [c * om_c[k] for k in range(3)]                                 # Omega
gN = [al_c[k] for k in range(3)]                                      # grad N = a/c^2

chi = Matrix([sp.Function(f"chi{a}")(*coords) for a in range(4)])
wst = Matrix([sp.Function(f"w{a}")(*coords) for a in range(4)])        # chi^*  (chi^dagger = wst^T)
chibar = wst.T * g0m


def p(k, f):
    """contravariant momentum p^k = -i hbar d_k."""
    return -iu * hbar * f.diff(Y[k - 1])


def psq(f):
    return -hbar**2 * sum((f.diff(Y[k], 2) for k in range(3)), zeros(*f.shape))


def Lvec(f):
    return (y2 * p(3, f) - y3 * p(2, f), y3 * p(1, f) - y1 * p(3, f), y1 * p(2, f) - y2 * p(1, f))


def OmJ(f, Om=None, sfac=Rational(1, 2), lfac=1, Sm=None):
    Om = Omv if Om is None else Om
    Sm = Sig if Sm is None else Sm
    Lf = Lvec(f)
    return sum((Om[k] * (lfac * Lf[k] + sfac * hbar * Sm[k + 1] * f) for k in range(3)), zeros(*f.shape))


def pNp(f, Nx=Nf):
    return -hbar**2 * sum(((Nx * f.diff(Y[k])).diff(Y[k]) for k in range(3)), zeros(*f.shape))


def SigAxP(f, vec=gN, S=Sig):
    """Sigma.(vec x p) f = eps_{mkl} vec_k Sigma^m p^l f."""
    return sum((LC(mm, kk, ll) * vec[kk - 1] * S[mm] * p(ll, f) for mm in SP for kk in SP for ll in SP), zeros(*f.shape))


def h_ref(f, so=Rational(1, 4), kin="pNp", massN=True, sfac=Rational(1, 2), lfac=1, lapN=0):
    """beta[N m c^2 + (1/2m) p.N p + so (hbar/m) Sigma.(grad N x p)] - Omega.(L+S)   (grad N = a/c^2)."""
    if kin == "pNp":
        K = pNp(f) / (2 * m)
    elif kin == "Np2":
        K = Nf * psq(f) / (2 * m)
    elif kin == "sym":
        K = (Nf * psq(f) + psq(Nf * f)) / (4 * m)
    else:
        K = psq(f) / (2 * m)
    return beta * ((Nf if massN else 1) * m * c**2 * f + K + so * hbar / m * SigAxP(f) + lapN * f) - OmJ(f, sfac=sfac, lfac=lfac)


# ============================================================================= (d) Eq. (NR) with E_chi, O_chi, kappa = N
print("  --- (d) Eq. (NR): machinery of Sec. IV D, Eq. (NR_chi) with kappa = N")
nI = [E_eul[mu, 0] for mu in IDX]                                     # n^mu = (1/N, -(Omega x y)/(cN))
L.check("chiE^i_0 = n^i = -(Omega x y)^i/(c N), chiE^0_0 = 1/N, chiE^i_khat = delta (Cartesian)",
        Z(nI[0] - 1 / Nf) and all(Z(nI[i] + w[i - 1] / Nf) for i in SP))


def make_ops(GsE, GsO, literal=True):
    """Single-arrow operators (no minus sign on the left-acting ones, Sec. IV D).
    literal: E-> f = i hbar gamma^0 [D_0 f/N + n^i D_i f]  (kappa = N applied outside);
    otherwise kappa absorbed: Etilde-> f = i hbar gamma^0 [D_0 f - (Omega x y)^i/c D_i f] (each word contains E exactly once)."""
    if literal:
        cE = [1 / Nf] + [nI[i] for i in SP]
    else:
        cE = [sp.Integer(1)] + [-w[i - 1] for i in SP]

    def Dc(mu, f, G):
        return f.diff(coords[mu]) + G[mu] * f

    def Dr(mu, g_, G):
        return g_.diff(coords[mu]) - g_ * G[mu]

    def Er(f):
        return iu * hbar * g0m * sum((cE[mu] * Dc(mu, f, GsE) for mu in IDX), Z41)

    def El(g_):
        return iu * hbar * sum((cE[mu] * Dr(mu, g_, GsE) for mu in IDX), Z14) * g0m

    def Or_(f):
        return iu * hbar * sum((gamma[k] * Dc(k, f, GsO) for k in SP), Z41)

    def Ol_(g_):
        return iu * hbar * sum((Dr(k, g_, GsO) * gamma[k] for k in SP), Z14)

    return dict(Er=Er, El=El, Or=Or_, Ol=Ol_)


def lag_rel(ops, literal=True):
    """kappa chibar(-m c^2 + c E<->/2 + c O<->/2) chi, kappa = N (literal) / kappa absorbed in Etilde (poly)."""
    massO = -m * c**2 * (chibar * chi)[0, 0] + c / 2 * ((chibar * ops["Or"](chi))[0, 0] - (ops["Ol"](chibar) * chi)[0, 0])
    Epart = c / 2 * ((chibar * ops["Er"](chi))[0, 0] - (ops["El"](chibar) * chi)[0, 0])
    return Nf * (massO + Epart) if literal else Nf * massO + Epart


def lag_NR(ops, literal=True, kfac=Rational(1, 8)):
    """Eq. (NR): kappa chibar'(-m c^2 + c E<->/2 + (O<-^2 - 2 O<- O-> + O->^2)/(8m)) chi' (ordinary compositions)."""
    Ol1 = ops["Ol"](chibar)
    Or1 = ops["Or"](chi)
    quad = kfac / m * ((ops["Ol"](Ol1) * chi)[0, 0] - 2 * (Ol1 * Or1)[0, 0] + (chibar * ops["Or"](Or1))[0, 0])
    massQ = -m * c**2 * (chibar * chi)[0, 0] + quad
    Epart = c / 2 * ((chibar * ops["Er"](chi))[0, 0] - (ops["El"](chibar) * chi)[0, 0])
    return Nf * (massQ + Epart) if literal else Nf * massQ + Epart


def schr():
    return iu * hbar * c / 2 * ((wst.T * chi.diff(x0))[0, 0] - (wst.T.diff(x0) * chi)[0, 0])


def euler(F, f):
    res = sp.diff(F, f)
    for dv in F.atoms(sp.Derivative):
        if dv.expr == f:
            term = sp.diff(F, dv)
            for var in dv.variables:
                term = -sp.diff(term, var)
            res += term
    return res


def same_mod_div(F1, F2, fields=(wst, chi)):
    D_ = sp.expand(F1 - F2)
    return all(sp.expand(euler(D_, fv[a])) == 0 for fv in fields for a in range(fv.shape[0]))


ops_lit = make_ops(Gs, Gs, literal=True)
ops = make_ops(Gs, Gs, literal=False)
# seam with Eq. (LagAfterADM): chibar[(i hbar c/2)(gamma^0 D<->_0 + N gamma_chi^i D<->_i) - N m c^2] chi
gch = [sum((E_eul[mu, I_] * gamma[I_] for I_ in IDX), zeros(4)) for mu in IDX]
L_adm = (iu * hbar * c / 2) * ((chibar * g0m * (chi.diff(x0) + Gs[0] * chi))[0, 0] - ((chibar.diff(x0) - chibar * Gs[0]) * g0m * chi)[0, 0])
L_adm += (iu * hbar * c / 2) * Nf * sum(((chibar * gch[i] * (chi.diff(coords[i]) + Gs[i] * chi))[0, 0]
                                         - ((chibar.diff(coords[i]) - chibar * Gs[i]) * gch[i] * chi)[0, 0]) for i in SP)
L_adm += -Nf * m * c**2 * (chibar * chi)[0, 0]
L.check("seam: kappa chibar(-m c^2 + c E_chi<->/2 + c O_chi<->/2) chi (Eq. (NR_chi), kappa = N, literal 1/N) = Eq. (LagAfterADM) (exact)",
        Z(lag_rel(ops_lit, True) - L_adm))
LNR_lit = lag_NR(ops_lit, True)
LNR = lag_NR(ops, False)
L.check("kappa = N absorbed into E (each word has exactly one E): literal Eq. (NR) density = polynomial form (exact, rational functions)",
        Z(LNR_lit - LNR))
HNR = sp.expand(schr() - LNR)
der_t = [dv for dv in HNR.atoms(sp.Derivative) if x0 in dv.variables]
L.check("Schroedinger form: L^NR = (i hbar/2) chi^dag d<->_t chi - H^NR, H^NR free of time derivatives (no N in front of d_t)", len(der_t) == 0)
H_ref = (wst.T * h_ref(chi))[0, 0]
L.check("Eq. (NR) => H^NR = chi^dag beta[N m c^2 + (1/2m) p.N p + (hbar/(4 m c^2)) Sigma.(a x p)]chi - chi^dag Omega.(L+S) chi "
        "up to a spatial divergence (Euler in chi^* and chi, symbolic y), exact in a and Omega", same_mod_div(HNR, H_ref))
L.check("... not pointwise (a divergence is needed)", not Z(HNR - H_ref))
print(f"  [time] main Eq. (NR) check at {time.time() - T0:.0f} s")
up = {wst[2]: 0, wst[3]: 0, chi[2]: 0, chi[3]: 0}
phi = Matrix([chi[0], chi[1]])
phis = Matrix([wst[0], wst[1]])


def h_up(f, so=Rational(1, 4)):
    return (Nf * m * c**2 * f + pNp(f) / (2 * m) + so * hbar / m * SigAxP(f, S=sig2)
            - sum((Omv[k] * (Lvec(f)[k] + hbar / 2 * sig2[k + 1] * f) for k in range(3)), zeros(2, 1)))


Hupper = sp.expand(HNR.xreplace(up).doit())
L.check("upper components: H^NR = phi^dag[m c^2 + m a.y + (1/2m) p.(1 + a.y/c^2) p + (hbar/(4 m c^2)) sigma.(a x p) - Omega.(L + S)]phi "
        "up to a divergence (Pauli spinor phi)", same_mod_div(Hupper, (phis.T * h_up(phi))[0, 0], fields=(phis, phi)))
L.check("H^NR is even: no upper-lower coupling at O(1/m)", sp.expand(HNR.xreplace({wst[0]: 0, wst[1]: 0, chi[2]: 0, chi[3]: 0}).doit()) == 0
        and sp.expand(HNR.xreplace({wst[2]: 0, wst[3]: 0, chi[0]: 0, chi[1]: 0}).doit()) == 0)
L.control("spin-orbit term with the opposite sign", same_mod_div(HNR, (wst.T * h_ref(chi, so=-Rational(1, 4)))[0, 0]))
L.control("spin-orbit coefficient 1/2 instead of 1/4 (hbar/(2 m c^2))", same_mod_div(HNR, (wst.T * h_ref(chi, so=Rational(1, 2)))[0, 0]))
L.control("no spin-orbit term", same_mod_div(HNR, (wst.T * h_ref(chi, so=0))[0, 0]))
L.control("kinetic term N p^2/(2m) (non-Hermitian ordering)", same_mod_div(HNR, (wst.T * h_ref(chi, kin="Np2"))[0, 0]))
L.control("kinetic term (1/4m){N, p^2} (equals p.N p/(2m) since lap N = 0)", same_mod_div(HNR, (wst.T * h_ref(chi, kin="sym"))[0, 0]),
          expect="NOT DISCRIMINATING")
L.control("kinetic term without N, p^2/(2m)", same_mod_div(HNR, (wst.T * h_ref(chi, kin="flat"))[0, 0]))
L.control("rest energy without N (missing m a.y)", same_mod_div(HNR, (wst.T * h_ref(chi, massN=False))[0, 0]))
L.control("Omega.L alone (no -Omega.S)", same_mod_div(HNR, (wst.T * h_ref(chi, sfac=0))[0, 0]))
L.control("Omega.S alone (no -Omega.L)", same_mod_div(HNR, (wst.T * h_ref(chi, lfac=0))[0, 0]))
L.control("Eq. (NR) with 1/(4m) in place of 1/(8m)", same_mod_div(sp.expand(schr() - lag_NR(ops, False, kfac=Rational(1, 4))), H_ref))
print(f"  [time] controls at {time.time() - T0:.0f} s")
# boost part of Gamma_0 in the single-arrow E
G_nb = [G0_rot, Gs[1], Gs[2], Gs[3]]
ops_nb = make_ops(G_nb, Gs, literal=False)
L.check("boost part of Gamma^(chi)_0 (odd, (1/2) alpha_j gamma^0 gamma^j) removed from E_chi: L^NR identical POINTWISE "
        "(it enters as the same matrix in E-> and E<- and cancels in every word)", Z(lag_NR(ops_nb, False) - LNR))
ops_nr = make_ops([G0_boost, Gs[1], Gs[2], Gs[3]], Gs, literal=False)
L.control("rotation part of Gamma^(chi)_0 removed from E_chi: same H^NR mod divergence", same_mod_div(sp.expand(schr() - lag_NR(ops_nr, False)), H_ref))


# S43 odd remainder at O(1/m): kappa (-E_L O_R + E_R O_R + O_L E_L - O_L E_R)/(4m)
def remainder(o, literal):
    Er_, El_, Or_, Ol_ = o["Er"], o["El"], o["Or"], o["Ol"]
    R_ = (-(El_(chibar) * Or_(chi))[0, 0] + (chibar * Er_(Or_(chi)))[0, 0] + (El_(Ol_(chibar)) * chi)[0, 0] - (Ol_(chibar) * Er_(chi))[0, 0]) / (4 * m)
    return Nf * R_ if literal else R_


Rodd = sp.expand(remainder(ops, False))
L.check("S43 remainder: literal (kappa = N, 1/N in E) = polynomial form", Z(remainder(ops_lit, True) - Rodd))
L.check("S43 remainder at O(1/m) is odd here (vanishes for chi, chi^* both upper or both lower)",
        sp.expand(Rodd.xreplace(up).doit()) == 0 and sp.expand(Rodd.xreplace({wst[0]: 0, wst[1]: 0, chi[0]: 0, chi[1]: 0}).doit()) == 0)
L.check("... and is a total divergence (Euler = 0, symbolic y): no second transformation is needed at O(1/m), exact in a and Omega",
        same_mod_div(Rodd, 0))
L.check("... identical with the boost part of Gamma_0 removed from E", Z(remainder(ops_nb, False) - Rodd))
Rodd_nr = sp.expand(remainder(ops_nr, False))
L.control("remainder with the rotation part of Gamma_0 dropped from E is a divergence", same_mod_div(Rodd_nr, 0))
print(f"  [time] remainder at {time.time() - T0:.0f} s")

# generic lapse in the O-words: which second-derivative term would appear in general
kap = sp.Function("kap")(y1, y2, y3)
ops_flat = make_ops([zeros(4)] * 4, [zeros(4)] * 4, literal=False)
Ol1, Or1 = ops_flat["Ol"](chibar), ops_flat["Or"](chi)
Fk = kap * ((ops_flat["Ol"](Ol1) * chi)[0, 0] - 2 * (Ol1 * Or1)[0, 0] + (chibar * ops_flat["Or"](Or1))[0, 0]) / (8 * m)
gk = [kap.diff(Y[k]) for k in range(3)]
lapk = sum(kap.diff(Y[k], 2) for k in range(3))


def hk(f, lap_fac=-Rational(1, 8)):
    return beta * (pNp(f, kap) / (2 * m) + hbar / (4 * m) * SigAxP(f, gk) + lap_fac * hbar**2 / m * lapk * f)


L.check("generic kappa(y) on flat O^2 words: -kappa chibar(O<-^2 - 2 O<-O-> + O->^2)chi/(8m) = chi^dag beta[(1/2m) p.kappa p + (hbar/4m) Sigma.(grad kappa x p) "
        "- (hbar^2/8m) lap kappa]chi mod divergence: a Darwin-like -(hbar^2/8m) beta lap N appears for a general lapse; here lap N = 0",
        same_mod_div(-Fk, (wst.T * hk(chi))[0, 0]))
L.control("generic kappa: without the -(hbar^2/8m) lap kappa term", same_mod_div(-Fk, (wst.T * hk(chi, lap_fac=0))[0, 0]))
print(f"  [time] generic-lapse check at {time.time() - T0:.0f} s")

# ============================================================================= (d) cross-check (i): Hamiltonian BCH with the manuscript's generator
print("  --- (d) cross-check (i): e^X H_D e^-X, X = beta alpha.p/(2mc) (psi = exp(O->/(2mc)) psi', O-> = -beta alpha.p)")
fy = Matrix([sp.Function(f"f{a}")(y1, y2, y3) for a in range(4)])


def alp(f):
    return sum((alpha_D[k] * p(k, f) for k in SP), zeros(4, 1))


def Oop(f, Nx=Nf):
    return (Nx * c * alp(f) + c * alp(Nx * f)) / 2


def Bop(f, Nx=Nf):
    return beta * Nx * m * c**2 * f


def Xop(f):
    return beta * alp(f) / (2 * m * c)


def Eop(f):
    return -OmJ(f)


def C(A, B):
    return lambda f: A(B(f)) - B(A(f))


def even_part_zero(op):
    """True iff op maps (upper -> upper) and (lower -> lower) to zero (op is odd)."""
    fu = Matrix([fy[0], fy[1], 0, 0])
    fl = Matrix([0, 0, fy[2], fy[3]])
    ru, rl = op(fu), op(fl)
    return Z(ru[:2, :]) and Z(rl[2:, :])


def odd_part_zero(op):
    fu = Matrix([fy[0], fy[1], 0, 0])
    fl = Matrix([0, 0, fy[2], fy[3]])
    ru, rl = op(fu), op(fl)
    return Z(ru[2:, :]) and Z(rl[:2, :])


# chi_FW = e^X chi up to order 1/m: X is anti-Hermitian for int d^3y chi^dag chi, hence e^X is unitary and {chi_FW,a, chi_FW,b^dag} = delta_ab delta^3
hy_ = Matrix([sp.Function(f"h{a}")(y1, y2, y3) for a in range(4)]).T        # independent row, stands for (second spinor)^dagger
Xrow = sum((iu * hbar * hy_.diff(Y[k - 1]) * alpha_D[k] for k in SP), zeros(1, 4)) * beta / (2 * m * c)   # (X h)^dagger, p -> conjugate
flux = [(-iu * hbar / (2 * m * c) * hy_ * beta * alpha_D[k] * fy)[0, 0] for k in SP]
antiH = (hy_ * Xop(fy))[0, 0] + (Xrow * fy)[0, 0]
L.check("the generator X is anti-Hermitian: h^dag (X f) + (X h)^dag f = d_k[-(i hbar/(2mc)) h^dag beta alpha^k f], so e^X is unitary and chi_FW keeps the "
        "flat equal-time anticommutator", Z(sp.expand(antiH - sum(flux[k].diff(Y[k]) for k in range(3)))))
L.control("X without beta (then X is Hermitian, e^X not unitary)",
          Z(sp.expand((hy_ * alp(fy))[0, 0] + (sum((iu * hbar * hy_.diff(Y[k - 1]) * alpha_D[k] for k in SP), zeros(1, 4)) * fy)[0, 0]
                      - sum((-iu * hbar * hy_ * alpha_D[k + 1] * fy)[0, 0].diff(Y[k]) for k in range(3)))))
L.check("O(m^0): [X, beta N m c^2] = -(1/2){N, c alpha.p} exactly: the flat generator removes the full odd part (N included)",
        Z(C(Xop, Bop)(fy) + Oop(fy)))
H1 = lambda f: C(Xop, Oop)(f) + C(Xop, Eop)(f) + C(Xop, C(Xop, Bop))(f) / 2
L.check("[X, Omega.J] = 0 (X is a rotation scalar): -Omega.(L+S) is untouched", Z(C(Xop, Eop)(fy)))
L.check("O(1/m): [X, O] + [X, E] + [X, [X, B]]/2 = beta[(1/2m) p.N p + (hbar/(4 m c^2)) Sigma.(a x p)] EXACTLY as an operator (no divergence freedom)",
        Z(H1(fy) - beta * (pNp(fy) / (2 * m) + hbar / (4 * m) * SigAxP(fy))))
L.check("O(1/m) part is even (no odd remainder at O(1/m)); O(m^0) part = -Omega.(L+S) even",
        odd_part_zero(H1))
H2 = lambda f: C(Xop, C(Xop, Oop))(f) / 2 + C(Xop, C(Xop, Eop))(f) / 2 + C(Xop, C(Xop, C(Xop, Bop)))(f) / 6
L.check("O(1/m^2): [X,[X,O]]/2 + [X,[X,E]]/2 + [X,[X,[X,B]]]/6 is odd: a second step S2 ~ beta O_2/(2mc^2) changes the even part only at O(1/m^3)",
        even_part_zero(H2))
L.check("... and non-zero (a genuine odd remainder at O(1/m^2))", not Z(H2(fy)))
print(f"  [time] BCH at {time.time() - T0:.0f} s")

# ============================================================================= (d) cross-check (ii): textbook FW, first order in a
print("  --- (d) cross-check (ii): textbook FW formula with E = beta m a.y - Omega.J, O = (1/2){N, c alpha.p}, first order in a")
ep = symbols("epsilon")
Ne = 1 + ep * (al_c.T * Yv)[0, 0]
Ot = lambda f: Oop(f, Ne)
Et = lambda f: beta * m * c**2 * ep * (al_c.T * Yv)[0, 0] * f - OmJ(f)
Htb = lambda f: beta * m * c**2 * f + Et(f) + beta * Ot(Ot(f)) / (2 * m * c**2) - C(Ot, C(Ot, Et))(f) / (8 * m**2 * c**4)
href_e = lambda f: (beta * (Ne * m * c**2 * f + pNp(f, Ne) / (2 * m) + ep * hbar / (4 * m) * SigAxP(f)) - OmJ(f))
Htb_f = Htb(fy)
Dtb = (Htb_f - href_e(fy)).applyfunc(sp.expand)
ok = True
for kk in (1, 0, -1):
    for ee in (0, 1):
        ok = ok and Z(Dtb.applyfunc(lambda z: z.coeff(m, kk).coeff(ep, ee)))
L.check("textbook FW H = beta m c^2 + E + beta O^2/(2mc^2) - [O,[O,E]]/(8 m^2 c^4) agrees with H^NR at orders m^1, m^0, m^-1 and a^0, a^1 "
        "(compared at a^0 and a^1 only: beta m a.y = O(m), so the textbook counting is not used beyond first order in a)", ok)
Dtb_bad = (Htb_f - (beta * (Ne * m * c**2 * fy + pNp(fy, Ne) / (2 * m) + ep * hbar / (2 * m) * SigAxP(fy)) - OmJ(fy))).applyfunc(sp.expand)
L.control("textbook FW against spin-orbit coefficient 1/2", Z(Dtb_bad.applyfunc(lambda z: z.coeff(m, -1).coeff(ep, 1))))
print(f"  [time] textbook FW at {time.time() - T0:.0f} s")

# ============================================================================= (d) a = 0 limit (S64) and time-dependent a(t), Omega(t)
print("  --- (d) a = 0 limit and time-dependent a(t), Omega(t) through the same machinery")


def nr_case(al, om):
    """Background, Eq. (NR) (kappa absorbed into Etilde), reference h and S43 remainder for data al = a/c^2, om = Omega/c (any expressions)."""
    Nx = 1 + (al.T * Yv)[0, 0]
    wx = cross(om, Yv)
    gx, gix = zeros(4), zeros(4)
    gx[0, 0] = Nx**2 - (wx.T * wx)[0, 0]
    gix[0, 0] = 1 / Nx**2
    for i in range(3):
        gx[0, i + 1] = gx[i + 1, 0] = -wx[i]
        gx[i + 1, i + 1] = -1
        gix[0, i + 1] = gix[i + 1, 0] = -wx[i] / Nx**2
        for j in range(3):
            gix[i + 1, j + 1] = -(1 if i == j else 0) + wx[i] * wx[j] / Nx**2
    assert Z(gx * gix - eye(4))
    Ex = zeros(4)
    Ex[:, 0] = gix * Matrix([Nx, 0, 0, 0])
    for k in SP:
        Ex[k, k] = 1
    omx = spin_connection_paper(Ex, gx, christoffel(gx, gix, coords), coords)
    omx = [[[sp.cancel(omx[mu][a][b]) for b in IDX] for a in IDX] for mu in IDX]
    Gx = [G_.applyfunc(sp.cancel) for G_ in Gamma_spinor(omx, +1)]
    cE = [sp.Integer(1)] + [-wx[i - 1] for i in SP]
    Er = lambda f: iu * hbar * g0m * sum((cE[mu] * (f.diff(coords[mu]) + Gx[mu] * f) for mu in IDX), Z41)
    El = lambda g_: iu * hbar * sum((cE[mu] * (g_.diff(coords[mu]) - g_ * Gx[mu]) for mu in IDX), Z14) * g0m
    Or_ = lambda f: iu * hbar * sum((gamma[k] * (f.diff(coords[k]) + Gx[k] * f) for k in SP), Z41)
    Ol_ = lambda g_: iu * hbar * sum(((g_.diff(coords[k]) - g_ * Gx[k]) * gamma[k] for k in SP), Z14)
    Ol1, Or1 = Ol_(chibar), Or_(chi)
    quad = ((Ol_(Ol1) * chi)[0, 0] - 2 * (Ol1 * Or1)[0, 0] + (chibar * Or_(Or1))[0, 0]) / (8 * m)
    LNRx = Nx * (-m * c**2 * (chibar * chi)[0, 0] + quad) + c / 2 * ((chibar * Er(chi))[0, 0] - (El(chibar) * chi)[0, 0])
    HNRx = sp.expand(schr() - LNRx)
    Omx = [c * om[k] for k in range(3)]
    hx = lambda f: (beta * (Nx * m * c**2 * f + pNp(f, Nx) / (2 * m) + hbar / (4 * m) * SigAxP(f, list(al))) - OmJ(f, Om=Omx))
    Rx = sp.expand((-(El(chibar) * Or1)[0, 0] + (chibar * Er(Or1))[0, 0] + (El(Ol1) * chi)[0, 0] - (Ol1 * Er(chi))[0, 0]) / (4 * m))
    return HNRx, (wst.T * hx(chi))[0, 0], Rx, Gx


om64 = Matrix([Rational(2, 9), Rational(1, 4), Rational(-3, 10)])
HNR0, Href0, R0_, _ = nr_case(Matrix([0, 0, 0]), om64)
h64 = (wst.T * (beta * (m * c**2 * chi + psq(chi) / (2 * m)) - OmJ(chi, Om=[c * om64[k] for k in range(3)])))[0, 0]
L.check("a = 0 limit: Eq. (NR) gives S64's H^NR = chi^dag[beta(m c^2 + p^2/2m) - Omega.(L+S)]chi (generic Omega direction) mod divergence; "
        "remainder a divergence", same_mod_div(HNR0, h64) and same_mod_div(R0_, 0))
alf = Matrix([sp.Function(f"al{k}")(x0) for k in SP])
omf = Matrix([sp.Function(f"om{k}")(x0) for k in SP])
t1 = time.time()
HNRt, Hreft, Rt, Gt = nr_case(alf, omf)
L.check("time-dependent a(t), Omega(t): Gamma^(chi)_k = 0, Gamma^(chi)_0 = -(i/2) omega(t).Sigma + (1/2) alpha_j(t) gamma^0 gamma^j (no derivatives)",
        all(Z(Gt[k]) for k in SP) and Z(Gt[0] + iu / 2 * sum((omf[k - 1] * Sig[k] for k in SP), zeros(4))
                                        - sum((alf[j - 1] * g0m * gamma[j] for j in SP), zeros(4)) / 2))
L.check("time-dependent: H^NR free of time derivatives of chi; H^NR = chi^dag{beta[N(t) m c^2 + (1/2m) p.N(t) p + (hbar/(4mc^2)) Sigma.(a(t) x p)] "
        "- Omega(t).(L+S)}chi mod divergence (Euler incl. total d/dx0 of a(t), Omega(t)); S43 remainder a divergence",
        len([dv for dv in HNRt.atoms(sp.Derivative) if x0 in dv.variables and dv.expr in list(chi) + list(wst)]) == 0
        and same_mod_div(HNRt, Hreft) and same_mod_div(Rt, 0))
print(f"  [time] a = 0 and time-dependent cases at {time.time() - T0:.0f} s (time-dependent {time.time() - t1:.0f} s)")

# ============================================================================= (e) all orders in 1/m
print("  --- (e) exact FW structure")
H0 = lambda f: Oop(f) + Bop(f)
# (i) commutators with Omega.J
L.check("(e)(i) a = 0: [Omega.(L+S), c alpha.p + beta m c^2] = 0 (generic Omega), so the exact FW gives beta E_p - Omega.J (S64)",
        Z(C(lambda f: OmJ(f), lambda f: c * alp(f) + beta * m * c**2 * f)(fy)))
L.check("a not parallel to Omega: [Omega.J, H_0] != 0 ([Omega.L, N] = -i hbar (Omega x y).a/c^2 != 0)", not Z(C(lambda f: OmJ(f), H0)(fy)))
al_par = om_c * Rational(3, 2)
L.control("a parallel to Omega: [Omega.J, H_0] != 0 (it vanishes; then the exact FW unitary commutes with Omega.J and U(H_0 - Omega.J)U^dag "
          "= beta sqrt(H'^2) - Omega.J exactly)",
          not Z(C(lambda f: OmJ(f), lambda f: Oop(f, 1 + (al_par.T * Yv)[0, 0]) + Bop(f, 1 + (al_par.T * Yv)[0, 0]))(fy)))
# (ii) involution J = i gamma^5 beta
Jinv = iu * gamma5 * beta
L.check("J = i gamma^5 beta: J^2 = 1, J Hermitian, {J, beta} = 0, {J, alpha^k} = 0, [J, Sigma^k] = 0",
        Z(Jinv * Jinv - I4) and Z(Jinv - Jinv.conjugate().T) and Z(acomm(Jinv, beta))
        and all(Z(acomm(Jinv, alpha_D[k])) and Z(comm(Jinv, Sig[k])) for k in SP))
L.check("{J, H_0} = 0 exactly (H_0 = (1/2){N, c alpha.p} + beta N m c^2): the Eriksen-type condition holds for a != 0 (Omega = 0)",
        Z(Jinv * H0(fy) + H0(Jinv * fy)))
L.check("{J, H_0 - Omega.J} != 0 for Omega != 0 (J commutes with Omega.J)", not Z(Jinv * (H0(fy) - OmJ(fy)) + (H0(Jinv * fy) - OmJ(Jinv * fy))))
gam_vec = lambda f, vec: sum((vec[k - 1] * gamma[k] * f for k in SP), zeros(4, 1))
H0sq_cl = lambda f: (c**2 * (-hbar**2) * sum(((Nf**2 * f.diff(Y[k])).diff(Y[k]) for k in range(3)), zeros(4, 1))
                     - hbar**2 * c**2 * sum(gk_**2 for gk_ in gN) / 4 * f + hbar * c**2 * Nf * SigAxP(f)
                     + m**2 * c**4 * Nf**2 * f + iu * hbar * m * c**3 * Nf * gam_vec(f, gN))
L.check("H_0^2 = c^2 p.N^2 p - (hbar c/2)^2 |grad N|^2 + hbar c^2 N Sigma.(grad N x p) + m^2 c^4 N^2 + i hbar m c^3 N gamma.grad N  EXACTLY",
        Z(H0(H0(fy)) - H0sq_cl(fy)))
L.check("H_0^2 is NOT even: the term i hbar m c^3 N gamma.grad N is odd, [beta, H_0^2] != 0  =>  beta sqrt(H_0^2) is not the FW Hamiltonian",
        not Z(beta * H0(H0(fy)) - H0(H0(beta * fy))))
H00 = lambda f: Oop(f, 1) + Bop(f, 1)                                  # a = 0: free Dirac operator
L.control("a = 0: H_0^2 is not even ([beta, H_0^2] != 0) -- for N = 1 it is even (c^2 p^2 + m^2 c^4), so the check above can fail",
          not Z(beta * H00(H00(fy)) - H00(H00(beta * fy))))
U1 =(I4 + iu * gamma5) / sqrt(2)
U1d = (I4 - iu * gamma5) / sqrt(2)
L.check("U1 = (1 + i gamma^5)/sqrt2 unitary: U1 beta U1^dag = J, U1 J U1^dag = -beta, U1 alpha U1^dag = alpha, U1 Sigma U1^dag = Sigma, "
        "U1 gamma^k U1^dag = -i beta Sigma^k",
        Z(U1 * U1d - I4) and Z(U1 * beta * U1d - Jinv) and Z(U1 * Jinv * U1d + beta)
        and all(Z(U1 * alpha_D[k] * U1d - alpha_D[k]) and Z(U1 * Sig[k] * U1d - Sig[k]) and Z(U1 * gamma[k] * U1d + iu * beta * Sig[k]) for k in SP))
Hp = lambda f: Oop(f) + Jinv * Nf * m * c**2 * f                       # U1 H_0 U1^dag
L.check("H' = U1 H_0 U1^dag = (1/2){N, c alpha.p} + J N m c^2 is odd ({beta, H'} = 0)",
        Z(U1 * H0(U1d * fy) - Hp(fy)) and Z(beta * Hp(fy) + Hp(beta * fy)))
Hpsq_cl = lambda f: (c**2 * (-hbar**2) * sum(((Nf**2 * f.diff(Y[k])).diff(Y[k]) for k in range(3)), zeros(4, 1))
                     - hbar**2 * c**2 * sum(gk_**2 for gk_ in gN) / 4 * f + hbar * c**2 * Nf * SigAxP(f)
                     + m**2 * c**4 * Nf**2 * f + hbar * m * c**3 * Nf * beta * sum((gN[k - 1] * Sig[k] * f for k in SP), zeros(4, 1)))
L.check("H'^2 = c^2 p.N^2 p - (hbar c/2)^2 |grad N|^2 + hbar c^2 N Sigma.(grad N x p) + m^2 c^4 N^2 + hbar m c^3 N beta Sigma.grad N EXACTLY, "
        "even; exact FW Hamiltonian beta sqrt(H'^2) (U = U2 U1, U2 = (1 + beta H'/|H'|)/sqrt2)",
        Z(Hp(Hp(fy)) - Hpsq_cl(fy)) and Z(beta * Hpsq_cl(fy) - Hpsq_cl(beta * fy)))
# upper block of sqrt(H'^2): M + Y0 + Y1 + Y2, M = m c^2 N
f2 = Matrix([fy[0], fy[1]])
gvec = gN
Mop = lambda f: m * c**2 * Nf * f
Y0 = lambda f: hbar * c / 2 * sum((gvec[k - 1] * sig2[k] * f for k in SP), zeros(2, 1))
Y1 = lambda f: pNp(f) / (2 * m) + hbar / (2 * m) * SigAxP(f, S=sig2)
Y2 = lambda f: -hbar / (4 * m**2 * c) * sum((gvec[k - 1] * sig2[k] * psq(f) for k in SP), zeros(2, 1))
Xup = lambda f: (c**2 * (-hbar**2) * sum(((Nf**2 * f.diff(Y[k])).diff(Y[k]) for k in range(3)), zeros(2, 1))
                 - hbar**2 * c**2 * sum(gk_**2 for gk_ in gN) / 4 * f + hbar * c**2 * Nf * SigAxP(f, S=sig2)
                 + m**2 * c**4 * Nf**2 * f + hbar * m * c**3 * Nf * sum((gN[k - 1] * sig2[k] * f for k in SP), zeros(2, 1)))
Ysum = lambda f: Mop(f) + Y0(f) + Y1(f) + Y2(f)
Dsq = (Ysum(Ysum(f2)) - Xup(f2)).applyfunc(sp.expand)
L.check("upper block: sqrt(H'^2) = m c^2 N + (hbar/(2c)) sigma.a + [(1/2m) p.N p + (hbar/(2 m c^2)) sigma.(a x p)] - (hbar/(4 m^2 c^3)) (sigma.a) p^2 + O(1/m^3): "
        "the square matches H'^2 at orders m^2, m^1, m^0, m^-1 exactly",
        all(Z(Dsq.applyfunc(lambda z: z.coeff(m, kk))) for kk in (2, 1, 0, -1)))
Y1bad = lambda f: pNp(f) / (2 * m) + hbar / (4 * m) * SigAxP(f, S=sig2)
Dsq_bad = ((lambda f: Mop(f) + Y0(f) + Y1bad(f))((lambda f: Mop(f) + Y0(f) + Y1bad(f))(f2)) - Xup(f2)).applyfunc(sp.expand)
L.control("upper block with the (d) spin-orbit coefficient 1/4 squares to H'^2 at order m^0", Z(Dsq_bad.applyfunc(lambda z: z.coeff(m, 0))))
# unitary relation to (d): e^{iG} with G = -sigma.p/(2mc)
Gop = lambda f: -sum((sig2[k] * p(k, f) for k in SP), zeros(2, 1)) / (2 * m * c)
Hfw = Ysum
Htr = lambda f: Hfw(f) + iu * C(Gop, Hfw)(f) - C(Gop, C(Gop, Mop))(f) / 2      # BCH; omitted terms are O(1/m^2) (G ~ 1/m, M ~ m, Y_k ~ m^-k)
href_up0 = lambda f: Nf * m * c**2 * f + pNp(f) / (2 * m) + hbar / (4 * m) * SigAxP(f, S=sig2)
Dtr = (Htr(f2) - href_up0(f2)).applyfunc(sp.expand)
L.check("e^{iG} sqrt(H'^2)_upper e^{-iG}, G = -sigma.p/(2mc) (even, Hermitian, commutes with Omega.J) = the (d) upper block (Omega = 0) at orders "
        "m^1, m^0, m^-1: the Eriksen-type and the manuscript representations differ by this even unitary (spin-dependent shift -hbar sigma/(2mc) of y)",
        all(Z(Dtr.applyfunc(lambda z: z.coeff(m, kk))) for kk in (1, 0, -1)))
L.control("without the representation change the Eriksen-type upper block equals the (d) upper block at order m^0",
          Z((Hfw(f2) - href_up0(f2)).applyfunc(sp.expand).applyfunc(lambda z: z.coeff(m, 0))))
print(f"  [time] total {time.time() - T0:.0f} s")
L.finish()
