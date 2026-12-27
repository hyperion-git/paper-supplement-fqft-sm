"""S64 -- Rigidly rotating frame: commutator, Foldy-Wouthuysen and Eq. (NR) (Sec. IV D; frames of S63).

Claims:
 (e) [Omega.(L+S), c alpha.p + beta m c^2] = 0 as an operator identity on a generic 4-spinor (y-dependent coefficients, second
     derivatives), so the FW diagonalization of the free part is untouched; leading NR Hamiltonian m c^2 + p^2/(2m) - Omega.(L+S).
 (f) the same from the manuscript's machinery: E_chi, O_chi (Eq. (NR_chi)), kappa = N, inserted into Eq. (NR); assignment of
     the spin-connection pieces to even/odd parts; the O(1/m) odd remainder of S43; the composition rule for repeated
     arrows (powers are ordinary operator products), tested against the alternative that leaves inner vierbeins undifferentiated, in the
     cylindrical gauge produced by K.
Method: spinor components chi_a(x0, y), chi*_a(x0, y) are independent sympy Functions (x0 = ct); densities are explicit expressions
with up to second derivatives.  "Equal up to a total derivative" is decided by the Euler operator: two densities differ by a
divergence iff their Euler-Lagrange expressions in chi* and in chi agree identically.  Cartesian co-rotating triad: polynomial
coefficients, exact symbolic expand.  Cylindrical triad: symbolic derivatives, then exact evaluation at rational points (jets
frozen to symbols first).  No simplify, no floats, no nsimplify.  Controls three-way (Ledger3).
"""
import os
import sys
import time

T0 = time.time()
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets53 import Ledger3                                                # noqa: E402
from common import (gamma, eta, IDX, I4, comm, acomm, christoffel, spin_connection_paper, Gamma_spinor,   # noqa: E402
                    sigma_x, sigma_y, sigma_z)
import sympy as sp                                                         # noqa: E402
from sympy import Matrix, Rational, zeros, eye, symbols, sqrt, I as iu     # noqa: E402
from sympy.core.function import AppliedUndef                               # noqa: E402

L = Ledger3("S64", "rotating frame: [Omega.J, h_D] = 0, FW, Eq. (NR) with E_chi, O_chi, O(1/m) remainder, composition rule")

hbar, c, m = symbols("hbar c m", positive=True)
x0, y1, y2, y3 = symbols("x0 y1 y2 y3", real=True)
Om = symbols("Omega", real=True)
coords = [x0, y1, y2, y3]
Y = (y1, y2, y3)
SP = (1, 2, 3)
g0m = gamma[0]
beta = g0m
alpha = [None] + [g0m * gamma[k] for k in SP]
Sig = [None] + [sp.diag(s_, s_) for s_ in (sigma_x, sigma_y, sigma_z)]
g12 = gamma[1] * gamma[2]
Z41 = zeros(4, 1)
Z14 = zeros(1, 4)


def Z(x):
    if isinstance(x, (list, tuple)):
        return all(Z(w_) for w_ in x)
    if hasattr(x, "applyfunc"):
        return all(sp.expand(w_) == 0 for w_ in x)
    return sp.expand(x) == 0


chi = Matrix([sp.Function(f"chi{a}")(*coords) for a in range(4)])
wst = Matrix([sp.Function(f"w{a}")(*coords) for a in range(4)])            # chi^* (chi^dagger = wst^T)


def p(k, f):
    """contravariant momentum p^k = -i hbar d_k (p_mu = +i hbar d_mu, mostly minus)."""
    return -iu * hbar * f.diff(Y[k - 1])


def h_free(f):
    return sum((c * alpha[k] * p(k, f) for k in SP), Z41) + beta * m * c**2 * f


def Lvec(f):
    """L = y x p: (L_x, L_y, L_z) acting on a column spinor."""
    return (y2 * p(3, f) - y3 * p(2, f), y3 * p(1, f) - y1 * p(3, f), y1 * p(2, f) - y2 * p(1, f))


def OmJ(f, Omv=(0, 0, Om), sfac=Rational(1, 2), ssign=1, lsign=1, Sk=None):
    Lf = Lvec(f)
    Sm = Sk if Sk is not None else Sig
    return sum((Omv[k] * (lsign * Lf[k] + ssign * sfac * hbar * Sm[k + 1] * f) for k in range(3)), Z41)


# ============================================================================= (e) commutator and FW
print("  --- (e) operator identities")
Omz = (0, 0, Om)
comm_e = OmJ(h_free(chi)) - h_free(OmJ(chi))
L.check("[Omega.(L+S), c alpha.p + beta m c^2] chi = 0 (Omega = Om z-hat; generic chi(y), exact)", Z(comm_e))
O1, O2, O3 = symbols("O1:4", real=True)
L.check("[Omega.(L+S), c alpha.p + beta m c^2] = 0 for a generic constant Omega = (O1, O2, O3)",
        Z(OmJ(h_free(chi), (O1, O2, O3)) - h_free(OmJ(chi, (O1, O2, O3)))))
L.control("Omega.(L - S)", Z(OmJ(h_free(chi), ssign=-1) - h_free(OmJ(chi, ssign=-1))))
L.control("Omega.(L + hbar Sigma) (factor 1 instead of 1/2 in S)", Z(OmJ(h_free(chi), sfac=1) - h_free(OmJ(chi, sfac=1))))
L.control("Omega.L alone", Z(OmJ(h_free(chi), sfac=0) - h_free(OmJ(chi, sfac=0))))
L.control("Omega.S alone", Z(OmJ(h_free(chi), lsign=0) - h_free(OmJ(chi, lsign=0))))
Sbad = [None, Sig[3], Sig[2], Sig[1]]                                      # Sigma^1 where Sigma^3 belongs (Omega along z)
L.control("Om (L_z + (hbar/2) Sigma^1)", Z(OmJ(h_free(chi), Sk=Sbad) - h_free(OmJ(chi, Sk=Sbad))))
L.control("overall sign -Omega.J (commutator is blind to it; the sign is killed in S63 (d))",
          Z(-OmJ(h_free(chi)) + h_free(OmJ(chi))), expect="NOT DISCRIMINATING")
Ochi = lambda f: sum((c * alpha[k] * p(k, f) for k in SP), Z41)          # odd part O = c alpha.p
psq = lambda f: -hbar**2 * sum((f.diff(Y[k], 2) for k in range(3)), zeros(*f.shape))
L.check("FW ingredients: [J_z, beta] = 0, [J_z, c alpha.p] = 0, {beta, c alpha.p} = 0, (c alpha.p)^2 = c^2 p^2, [J_z, p^2] = 0",
        Z(OmJ(beta * chi) - beta * OmJ(chi)) and Z(OmJ(Ochi(chi)) - Ochi(OmJ(chi))) and Z(beta * Ochi(chi) + Ochi(beta * chi))
        and Z(Ochi(Ochi(chi)) - c**2 * psq(chi)) and Z(OmJ(psq(chi)) - psq(OmJ(chi))))
lam, P2s = symbols("lambda P2", positive=True)
Ep = m * c**2 * sqrt(1 + lam * P2s / (m**2 * c**2))
ser = sp.series(Ep, lam, 0, 2).removeO()
L.check("E_p = sqrt(m^2 c^4 + c^2 p^2) = m c^2 + p^2/(2m) + O(1/m^3)  (bookkeeping lambda, series)",
        Z(ser - (m * c**2 + lam * P2s / (2 * m))) and Z(sp.series(Ep, lam, 0, 3).removeO().coeff(lam, 2) + P2s**2 / (8 * m**3 * c**2)))
L.note("[J_z, beta] = [J_z, O] = 0 => the exact FW unitary (a function of beta, O and p^2) commutes with J_z: "
       "U (h_D - Omega.J) U^dag = beta E_p - Omega.J exactly; upper block to O(1/m): m c^2 + p^2/(2m) - Omega.(L+S)")

# ============================================================================= (f) geometry and spin connection, Cartesian co-rotating triad
print("  --- (f) Eq. (NR) with E_chi, O_chi: co-rotating Cartesian triad")
vvec = Om * Matrix([-y2, y1, 0])
v2 = (vvec.T * vvec)[0, 0]
g = zeros(4)
g[0, 0] = 1 - v2 / c**2
ginv = zeros(4)
ginv[0, 0] = 1
for i in range(3):
    g[0, i + 1] = g[i + 1, 0] = -vvec[i] / c
    g[i + 1, i + 1] = -1
    ginv[0, i + 1] = ginv[i + 1, 0] = -vvec[i] / c
    for j in range(3):
        ginv[i + 1, j + 1] = -(1 if i == j else 0) + vvec[i] * vvec[j] / c**2
assert Z(g * ginv - eye(4))
Gam = christoffel(g, ginv, coords)
n_lo = Matrix([1, 0, 0, 0])
n_up = ginv * n_lo
Nl = 1


def frame(col0, legs):
    E = zeros(4)
    E[:, 0] = col0
    for k in range(3):
        E[:, k + 1] = legs[k]
    return E


E_cart = frame(n_up, [Matrix([0, 1, 0, 0]), Matrix([0, 0, 1, 0]), Matrix([0, 0, 0, 1])])


def nabla_gamma_sym(E, om):
    Gs = Gamma_spinor(om, +1)
    gw = [sum((E[mu, I_] * gamma[I_] for I_ in IDX), zeros(4)) for mu in IDX]
    return [gw[nu].diff(coords[mu]) + sum((Gam[nu][mu][s] * gw[s] for s in IDX), zeros(4)) + comm(Gs[mu], gw[nu]) for mu in IDX for nu in IDX]


om_c = spin_connection_paper(E_cart, g, Gam, coords)
G_c = Gamma_spinor(om_c, +1)
L.check("invariants (symbolic): E eta E^T = g^-1; omega antisymmetric; nabla_mu gamma^nu = 0 for all 16 (mu, nu)",
        Z(E_cart * eta * E_cart.T - ginv) and all(Z(om_c[mu][a][b] + om_c[mu][b][a]) for mu in IDX for a in IDX for b in IDX)
        and Z(nabla_gamma_sym(E_cart, om_c)))
L.control("nabla gamma = 0 with the alternative slot-I omega", Z(nabla_gamma_sym(E_cart, spin_connection_paper(E_cart, g, Gam, coords, slot="I"))))
nab_n = [[sp.diff(n_lo[nu], coords[mu]) - sum(Gam[l_][mu][nu] * n_lo[l_] for l_ in IDX) for nu in IDX] for mu in IDX]
L.check("nabla_mu n_nu = 0 (inertial normal)  =>  boost parts omega^(chi)_{mu 0 jhat} = 0 for all mu: no parity-mixing pieces at all",
        Z([nab_n[mu][nu] for mu in IDX for nu in IDX]) and all(Z(om_c[mu][0][j]) for mu in IDX for j in SP))
nz = [(mu, a, b, om_c[mu][a][b]) for mu in IDX for a in IDX for b in IDX if not Z(om_c[mu][a][b])]
L.check(f"only omega^(chi)_{{0 12}} = -omega^(chi)_{{0 21}} = Om/c is non-zero: {nz}",
        len(nz) == 2 and Z(om_c[0][1][2] - Om / c) and Z(om_c[0][2][1] + Om / c))
L.check("Gamma^(chi)_0 = (Om/(2c)) gamma^1 gamma^2 = -(i Om/(2c)) Sigma^3 (even: block diagonal, commutes with gamma^0); Gamma^(chi)_k = 0",
        Z(G_c[0] + iu * Om / (2 * c) * Sig[3]) and all(Z(G_c[k]) for k in SP) and Z(comm(G_c[0], g0m)))


def make_ops(Efr, Gs, frozen=None, GsE=None, GsO=None):
    """Single-arrow operators of Sec. IV D and Eq. (NR_chi) (N = 1, tau = delta_0):
       E-> f = i hbar gamma^0 [D_0 f + chiE^i_0 D_i f],      g E<- = i hbar [D_0 g + chiE^i_0 D_i g] gamma^0   (no minus sign)
       O-> f = i hbar gamma^k chiE^i_k D_i f,                 g O<- = i hbar chiE^i_k (D_i g) gamma^k
       D_mu f = d_mu f + Gamma_mu f,  D_mu g = d_mu g - g Gamma_mu.
       GsE / GsO: connection used in the even / odd operators (controls).
       frozen: None (ordinary composition), 'E' (alternative rule, not the manuscript's: the outer derivative does not act on the inner chiE^i_k),
               'EG' (neither on chiE^i_k nor on Gamma_i)."""
    GsE = Gs if GsE is None else GsE
    GsO = Gs if GsO is None else GsO
    nI = [Efr[mu, 0] for mu in IDX]

    def Dc(mu, f, G):
        return f.diff(coords[mu]) + G[mu] * f

    def Dr(mu, g_, G):
        return g_.diff(coords[mu]) - g_ * G[mu]

    def Er(f):
        return iu * hbar * g0m * (Dc(0, f, GsE) / Nl + sum((nI[i] * Dc(i, f, GsE) for i in SP), Z41))

    def El(g_):
        return iu * hbar * (Dr(0, g_, GsE) / Nl + sum((nI[i] * Dr(i, g_, GsE) for i in SP), Z14)) * g0m

    def Or_(f, Ec=None, G=None):
        Ec = Efr if Ec is None else Ec
        G = GsO if G is None else G
        return iu * hbar * sum((gamma[k] * Ec[i, k] * Dc(i, f, G) for k in SP for i in SP), Z41)

    def Ol_(g_, Ec=None, G=None):
        Ec = Efr if Ec is None else Ec
        G = GsO if G is None else G
        return iu * hbar * sum((Ec[i, k] * Dr(i, g_, G) * gamma[k] for k in SP for i in SP), Z14)

    eps_ = Matrix(4, 4, lambda i, k: sp.Symbol(f"eps_{i}{k}"))
    Gt = [zeros(4)] + [Matrix(4, 4, lambda a, b, kk=kk: sp.Symbol(f"Gt{kk}_{a}{b}")) for kk in SP]
    back = {eps_[i, k]: Efr[i, k] for i in IDX for k in IDX}
    for kk in SP:
        back.update({Gt[kk][a, b]: GsO[kk][a, b] for a in range(4) for b in range(4)})

    def OrOr(f):
        if frozen is None:
            return Or_(Or_(f))
        inner = Or_(f, Ec=eps_, G=(Gt if frozen == "EG" else None))
        return Or_(inner).xreplace(back)

    def OlOl(g_):
        if frozen is None:
            return Ol_(Ol_(g_))
        inner = Ol_(g_, Ec=eps_, G=(Gt if frozen == "EG" else None))
        return Ol_(inner).xreplace(back)

    return dict(Er=Er, El=El, Or=Or_, Ol=Ol_, OrOr=OrOr, OlOl=OlOl)


def L_rel(ops, cf=1, wv=wst, fv=chi):
    """kappa chibar(-m c^2 + c E<->/2 + c O<->/2) chi, kappa = N = 1."""
    chib = wv.T * g0m
    return (-m * c**2 * (chib * fv)[0, 0] + c / 2 * ((chib * ops["Er"](fv))[0, 0] - (ops["El"](chib) * fv)[0, 0])
            + c / 2 * ((chib * ops["Or"](fv))[0, 0] - (ops["Ol"](chib) * fv)[0, 0]))


def L_NR(ops, kfac=Rational(1, 8), wv=wst, fv=chi):
    """Eq. (NR): kappa chibar'(-m c^2 + c E<->/2 + (O<-^2 - 2 O<- O-> + O->^2)/(8m)) chi', kappa = N = 1."""
    chib = wv.T * g0m
    return (-m * c**2 * (chib * fv)[0, 0] + c / 2 * ((chib * ops["Er"](fv))[0, 0] - (ops["El"](chib) * fv)[0, 0])
            + kfac / m * ((ops["OlOl"](chib) * fv)[0, 0] - 2 * (ops["Ol"](chib) * ops["Or"](fv))[0, 0] + (chib * ops["OrOr"](fv))[0, 0]))


def schr(wv=wst, fv=chi):
    """(i hbar/2) chi^dag d<->_t chi with d_t = c d_0."""
    return iu * hbar * c / 2 * ((wv.T * fv.diff(x0))[0, 0] - (wv.T.diff(x0) * fv)[0, 0])


def euler(F, f):
    """Euler operator E_f(F) = sum over the jets f_J present in F of (-D)_J dF/df_J (D = total derivative)."""
    res = sp.diff(F, f)
    for dv in F.atoms(sp.Derivative):
        if dv.expr == f:
            term = sp.diff(F, dv)
            for var in dv.variables:
                term = -sp.diff(term, var)
            res += term
    return res


def h_ref(f, sfac=Rational(1, 2), ssign=1, lsign=1, kin=Rational(1, 2)):
    """beta(m c^2 + p^2/(2m)) - Omega.(L + S), p^2 = -hbar^2 Laplacian."""
    return beta * (m * c**2 * f + kin / m * psq(f)) - OmJ(f, sfac=sfac, ssign=ssign, lsign=lsign)


def same_mod_div(F1, F2, fields=(wst, chi)):
    """F1 - F2 is a total divergence iff the Euler expressions agree for every component of chi^* and chi."""
    D = sp.expand(F1 - F2)
    return all(sp.expand(euler(D, fv[a])) == 0 for fv in fields for a in range(fv.shape[0]))


ops_c = make_ops(E_cart, G_c)
chibar = wst.T * g0m
L_adm = (iu * hbar * c / 2) * ((chibar * g0m * (chi.diff(x0) + G_c[0] * chi))[0, 0] - ((chibar.diff(x0) - chibar * G_c[0]) * g0m * chi)[0, 0])
gch = [sum((E_cart[mu, I_] * gamma[I_] for I_ in IDX), zeros(4)) for mu in IDX]
L_adm += (iu * hbar * c / 2) * Nl * sum(((chibar * gch[i] * (chi.diff(coords[i]) + G_c[i] * chi))[0, 0]
                                         - ((chibar.diff(coords[i]) - chibar * G_c[i]) * gch[i] * chi)[0, 0]) for i in SP)
L_adm += -Nl * m * c**2 * (chibar * chi)[0, 0]
L.check("seam: kappa chibar(-m c^2 + c E_chi<->/2 + c O_chi<->/2) chi with Eq. (NR_chi) = Eq. (LagAfterADM) (functions, exact)",
        Z(L_rel(ops_c) - L_adm))
LNR = L_NR(ops_c)
HNR = sp.expand(schr() - LNR)
der_t = [dv for dv in HNR.atoms(sp.Derivative) if x0 in dv.variables]
L.check("Schroedinger form: L^NR = (i hbar/2) chi^dag d<->_t chi - H^NR with H^NR free of any time derivative (incl. mixed second derivatives)",
        len(der_t) == 0)
H_ref = (wst.T * h_ref(chi))[0, 0]
L.check("Eq. (NR): H^NR = chi^dag[beta(m c^2 + p^2/(2m)) - Omega.(L+S)]chi up to a spatial total derivative (Euler in chi^* and chi)",
        same_mod_div(HNR, H_ref))
L.check("... and not pointwise: a divergence is needed (H^NR - chi^dag h chi != 0)", not Z(HNR - H_ref))
Hupper = sp.expand(HNR.xreplace({wst[2]: 0, wst[3]: 0, chi[2]: 0, chi[3]: 0}).doit())
href_up = (Matrix([wst[0], wst[1]]).T * (m * c**2 * Matrix([chi[0], chi[1]]) + psq(Matrix([chi[0], chi[1]])) / (2 * m)
                                       - Om * (y1 * p(2, Matrix([chi[0], chi[1]])) - y2 * p(1, Matrix([chi[0], chi[1]])))
                                       - Om * hbar / 2 * sigma_z * Matrix([chi[0], chi[1]])))[0, 0]
L.check("upper components: H^NR = phi^dag[m c^2 + p^2/(2m) - Om (L_z + (hbar/2) sigma_z)]phi up to a divergence (Pauli spinor phi)",
        same_mod_div(Hupper, href_up, fields=(Matrix([wst[0], wst[1]]), Matrix([chi[0], chi[1]]))))
mix = sp.expand(HNR.xreplace({wst[0]: 0, wst[1]: 0, chi[2]: 0, chi[3]: 0}).doit())
L.check("H^NR is even: no coupling between upper and lower components (to O(1/m))", mix == 0)
# controls
L.control("reference with +Omega.S", same_mod_div(HNR, (wst.T * h_ref(chi, ssign=-1))[0, 0]))
L.control("reference with S = hbar Sigma", same_mod_div(HNR, (wst.T * h_ref(chi, sfac=1))[0, 0]))
L.control("reference without -Omega.L", same_mod_div(HNR, (wst.T * h_ref(chi, lsign=0))[0, 0]))
L.control("reference with p^2/m (factor 1 instead of 1/2)", same_mod_div(HNR, (wst.T * h_ref(chi, kin=1))[0, 0]))
L.control("Eq. (NR) with 1/(4m) in place of 1/(8m)", same_mod_div(sp.expand(schr() - L_NR(ops_c, kfac=Rational(1, 4))), H_ref))
ops_noG = make_ops(E_cart, G_c, GsE=[zeros(4)] * 4)
HNR_noG = sp.expand(schr() - L_NR(ops_noG))
L.control("spin connection suppressed in E_chi (Gamma_0 dropped)", same_mod_div(HNR_noG, H_ref))
L.check("... the deficit is exactly the spin-rotation term: H^NR(no Gamma) = chi^dag[... - Omega.L]chi, i.e. -Omega.S comes from Gamma^(chi)_0 in E_chi",
        same_mod_div(HNR_noG, (wst.T * h_ref(chi, lsign=1, ssign=0))[0, 0]))
L.control("alternative rule (outer derivative not acting on the inner chiE) = ordinary composition in this triad",
          Z(sp.expand(L_NR(make_ops(E_cart, G_c, frozen="EG")) - LNR)), expect="NOT DISCRIMINATING")
# O(1/m) odd remainder of S43: (-E_L O_R + E_R O_R + O_L E_L - O_L E_R)/4 per 1/m
Er, El, Or_, Ol_ = ops_c["Er"], ops_c["El"], ops_c["Or"], ops_c["Ol"]
Rodd = (-(El(chibar) * Or_(chi))[0, 0] + (chibar * Er(Or_(chi)))[0, 0] + (El(Ol_(chibar)) * chi)[0, 0] - (Ol_(chibar) * Er(chi))[0, 0]) / (4 * m)
Rodd = sp.expand(Rodd)
L.check("S43 odd remainder at O(1/m) is odd here (vanishes for chi, chi^* both upper or both lower)",
        sp.expand(Rodd.xreplace({wst[2]: 0, wst[3]: 0, chi[2]: 0, chi[3]: 0}).doit()) == 0
        and sp.expand(Rodd.xreplace({wst[0]: 0, wst[1]: 0, chi[0]: 0, chi[1]: 0}).doit()) == 0)
L.check("... and is a total divergence on this background (Euler = 0): no second FW step is needed at O(1/m)", same_mod_div(Rodd, 0))
Er2, El2 = ops_noG["Er"], ops_noG["El"]
Rodd_noG = sp.expand((-(El2(chibar) * Or_(chi))[0, 0] + (chibar * Er2(Or_(chi)))[0, 0] + (El2(Ol_(chibar)) * chi)[0, 0]
                      - (Ol_(chibar) * Er2(chi))[0, 0]) / (4 * m))
L.control("odd remainder with Gamma_0 dropped from E_chi is a divergence (it is not: the cancellation needs L + S)", same_mod_div(Rodd_noG, 0))
# before the redefinition: the odd part carries D_t (co-moving tetrad, P1 of S63: E^(n) = (17/8, 0, 15/8, 0))
Dt, D1, D2, D3 = symbols("Dt D1 D2 D3")
En_P1 = (Rational(17, 8), 0, Rational(15, 8), 0)
O_before = iu * hbar * (En_P1[2] * Dt * gamma[2] + D1 * gamma[1] + Rational(8, 17) * D2 * gamma[2] + D3 * gamma[3])   # legs rho, boosted phi (1/gamma), z
L.check("before the redefinition (S63 P1): O->^2 contains hbar^2 (E^(n)_2/N)^2 D_t^2 = (225/64) hbar^2 D_t^2, and E has prefactor gamma_v = 17/8: "
        "Eq. (NR) is not of Schroedinger form", Z(sp.expand(O_before * O_before).diff(Dt, 2) / 2 - hbar**2 * Rational(225, 64) * I4))

# ============================================================================= (f) cylindrical triad (output of K) and the composition rule
print(f"  [time] Cartesian part done at {time.time() - T0:.0f} s")
print("  --- (f) cylindrical triad: spin-connection assignment and the composition rule for repeated arrows")
rho = sqrt(y1**2 + y2**2)
E_cyl = frame(n_up, [Matrix([0, y1 / rho, y2 / rho, 0]), Matrix([0, -y2 / rho, y1 / rho, 0]), Matrix([0, 0, 0, 1])])
om_y = spin_connection_paper(E_cyl, g, Gam, coords)
G_y = Gamma_spinor(om_y, +1)
chh = sqrt((rho + y1) / (2 * rho))
shh = y2 / (2 * rho * chh)
Tphi = chh * I4 - shh * g12                                     # chi_cyl = T_phi chi_cart (sign fixed in S63: s = -1)
Tphi_inv = chh * I4 + shh * g12
chic = Matrix([sp.Function(f"chic{a}")(*coords) for a in range(4)])
wc = Matrix([sp.Function(f"wc{a}")(*coords) for a in range(4)])
PTS = [({y1: Rational(7, 5), y2: Rational(24, 5), y3: Rational(7, 3), Om: 3 * c / 17}, "Q1 (y=(7/5,24/5,7/3), Om=3c/17)"),
       ({y1: Rational(119, 26), y2: Rational(-60, 13), y3: Rational(-2, 5), Om: -10 * c / 97}, "Q2 (y=(119/26,-60/13,-2/5), Om=-10c/97)")]


def freeze_eval(expr, sub):
    """replace field jets by symbols (same symbol for the same jet), then substitute the rational point; exact expand."""
    reps = {}
    for k_, dv in enumerate(sorted(expr.atoms(sp.Derivative), key=sp.default_sort_key)):
        reps[dv] = sp.Symbol(f"J{k_}")
    e1 = expr.xreplace(reps)
    reps2 = {fn: sp.Symbol(f"F_{fn.func.__name__}") for fn in e1.atoms(AppliedUndef)}
    return sp.expand(e1.xreplace(reps2).xreplace(sub))


for sub, lab in PTS:
    nab = [freeze_eval(x_, sub) for x_ in nabla_gamma_sym(E_cyl, om_y)]
    nom = [sp.expand(sum(n_up[mu] * om_y[mu][a][b] for mu in IDX).xreplace(sub)) for a in SP for b in SP]
    L.check(f"[{lab}] cylindrical triad: nabla gamma = 0 (16) and n^mu omega^(chi)_{{mu ihat jhat}} = 0; spatial Gamma^(chi)_k != 0 "
            f"(Gamma_1, Gamma_2 = {[sp.expand(G_y[k].xreplace(sub)[0, 0]) for k in (1, 2)]} x Sigma^3 entries)",
            Z(nab) and Z(nom) and not all(Z(G_y[k].xreplace(sub)) for k in SP))
    L.check(f"[{lab}] even operator: connection part i hbar gamma^0 (Gamma_0 + n^i Gamma_i) = i hbar gamma^0 n^mu Gamma_mu = 0",
            Z((G_y[0] + sum((n_up[i] * G_y[i] for i in SP), zeros(4))).xreplace(sub)))

# (i) ordinary composition: Eq. (NR) is covariant under the static rotation chi_cyl = T_phi chi -- pointwise, every word separately
ops_y = make_ops(E_cyl, G_y)
LNR_y = L_NR(ops_y, wv=wc, fv=chic)
HNR_y = schr(wc, chic) - LNR_y
Tstar = chh * I4 - shh * g12.conjugate()                        # T_phi^* (chh, shh real)
L.check("T_phi unitary: T_phi^dag T_phi = 1 (symbolic: chh^2 + shh^2 = 1 imposed by the explicit forms, checked at Q1, Q2)",
        all(Z((Tstar.T * Tphi - I4).xreplace(sub)) for sub, _ in PTS))
sub_f = {**{chic[a]: (Tphi * chi)[a] for a in range(4)}, **{wc[a]: (Tstar * wst)[a] for a in range(4)}}
HNR_yT = HNR_y.subs(sub_f).doit()
for sub, lab in PTS:
    L.check(f"[{lab}] cyl (K output), ordinary composition, Gamma^(chi)_k kept in O_chi: H^NR_cyl[T_phi chi] = H^NR_cart[chi] POINTWISE "
            f"(so h^NR_cyl = T_phi[beta(m c^2 + p^2/2m) - Omega.(L+S)]T_phi^-1; -Omega.J = -Om p_phi on chi_cyl)",
            freeze_eval(HNR_yT - HNR, sub) == 0)
print(f"  [time] cylindrical covariance done at {time.time() - T0:.0f} s")
# (ii), (iii): a variant changes the O(1/m) physics iff its Delta L (only the words that differ) is not a divergence (Euler != 0)
chib_c = wc.T * g0m
OrOr_full, OlOl_full = ops_y["OrOr"](chic), ops_y["OlOl"](chib_c)
Or_full, Ol_full = ops_y["Or"](chic), ops_y["Ol"](chib_c)
# -- Gamma^(chi)_k suppressed in O_chi (it cancels in E_chi anyway): Delta L from the O^2 words
ops_n = make_ops(E_cyl, G_y, GsO=[zeros(4)] * 4)
dL_n = ((ops_n["OlOl"](chib_c) - OlOl_full) * chic)[0, 0] + (chib_c * (ops_n["OrOr"](chic) - OrOr_full))[0, 0] \
    - 2 * ((ops_n["Ol"](chib_c) * ops_n["Or"](chic))[0, 0] - (Ol_full * Or_full)[0, 0])
dL_n = dL_n / (8 * m)
L.control("cyl, Gamma^(chi)_k suppressed in O_chi: same O(1/m) Hamiltonian up to a divergence (Euler of Delta L = 0 at Q1, Q2; "
          "evaluated lazily, stops at the first non-zero component)",
          all(freeze_eval(euler(dL_n, f_[a]), sub) == 0 for sub, _ in PTS for f_ in (wc, chic) for a in range(4)))
print(f"  [time] Gamma-suppressed variant done at {time.time() - T0:.0f} s")
# -- alternative rule, NOT the one of the manuscript: the outer derivative of O->O-> (O<-O<-) does not act on the inner chiE^i_k.
#    Analytic difference (second route): with a_{kl}^j = chiE^i_k d_i chiE^j_l,
#      Delta_R f = (O->O->)_rule f - (O->O->) f = hbar^2 gamma^k gamma^l a_{kl}^j D_j f,
#      g Delta_L = g (O<-O<-)_rule - g (O<-O<-) = hbar^2 a_{kl}^j (D_j g) gamma^l gamma^k.
a_kl = {(k, l): [sum(E_cyl[i, k] * sp.diff(E_cyl[j, l], coords[i]) for i in SP) for j in SP] for k in SP for l in SP}
Dc_ = lambda j, f: f.diff(coords[j]) + G_y[j] * f
Dr_ = lambda j, g_: g_.diff(coords[j]) - g_ * G_y[j]
DeltaR = hbar**2 * sum((gamma[k] * gamma[l] * a_kl[(k, l)][j - 1] * Dc_(j, chic) for k in SP for l in SP for j in SP), Z41)
DeltaL = hbar**2 * sum((a_kl[(k, l)][j - 1] * Dr_(j, chib_c) * gamma[l] * gamma[k] for k in SP for l in SP for j in SP), Z14)
ops_E = make_ops(E_cyl, G_y, frozen="E")
ops_EG = make_ops(E_cyl, G_y, frozen="EG")
rR_E, rL_E = ops_E["OrOr"](chic), ops_E["OlOl"](chib_c)
rR_EG, rL_EG = ops_EG["OrOr"](chic), ops_EG["OlOl"](chib_c)
for sub, lab in PTS:
    L.check(f"[{lab}] alternative rule, implementation = analytic Delta_R, Delta_L (second route, pointwise)",
            all(freeze_eval(x_, sub) == 0 for x_ in list(rR_E - OrOr_full - DeltaR) + list(rL_E - OlOl_full - DeltaL)))
    L.check(f"[{lab}] alternative rule with Gamma_i also not differentiated = rule with chiE only, pointwise "
            f"(the extra term ~ gamma^k gamma^l chiE_k chiE_l d d phi vanishes: phi harmonic)",
            all(freeze_eval(x_, sub) == 0 for x_ in list(rR_EG - rR_E) + list(rL_EG - rL_E)))
L.check("a_{kl}^j non-zero only for k = phi-hat: (phi-hat.grad) rho-hat = phi-hat/rho, (phi-hat.grad) phi-hat = -rho-hat/rho (at Q1, Q2)",
        all(Z(Matrix(a_kl[(2, 1)]).xreplace(sub) - Matrix([-y2, y1, 0]).xreplace(sub) / (y1**2 + y2**2).xreplace(sub))
            and Z(Matrix(a_kl[(2, 2)]).xreplace(sub) + Matrix([y1, y2, 0]).xreplace(sub) / (y1**2 + y2**2).xreplace(sub))
            and all(Z(Matrix(a_kl[(k, l)]).xreplace(sub)) for k in SP for l in SP if (k, l) not in ((2, 1), (2, 2))) for sub, _ in PTS))
dL_E = ((DeltaL * chic)[0, 0] + (chib_c * DeltaR)[0, 0]) / (8 * m)        # Eq. (NR) with the rule minus Eq. (NR) ordinary
eul_E = [euler(dL_E, f_[a]) for f_ in (wc, chic) for a in range(4)]
L.check("cyl (K output): the alternative rule would change the O(1/m) Hamiltonian -- Delta L is NOT a divergence (Euler != 0 at Q1 and Q2)",
        all(not all(freeze_eval(e_, sub) == 0 for e_ in eul_E) for sub, _ in PTS))
pphi = lambda f: -iu * hbar * (y1 * f.diff(y2) - y2 * f.diff(y1))         # p_phi = -i hbar d_phi
dL_pred = -(chib_c * (hbar / (4 * m * rho**2) * Sig[3] * pphi(chic) - hbar**2 / (8 * m * rho**2) * chic))[0, 0]
eul_d = [euler(dL_E - dL_pred, f_[a]) for f_ in (wc, chic) for a in range(4)]
L.check("cyl: Delta H(alternative rule) = chi_cyl^dag beta[(hbar/(4 m rho^2)) Sigma^3 p_phi - hbar^2/(8 m rho^2)] chi_cyl up to a divergence (Euler, Q1, Q2)",
        all(all(freeze_eval(e_, sub) == 0 for e_ in eul_d) for sub, _ in PTS))
dh_cyl = -Matrix([euler(dL_E, wc[a]) for a in range(4)])                  # Delta h acting on chi_cyl  (Delta H = -Delta L)
dh_cart = Tphi_inv * dh_cyl.subs({chic[a]: (Tphi * chi)[a] for a in range(4)}).doit()
LzS = beta * hbar / (4 * m * rho**2) * Sig[3] * pphi(chi)                # beta (hbar/(4 m rho^2)) Sigma^3 L_z on chi_cart (p_phi = L_z there)
L.check("cyl: in Cartesian-frame language the alternative rule adds a spurious spin-orbit term beta S_z L_z/(2 m rho^2) = beta (hbar/(4 m rho^2)) Sigma^3 L_z "
        "(T_phi^-1 Delta h T_phi, Q1, Q2)", all(all(freeze_eval(x_, sub) == 0 for x_ in list(dh_cart - LzS)) for sub, _ in PTS))
L.control("cyl: spurious term with the opposite sign", all(all(freeze_eval(x_, sub) == 0 for x_ in list(dh_cart + LzS)) for sub, _ in PTS))
print(f"  [time] composition-rule variants done at {time.time() - T0:.0f} s")
L.finish()
