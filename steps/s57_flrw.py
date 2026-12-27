"""S57 -- Spatially flat FLRW worked example (Appendix A 2).

g = diag(1, -a^2, -a^2, -a^2), a = a_sc(t) a GENERIC positive function, x^0 = c t, diagonal vierbein, free fermion (A = 0),
constant-time foliation t(x) = x^0/c, spatial labels y^i = x^i.  All derivatives d_0 = (1/c) d_t are taken with c explicit,
adot = da/dt.  Spinor components are independent functions psi_a(t,x), psid_a(t,x) (psid = psi^dagger as an independent row),
so every identity below is an off-shell identity in the jet variables unless "on shell" is stated.

Claims:
 (a) N = 1, N^mu = 0, T^{-1} = 1, K = a^{-3/2}, n^mu omega^(chi)_{mu ihat jhat} = 0, hence H = eps_E  (H defined by L = (i hbar/2) chi^dag d<->_t chi - H)
 (b) eps_E(psi) contains a^3 m c^2 psibar psi;  {psi_a, psi^dag_b} = a^{-3} delta_ab delta^3   (from Eq. QuantADM)
 (c) after psi = a^{-3/2} chi: time-independent kinetic kernel and normalization; Hubble spin-connection terms cancel in eps_E;
     eps_E^FLRW = chibar[-(i hbar c/(2a)) gamma^k d<->_k + m c^2] chi   (Eq. (EnergyFLRW))
 (d) dE_E/dt = int d^3x d_t eps_E|_chi = -(adot/a) int chibar[-i hbar c gamma^k d<->_k/(2a)] chi   on shell, zero boundary flux (Appendix A 2)
 (e) d_t of the pre-redefinition density at fixed psi vs (d)
Zero test: exact() = numerator of together(expand(z)), expanded; a rational-function identity in algebraically independent jet
generators (a, adot, field components and their derivatives) is decided exactly by this.  No simplify, no floats.
"""
import sys, os
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # repository root (common.py)
sys.path.insert(0, ROOT)
from common import gamma, eta, IDX, I4, comm, acomm, dagger, Ledger, gamma_world, christoffel, spin_connection_paper
import sympy as sp
from sympy import Matrix, Rational, zeros, symbols, I as iu
from sympy.matrices import MatrixBase


# ----------------------------------------------------------------------------- exact zero test and controls
def exact(z):
    z = sp.expand(z)
    if z == 0:
        return sp.Integer(0)
    return sp.expand(sp.numer(sp.together(z)))


def iszero(z):
    if isinstance(z, MatrixBase):
        return all(exact(w) == 0 for w in z)
    if isinstance(z, (list, tuple)):
        return all(iszero(w) for w in z)
    return exact(z) == 0


L = Ledger("S57", "FLRW worked example: K, H = eps_E, Hubble spin connection, energy balance (Appendix A 2)")
CTRL = {"KILLED": 0, "SURVIVED": 0, "NOT DISCRIMINATING": 0}


def chk(label, z):
    if isinstance(z, (list, tuple)):
        z = Matrix([exact(w) for w in z])
    return L.check(label, z, simp=exact)


def ctrl(label, z):
    """A control: the residual of a deliberately wrong statement must be NONZERO (KILLED)."""
    L.n += 1
    v = "SURVIVED" if iszero(z) else "KILLED"
    CTRL[v] += 1
    if v == "SURVIVED":
        L.fails += 1
    print(f"  [CTRL {v}] {label}")


# ----------------------------------------------------------------------------- geometry
t, x1, x2, x3 = symbols("t x1 x2 x3", real=True)
X = (t, x1, x2, x3)
c, hbar, m = symbols("c hbar m", positive=True)
a = sp.Function("a", positive=True)(t)
ad = sp.diff(a, t)                     # adot = da/dt  (NOT d/d(ct))
A = symbols("A", positive=True)       # placeholder for explicit-time differentiation


def d(mu, f):
    """partial_mu with x^0 = c t:  d_0 = (1/c) d_t."""
    if isinstance(f, MatrixBase):
        return f.applyfunc(lambda w: d(mu, w))
    return sp.diff(f, t) / c if mu == 0 else sp.diff(f, X[mu])


g = sp.diag(1, -a**2, -a**2, -a**2)
ginv = sp.diag(1, -1 / a**2, -1 / a**2, -1 / a**2)


def christoffel_c(g, ginv):
    """Gamma^nu_{mu sigma} with the c-explicit derivative d()."""
    dg = [[[d(mm, g[r, s]) for s in IDX] for r in IDX] for mm in IDX]
    return [[[sum(ginv[nu, r] * (dg[mu][r][s] + dg[s][r][mu] - dg[r][mu][s]) for r in IDX) / 2
              for s in IDX] for mu in IDX] for nu in IDX]


def omega_c(E, g, Gam, slot="J"):
    """omega_{mu IJ} = g_{nu lam} E^lam_I (d_mu E^nu_J + Gamma^nu_{mu s} E^s_J)  (Sec. II: derivative on slot J)."""
    om = [[[0] * 4 for _ in IDX] for _ in IDX]
    for mu in IDX:
        for Aa in IDX:
            nab = [d(mu, E[nu, Aa]) + sum(Gam[nu][mu][s] * E[s, Aa] for s in IDX) for nu in IDX]
            for B in IDX:
                val = sp.expand(sum(g[nu, lam] * E[lam, B] * nab[nu] for nu in IDX for lam in IDX))
                if slot == "J":
                    om[mu][B][Aa] = val
                else:
                    om[mu][Aa][B] = val
    return om


def Gspin(om, sign=+1):
    return [sign * sum((om[mu][I][J] * comm(gamma[I], gamma[J]) / 8 for I in IDX for J in IDX), zeros(4)) for mu in IDX]


def invariants(tag, E, e=None):
    """e^T E = 1, {gamma^mu,gamma^nu} = 2 g^{mu nu}, omega antisymmetric, vierbein postulate, nabla_mu gamma^nu = 0 (all mu,nu)."""
    if e is not None:
        chk(f"[{tag}] e^T E = 1", e.T * E - I4)
        chk(f"[{tag}] g_{{mu nu}} = e_mu^I e_nu^J eta_IJ", e * eta * e.T - g)
    chk(f"[{tag}] g^{{mu nu}} = E^mu_I E^nu_J eta^IJ", E * eta * E.T - ginv)
    gw = gamma_world(E)
    chk(f"[{tag}] {{gamma^mu, gamma^nu}} = 2 g^{{mu nu}} (16 pairs)", Matrix.vstack(*[acomm(gw[mm], gw[nn]) - 2 * ginv[mm, nn] * I4 for mm in IDX for nn in IDX]))
    Gam = christoffel_c(g, ginv)
    om = omega_c(E, g, Gam)
    chk(f"[{tag}] omega_{{mu IJ}} antisymmetric", [om[mm][I][J] + om[mm][J][I] for mm in IDX for I in IDX for J in IDX])
    post = [d(mm, E[nn, I]) + sum(Gam[nn][mm][r] * E[r, I] for r in IDX) + sum(om[mm][I][K] * eta[K, K] * E[nn, K] for K in IDX)
            for mm in IDX for nn in IDX for I in IDX]
    chk(f"[{tag}] vierbein postulate d E + Gamma E + omega_mu I^J E_J = 0 (64 components)", post)
    G = Gspin(om)

    def nabla_gamma(Gs):
        return Matrix.vstack(*[d(mm, gw[nn]) + sum((Gam[nn][mm][l] * gw[l] for l in IDX), zeros(4)) + comm(Gs[mm], gw[nn])
                               for mm in IDX for nn in IDX])
    chk(f"[{tag}] nabla_mu gamma^nu = 0 for all 16 (mu,nu), Gamma_mu = +omega[g,g]/8", nabla_gamma(G))
    return gw, Gam, om, G, nabla_gamma


# ============================================================================= 0. invariants on the diagonal FLRW vierbein
E = sp.diag(1, 1 / a, 1 / a, 1 / a)          # E[mu, I]
e = sp.diag(1, a, a, a)                      # e[mu, I]
gw, Gam, om, G, nabla_gamma = invariants("FLRW diag", E, e)
ctrl("invariant control: Gamma_mu -> -Gamma_mu breaks nabla_mu gamma^nu = 0", nabla_gamma([-Gm for Gm in G]))
chk("-g = a^6  (=> sqrt(-g) = a^3 for a > 0)", -g.det() - a**6)
sqrtmg = a**3

# second implementation of omega: common.spin_connection_paper in x^0 coordinates with A0(x0), then x^0 -> c t
x0 = symbols("x0", real=True)
A0 = sp.Function("A0", positive=True)(x0)
E0c = sp.diag(1, 1 / A0, 1 / A0, 1 / A0)
g0c = sp.diag(1, -A0**2, -A0**2, -A0**2)
g0i = sp.diag(1, -1 / A0**2, -1 / A0**2, -1 / A0**2)
om_common = spin_connection_paper(E0c, g0c, christoffel(g0c, g0i, [x0, x1, x2, x3]), [x0, x1, x2, x3])
to_t = lambda z: sp.sympify(z).xreplace({sp.Derivative(A0, x0): ad / c}).xreplace({A0: a})
chk("omega from common.spin_connection_paper (x^0 coords, A0(x0)) == own c-explicit omega after x^0 = c t",
    [to_t(om_common[mm][I][J]) - om[mm][I][J] for mm in IDX for I in IDX for J in IDX])

# ============================================================================= (a) foliation data, K, boost, omega^(chi)
print("  --- (a) lapse, shift, E^(n), boost, K, n^mu omega^(chi)")
dct = [d(mm, c * t) for mm in IDX]                         # d_mu (c t(x)), t(x) = x^0/c
N = 1 / sp.sqrt(sum(ginv[i, j] * dct[i] * dct[j] for i in IDX for j in IDX))
chk("lapse N = (g^{mu nu} d_mu ct d_nu ct)^(-1/2) = 1", N - 1)
n_lo = Matrix([N * dct[mm] for mm in IDX]); n_up = ginv * n_lo
tau = Matrix([1, 0, 0, 0])                                 # x^mu(t, y) = (c t, y^i)  => tau^mu = d x^mu / d(ct)
chk("tau^mu d_mu(ct) = 1", (tau.T * Matrix(dct))[0, 0] - 1)
chk("shift N^mu = tau^mu - N n^mu = 0", tau - N * n_up)
chk("n_mu n^mu = 1", (n_lo.T * n_up)[0, 0] - 1)
gamma_t = sum((gw[mm] * dct[mm] for mm in IDX), zeros(4))
chk("gamma_t = gamma^mu d_mu(ct) = gamma^0", gamma_t - gamma[0])
En = E.T * n_lo                                            # E^(n)_I = n_mu E^mu_I
chk("E^(n)_I = (1, 0, 0, 0)  (E^(n) = 0: continuous limit of K, Sec. III A)", En - Matrix([1, 0, 0, 0]))
# boost from the explicit components at Sec. III;  M[I, J] = Lambda_J^I
E0n, Ev = En[0], [En[1], En[2], En[3]]
Mb = zeros(4)
Mb[0, 0] = E0n
for j in range(3):
    Mb[0, j + 1] = -Ev[j]                      # Lambda_jhat^0
    Mb[j + 1, 0] = eta[j + 1, j + 1] * Ev[j]   # Lambda_0^ihat = eta^{ii} E_i
    for i in range(3):
        Mb[i + 1, j + 1] = (1 if i == j else 0) - Ev[j] * Ev[i] * eta[i + 1, i + 1] / (E0n + 1)
chk("Lambda (Sec. III) = identity", Mb - I4)
chiE = E * Mb
chk("boosted vierbein chiE^mu_J = E^mu_I Lambda_J^I = E^mu_J (diagonal FLRW)", chiE - E)
chk("chiE^mu_0 = n^mu", chiE[:, 0] - n_up)
h_up = ginv - n_up * n_up.T; h_lo = g - n_lo * n_lo.T
chiE_printed = Matrix(4, 3, lambda mm, ih: sum(E[nu, ih + 1] * h_up[mm, r] * h_lo[r, al] * ((1 if al == nu else 0) - n_lo[nu] * E[al, 0] / (1 + En[0]))
                                           for nu in IDX for r in IDX for al in IDX))
chk("explicit chiE^mu_ihat formula (Sec. III A) reproduces E^mu_ihat", chiE_printed - E[:, 1:])
C0 = sp.sqrt((E0n + 1) / 2); Cmag = sp.sqrt((E0n - 1) / 2)
chk("C^+_0 = 1 and |C^+_ihat| = sqrt((E0-1)/2) = 0  =>  T^{-1} = C^+_I gamma^0 gamma^I = 1", [C0 - 1, Cmag])
Km2 = sqrtmg * gamma[0] * gamma_t                          # defining equation sqrt(-g) gamma^0 gamma_t = K^{-2}
chk("K^{-2} = sqrt(-g) gamma^0 gamma_t = a^3 * 1  (positive definite => unique positive root)", Km2 - a**3 * I4)
K = a**Rational(-3, 2)
chk("K = a^{-3/2}:  sqrt(-g) K gamma^0 gamma_t K = 1", sqrtmg * K * gamma[0] * gamma_t * K - I4)
chk("K = (-g)^{-1/4} sqrt(N) (Sec. III rescaling part):  K^4 (-g) = N^2", K**4 * (-g.det()) - N**2)
ctrl("control K = a^{-1}: sqrt(-g) K gamma^0 gamma_t K != 1", sqrtmg * (1 / a)**2 * gamma[0] * gamma_t - I4)
ctrl("control K = a^{-1/2}: sqrt(-g) K gamma^0 gamma_t K != 1", sqrtmg * (1 / a) * gamma[0] * gamma_t - I4)
om_chi = omega_c(chiE, g, Gam)
G_chi = Gspin(om_chi)
gw_chi = gamma_world(chiE)
chk("n^mu omega^(chi)_{mu ihat jhat} = 0 (9 components)", [sum(n_up[mm] * om_chi[mm][i][j] for mm in IDX) for i in (1, 2, 3) for j in (1, 2, 3)])
chk("omega^(chi)_{0 IJ} = 0 entirely (Gamma^(chi)_0 = 0)", [om_chi[0][I][J] for I in IDX for J in IDX])

# ----------------------------------------------------------------------------- spinor fields and densities
def fields(name):
    col = Matrix([sp.Function(f"{name}{k}")(*X) for k in range(4)])
    row = Matrix([[sp.Function(f"{name}d{k}")(*X) for k in range(4)]])
    return col, row


psi, psid = fields("psi")
chi, chid = fields("chi")


def bil(fb, Mm, f, mu, Gs):
    """fb Mm D_mu f - (D_mu fb) Mm f  with D_mu f = (d_mu + Gs_mu) f, D_mu fb = d_mu fb - fb Gs_mu (Eqs. (DerSymmBEfore), (SymmDer))."""
    return (fb * Mm * (d(mu, f) + Gs[mu] * f) - (d(mu, fb) - fb * Gs[mu]) * Mm * f)[0, 0]


def lagr(f, fd, gws, Gs, dens):
    fb = fd * gamma[0]
    kin = sum(bil(fb, gws[mm], f, mm, Gs) for mm in IDX)
    return dens * (iu * hbar * c / 2 * kin - m * c**2 * (fb * f)[0, 0])


def eps_from_T(f, fd, gws, Gs, dens, n_lo, N):
    """eps_E = (sqrt(-g)/N) n_mu n_nu T^{mu nu},  T^{mu nu} = (i hbar c/4) psibar(g^mu D<->^nu + g^nu D<->^mu)psi - g^{mu nu} L/sqrt(-g)  (Sec. IV C)."""
    fb = fd * gamma[0]
    Lg = lagr(f, fd, gws, Gs, dens)
    B = [[bil(fb, gws[mm], f, lam, Gs) for lam in IDX] for mm in IDX]
    Bup = [[sum(ginv[nn, lam] * B[mm][lam] for lam in IDX) for nn in IDX] for mm in IDX]
    tot = 0
    for mm in IDX:
        for nn in IDX:
            w = n_lo[mm] * n_lo[nn]
            if w == 0:
                continue
            tot += w * (iu * hbar * c / 4 * (Bup[mm][nn] + Bup[nn][mm]) - ginv[mm, nn] * Lg / dens)
    return dens / N * tot


def kin_spatial(f, fd, coef):
    """f^bar [ coef * sum_k gamma^khat d<->_k ] f   (plain partial derivatives)."""
    fb = fd * gamma[0]
    return coef * sum((fb * gamma[k] * d(k, f) - d(k, fb) * gamma[k] * f)[0, 0] for k in (1, 2, 3))


def mass(f, fd):
    return ((fd * gamma[0]) * f)[0, 0]


# ============================================================================= (b) before the redefinition
print("  --- (b) eps_E and anticommutator before the redefinition")
eps_psi = eps_from_T(psi, psid, gw, G, sqrtmg, n_lo, N)
eps_psi_expected = a**3 * (kin_spatial(psi, psid, -iu * hbar * c / (2 * a)) + m * c**2 * mass(psi, psid))
chk("eps_E(psi) from T^{mu nu} = a^3 psibar[-(i hbar c/(2a)) gamma^k d<->_k + m c^2] psi  (normal-derivative and Hubble terms drop out off shell)",
    eps_psi - eps_psi_expected)
# printed general formula Sec. IV C specialised (gamma^(y)i = gamma^i, N^(y)i = 0, D^(y)_i = D_i)
Ny = [0, 0, 0]
eps_before = sqrtmg / N * (-iu * hbar * c / 2 * sum(bil(psid * gamma[0], gw[i] + Ny[i - 1] * gamma_t, psi, i, G) for i in (1, 2, 3)) + m * c**2 * mass(psi, psid))
chk("printed Sec. IV C formula (with D incl. Gamma) equals the T^{mu nu} route", eps_before - eps_psi)
chk("coefficient of m c^2 in eps_E(psi) is a^3 psibar psi  (Appendix A 2)", sp.diff(eps_psi, m) / c**2 - a**3 * mass(psi, psid))
ctrl("control: coefficient a^2 psibar psi", sp.diff(eps_psi, m) / c**2 - a**2 * mass(psi, psid))
# anticommutator, route 1: Eq. QuantADM {psi, psibar} = N^2 gamma_t delta_sigma / sqrt(-g);  delta_sigma = delta^3 since d_0(ct(x)) = 1
acom_QA = N**2 * gamma_t * gamma[0] / sqrtmg                # {psi_a, psi^dag_b} = {psi, psibar} gamma^0
chk("Eq.(QuantADM): {psi_a, psi^dag_b} = N^2 (gamma_t gamma^0)_ab / sqrt(-g) = a^{-3} delta_ab", acom_QA - a**-3 * I4)
chk("delta_sigma = delta^3: d(ct(x))/dx^0 = 1 (Jacobian of the foliation delta)", dct[0] - 1)
# route 2: invert the temporal kinetic kernel of L(psi):  L ⊃ (i hbar/2) psi^dag M d<->_t psi  =>  {psi, psi^dag} = M^{-1}
L_psi = lagr(psi, psid, gw, G, sqrtmg)
Mkin_psi = Matrix(4, 4, lambda i, j: sp.diff(sp.diff(L_psi, psid[i]), sp.Derivative(psi[j], t)) * 2 / (iu * hbar))
chk("temporal kinetic kernel of L(psi) is M = a^3 * 1 (time dependent)", Mkin_psi - a**3 * I4)
chk("M^{-1} equals the QuantADM anticommutator (two routes agree)", Mkin_psi.inv() - acom_QA)
ctrl("control: {psi, psi^dag} = a^{-2}", acom_QA - a**-2 * I4)

# ============================================================================= (a) H = eps_E after the redefinition
print("  --- (a) Hamiltonian density after psi = a^{-3/2} chi")
L_chi = lagr(K * chi, K * chid, gw, G, sqrtmg)              # original Lagrangian, field substituted (rescaling derivatives included)
L_red = lagr(chi, chid, gw_chi, G_chi, N)                  # Eq.(LagAfterRed): N chibar[(i hbar c/2) gamma_chi D<-> - m c^2] chi
chk("substituted original Lagrangian == Eq.(LagAfterRed) with Gamma^(chi) from Eq.(modSpin) (d_t K terms cancel)", L_chi - L_red)
Mkin_chi = Matrix(4, 4, lambda i, j: sp.diff(sp.diff(L_chi, chid[i]), sp.Derivative(chi[j], t)) * 2 / (iu * hbar))
chk("temporal kinetic kernel after redefinition = 1 (time independent, Schroedinger form)", Mkin_chi - I4)
chk("{chi, chi^dag} = K^{-1} a^{-3} K^{-1} = 1 (time independent normalization)", (1 / K) * acom_QA * (1 / K) - I4)
schr = iu * hbar / 2 * ((chid * sp.diff(chi, t))[0, 0] - (sp.diff(chid, t) * chi)[0, 0])
H = schr - L_chi
eps_chi = eps_from_T(K * chi, K * chid, gw, G, sqrtmg, n_lo, N)
chk("H := (i hbar/2) chi^dag d<->_t chi - L  equals eps_E (T^{mu nu} route), pointwise off shell", H - eps_chi)
H_printed = N * eps_chi + iu * hbar * c / 2 * sum(((tau - N * n_up)[mm]) * ((chid * d(mm, chi))[0, 0] - (d(mm, chid) * chi)[0, 0]) for mm in IDX) \
    - iu * hbar * c / 8 * N * sum(n_up[mm] * om_chi[mm][i][j] * (chid * comm(gamma[i], gamma[j]) * chi)[0, 0] for mm in IDX for i in (1, 2, 3) for j in (1, 2, 3))
chk("general relation Sec. IV C (N=1, N^mu=0, n.omega=0, A=0) reproduces H", H - H_printed)

# --- control / scope: time-dependent rotation of the spatial legs (rational parametrisation, no trig)
u = sp.Function("u")(t)
den = 1 + u**2
R = Matrix([[(1 - u**2) / den, -2 * u / den, 0], [2 * u / den, (1 - u**2) / den, 0], [0, 0, 1]])
chk("[rot] R R^T = 1 exactly", R * R.T - sp.eye(3))
Erot = sp.diag(1, 1, 1, 1); Erot[1:, 1:] = R / a
erot = (Erot.inv()).T
gw_r, Gam_r, om_r, G_r, _ = invariants("rot R(t)", Erot, erot)
En_r = Erot.T * n_lo
chk("[rot] E^(n)_I = (1,0,0,0) still (T = 1, K = a^{-3/2} unchanged)", En_r - Matrix([1, 0, 0, 0]))
nom_r = [sum(n_up[mm] * om_r[mm][i][j] for mm in IDX) for i in (1, 2, 3) for j in (1, 2, 3)]
ctrl("[rot] control: n^mu omega_{mu ihat jhat} = 0 fails for a time-dependent dreibein rotation", Matrix(nom_r))
L_chi_r = lagr(K * chi, K * chid, gw_r, G_r, sqrtmg)
H_r = schr - L_chi_r
eps_r = eps_from_T(K * chi, K * chid, gw_r, G_r, sqrtmg, n_lo, N)
ctrl("[rot] control: H = eps_E fails for a time-dependent dreibein rotation", H_r - eps_r)
spin_r = -iu * hbar * c / 8 * sum(n_up[mm] * om_r[mm][i][j] * (chid * comm(gamma[i], gamma[j]) * chi)[0, 0] for mm in IDX for i in (1, 2, 3) for j in (1, 2, 3))
chk("[rot] H - eps_E = -(i hbar c/8) n^mu omega_{mu ij} chi^dag[g^i,g^j] chi  (the Sec. IV C spin-rotation term, sign included)", H_r - eps_r - spin_r)
uc = Rational(2, 3)
Erc = Erot.xreplace({u: uc})
om_rc = omega_c(Erc, g, Gam)
G_rc = Gspin(om_rc)
H_rc = schr - lagr(K * chi, K * chid, gamma_world(Erc), G_rc, sqrtmg)
eps_rc = eps_from_T(K * chi, K * chid, gamma_world(Erc), G_rc, sqrtmg, n_lo, N)
chk("[rot const, u = 2/3] H = eps_E holds: 'diagonal' is sufficient, the condition is a non-rotating (time-independent) dreibein", H_rc - eps_rc)

# ============================================================================= (c) Hubble spin connection, Dirac equations, eps_E^FLRW
print("  --- (c) Hubble spin connection and its cancellation")
chk("Gamma_0 = 0", G[0])
chk("Gamma_k = (adot/(2c)) gamma^0 gamma^k  (k = 1,2,3)", Matrix.vstack(*[G[k] - ad / (2 * c) * gamma[0] * gamma[k] for k in (1, 2, 3)]))
chk("omega_{k 0 jhat} = (adot/c) delta_kj, omega_{k ihat jhat} = 0", [om[k][0][j] - (ad / c if k == j else 0) for k in (1, 2, 3) for j in (1, 2, 3)]
    + [om[k][i][j] for k in (1, 2, 3) for i in (1, 2, 3) for j in (1, 2, 3)])
one_sided = sum((gw[mm] * G[mm] for mm in IDX), zeros(4))
chk("gamma^mu Gamma_mu = (3 adot/(2 c a)) gamma^0   (the Hubble term of the psi Dirac equation)", one_sided - 3 * ad / (2 * c * a) * gamma[0])
chk("... equals (1/2) Gamma^mu_{mu nu} gamma^nu = (1/2) d_nu ln sqrt(-g) gamma^nu  (= -d_0 ln K gamma^0)",
    one_sided - sum((Gam[l][l][nn] * gw[nn] for l in IDX for nn in IDX), zeros(4)) / 2)
# spin-connection contribution to eps_E: chibar { gamma^k, Gamma_k } chi * chiE^k_k
SC = sum((chiE[mm, kk] * acomm(gamma[kk], G_chi[mm]) for mm in IDX for kk in (1, 2, 3)), zeros(4))
chk("spin-connection part of eps_E:  sum chiE^mu_khat {gamma^khat, Gamma^(chi)_mu} = 0 as a 4x4 matrix (exact, any chi)", SC)
SC_psi = sum((E[mm, kk] * acomm(gamma[kk], G[mm]) for mm in IDX for kk in (1, 2, 3)), zeros(4))
chk("... same zero before the redefinition (T = 1 => Gamma^(chi) = Gamma): the cancellation is not caused by the rescaling", SC_psi)
ctrl("control: one-sided sum chiE^mu_khat gamma^khat Gamma_mu (no anticommutator) is nonzero", sum((chiE[mm, kk] * gamma[kk] * G_chi[mm] for mm in IDX for kk in (1, 2, 3)), zeros(4)))
# Sec. IV C mechanism
nab_n = [[d(mm, n_lo[nn]) - sum(Gam[l][mm][nn] * n_lo[l] for l in IDX) for nn in IDX] for mm in IDX]
S = [[sum(chiE[mm, kk] * om_chi[mm][0][jj] for mm in IDX) for jj in (1, 2, 3)] for kk in (1, 2, 3)]
EEn = [[sum(chiE[mm, kk] * chiE[nn, jj] * nab_n[mm][nn] for mm in IDX for nn in IDX) for jj in (1, 2, 3)] for kk in (1, 2, 3)]
chk("chiE^mu_khat omega^(chi)_{mu 0 jhat} = -chiE^mu_khat chiE^nu_jhat nabla_mu n_nu", [S[k][j] + EEn[k][j] for k in range(3) for j in range(3)])
chk("... symmetric in (khat, jhat) and = (adot/(c a)) delta_kj", [S[k][j] - S[j][k] for k in range(3) for j in range(3)] + [S[k][j] - (ad / (c * a) if k == j else 0) for k in range(3) for j in range(3)])
chk("nabla_i n_j = -(a adot/c) delta_ij  (extrinsic curvature ~ Hubble)", [nab_n[i][j] + (a * ad / c if i == j else 0) for i in (1, 2, 3) for j in (1, 2, 3)])
chk("{gamma^k, [gamma^0, gamma^j]} = -2 gamma^0 [gamma^k, gamma^j]  (Sec. IV C)", Matrix.vstack(*[acomm(gamma[k], comm(gamma[0], gamma[j])) + 2 * gamma[0] * comm(gamma[k], gamma[j]) for k in (1, 2, 3) for j in (1, 2, 3)]))
# Dirac equations: route 2 = covariant equation + substitution;  route 1 = Euler-Lagrange of L_chi
def dirac(f, Gs):
    return iu * hbar * c * sum((gw[mm] * (d(mm, f) + Gs[mm] * f) for mm in IDX), zeros(4, 1)) - m * c**2 * f


DE_psi = dirac(psi, G)
DE_psi_expected = iu * hbar * gamma[0] * (sp.diff(psi, t) + 3 * ad / (2 * a) * psi) + iu * hbar * c / a * sum((gamma[k] * sp.diff(psi, X[k]) for k in (1, 2, 3)), zeros(4, 1)) - m * c**2 * psi
chk("psi Dirac eq.: i hbar gamma^0 (d_t + 3 adot/(2a)) psi + (i hbar c/a) gamma^k d_k psi = m c^2 psi", DE_psi - DE_psi_expected)
DE_chi_expected = iu * hbar * gamma[0] * sp.diff(chi, t) + iu * hbar * c / a * sum((gamma[k] * sp.diff(chi, X[k]) for k in (1, 2, 3)), zeros(4, 1)) - m * c**2 * chi
chk("route 2: K^{-1} [Dirac eq. with psi = a^{-3/2} chi] = i hbar gamma^0 d_t chi + (i hbar c/a) gamma^k d_k chi - m c^2 chi  (no Hubble term)",
    dirac(K * chi, G) / K - DE_chi_expected)
EL = Matrix([sp.diff(L_chi, chid[k]) - sp.diff(sp.diff(L_chi, sp.Derivative(chid[k], t)), t)
             - sum(sp.diff(sp.diff(L_chi, sp.Derivative(chid[k], X[j])), X[j]) for j in (1, 2, 3)) for k in range(4)])
chk("route 1: Euler-Lagrange of L(chi) wrt chi^dag  =  gamma^0 x (route-2 equation)  (routes agree)", EL - gamma[0] * DE_chi_expected)
ctrl("control K = a^{-1}: Hubble term survives in the chi equation (residual (i hbar adot/(2a)) gamma^0 chi)", dirac(chi / a, G) * a - DE_chi_expected)
chk("... and that residual is exactly i hbar (adot/(2a)) gamma^0 chi", dirac(chi / a, G) * a - DE_chi_expected - iu * hbar * ad / (2 * a) * gamma[0] * chi)
om_I = omega_c(E, g, Gam, slot="I")
ctrl("control: alternative slot-I omega in route 2 disagrees with route 1", dirac(K * chi, Gspin(om_I)) / K - DE_chi_expected)
# eps_E^FLRW, Eq. (EnergyFLRW), and Eq.(EnergyAfterRed)
eps_flrw = kin_spatial(chi, chid, -iu * hbar * c / (2 * a)) + m * c**2 * mass(chi, chid)
chk("eps_E(psi = a^{-3/2} chi) = chibar[-(i hbar c/(2a)) delta^i_ihat gamma^ihat d<->_i + m c^2] chi   (Eq. (EnergyFLRW))", eps_chi - eps_flrw)
chiEy = chiE                                              # y = x:  chiE^{i(y)}_ihat = chiE^i_ihat
eps_EAR = -iu * hbar * c / 2 * sum(chiEy[i, ih] * bil(chid * gamma[0], gamma[ih], chi, i, G_chi) for i in (1, 2, 3) for ih in (1, 2, 3)) + m * c**2 * mass(chi, chid)
chk("Eq.(EnergyAfterRed) with Dfrak incl. Gamma^(chi) equals Eq. (EnergyFLRW)", eps_EAR - eps_flrw)
ctrl("control: 1/a^2 in place of 1/a in Eq. (EnergyFLRW)", eps_chi - (kin_spatial(chi, chid, -iu * hbar * c / (2 * a**2)) + m * c**2 * mass(chi, chid)))

# ============================================================================= (d) energy balance
print("  --- (d) dE_E/dt on shell")
# solve the EL equations (wrt chi^dag and wrt chi) for the time derivatives
ELd = Matrix([[sp.diff(L_chi, chi[k]) - sp.diff(sp.diff(L_chi, sp.Derivative(chi[k], t)), t)
               - sum(sp.diff(sp.diff(L_chi, sp.Derivative(chi[k], X[j])), X[j]) for j in (1, 2, 3)) for k in range(4)]])
vdot = symbols("vd0:4"); wdot = symbols("wd0:4")
rep = {sp.Derivative(chi[k], t): vdot[k] for k in range(4)}
repd = {sp.Derivative(chid[k], t): wdot[k] for k in range(4)}
sol = sp.solve([sp.expand(z.xreplace(rep)) for z in EL], vdot, dict=True)[0]
sold = sp.solve([sp.expand(z.xreplace(repd)) for z in ELd], wdot, dict=True)[0]
Rchi = Matrix([sol[vdot[k]] for k in range(4)])            # d_t chi on shell
Rchid = Matrix([[sold[wdot[k]] for k in range(4)]])        # d_t chi^dag on shell
alpha = [gamma[0] * gamma[k] for k in IDX]; beta = gamma[0]
hchi = -iu * hbar * c / a * sum((alpha[k] * sp.diff(chi, X[k]) for k in (1, 2, 3)), zeros(4, 1)) + m * c**2 * beta * chi
chk("EOM from EL: i hbar d_t chi = h chi,  h = -(i hbar c/a) alpha^k d_k + beta m c^2", iu * hbar * Rchi - hchi)
hchid = iu * hbar * c / a * sum((sp.diff(chid, X[k]) * alpha[k] for k in (1, 2, 3)), zeros(1, 4)) + m * c**2 * chid * beta
chk("adjoint EOM from EL: -i hbar d_t chi^dag = chi^dag h<- (Hermitian conjugate form)", -iu * hbar * Rchid - hchid)
# local balance in position space
eps = eps_flrw
expl = sp.diff(eps.xreplace({a: A}), A).xreplace({A: a}) * ad      # d_t eps at fixed chi, chi^dag
tot = expl
for k in range(4):
    tot += sp.diff(eps, chi[k]) * Rchi[k] + sp.diff(eps, chid[k]) * Rchid[k]
    for j in (1, 2, 3):
        tot += sp.diff(eps, sp.Derivative(chi[k], X[j])) * sp.diff(Rchi[k], X[j]) + sp.diff(eps, sp.Derivative(chid[k], X[j])) * sp.diff(Rchid[k], X[j])
Jflux = [-(c / (2 * a)) * ((chid * alpha[k] * hchi)[0, 0] + (hchid * alpha[k] * chi)[0, 0]) for k in (1, 2, 3)]
chk("on-shell local balance: d eps/dt = d_t eps|_chi + d_k J^k,  J^k = -(c/(2a)) [chi^dag alpha^k (h chi) + (chi^dag h<-) alpha^k chi]",
    tot - expl - sum(sp.diff(Jflux[k - 1], X[k]) for k in (1, 2, 3)))
kinM = kin_spatial(chi, chid, -iu * hbar * c / (2 * a))   # chibar[-i hbar c gamma^k d<->_k/(2a)] chi
chk("d_t eps|_chi = -(adot/a) chibar[-i hbar c gamma^k d<->_k/(2a)] chi  pointwise  (Appendix A 2 integrand; mass term has no explicit t)", expl + ad / a * kinM)
ctrl("control: opposite sign, +(adot/a)", expl - ad / a * kinM)
ctrl("control: adot -> da/d(ct) = adot/c", expl + ad / (c * a) * kinM)
ctrl("control: whole density redshifts, -(adot/a) eps_E", expl + ad / a * eps)
# momentum space: plane wave chi = u(t) e^{i k.x}
kv = symbols("k1:4", real=True)
uu = Matrix([sp.Function(f"u{k}")(t) for k in range(4)]); ww = Matrix([[sp.Function(f"w{k}")(t) for k in range(4)]])
ph = sp.exp(iu * sum(kv[j] * X[j + 1] for j in range(3)))
pw = {}
for k in range(4):
    pw[chi[k]] = uu[k] * ph
    pw[chid[k]] = ww[k] / ph
def on_pw(z):
    z = sp.sympify(z)
    for k in range(4):
        for j in (1, 2, 3):
            z = z.xreplace({sp.Derivative(chi[k], X[j]): sp.diff(uu[k] * ph, X[j]), sp.Derivative(chid[k], X[j]): sp.diff(ww[k] / ph, X[j])})
    return sp.powsimp(sp.expand(z.xreplace(pw)))
eps_pw = on_pw(eps)
hk = Matrix(4, 4, lambda i, j: sp.diff(sp.diff(eps_pw, ww[i]), uu[j]))
chk("plane wave: eps_E = w h(t,k) u with no residual x-dependence", eps_pw - (ww * hk * uu)[0, 0])
chk("h(t,k) = (hbar c/a) alpha.k + beta m c^2  (derived from Eq. (EnergyFLRW), not written in)", hk - (hbar * c / a * sum((kv[j] * alpha[j + 1] for j in range(3)), zeros(4)) + m * c**2 * beta))
chk("h(t,k) Hermitian", hk - dagger(hk))
Rpw = Matrix([on_pw(Rchi[k]) / ph for k in range(4)]); Rdpw = Matrix([[on_pw(Rchid[k]) * ph for k in range(4)]])
chk("plane-wave EOM from the position-space EL solution: i hbar u' = h u, -i hbar w' = w h", Matrix.vstack(iu * hbar * Rpw - hk * uu, (-iu * hbar * Rdpw - ww * hk).T))
Ek = (ww * hk * uu)[0, 0]
dEk = sp.diff(Ek, t).xreplace({sp.Derivative(uu[k], t): Rpw[k] for k in range(4)}).xreplace({sp.Derivative(ww[k], t): Rdpw[k] for k in range(4)})
dh = hk.diff(t)
chk("d/dt <chi|h|chi> = <chi| d_t h |chi> on shell", dEk - (ww * dh * uu)[0, 0])
kin_pw = on_pw(kinM)
chk("<chi| d_t h |chi> = -(adot/a) x [plane-wave value of chibar(-i hbar c gamma^k d<->_k/(2a))chi]  (Appendix A 2, sign and factor)", (ww * dh * uu)[0, 0] + ad / a * kin_pw)
ctrl("control (momentum space): +(adot/a)", dEk - ad / a * kin_pw)
ctrl("control (momentum space): energy conserved, dE/dt = 0", dEk)
# exact rational jet as a second evaluation (a, adot, k, u, w random rationals / Gaussian rationals)
jet_d = {ad: Rational(-5, 4)}                                    # replace the derivative FIRST, then a itself
jet_0 = {a: Rational(7, 3), kv[0]: Rational(2, 3), kv[1]: Rational(-5, 7), kv[2]: Rational(3, 4), hbar: Rational(3, 2), c: Rational(11, 5), m: Rational(4, 9)}
jsub = lambda z: sp.sympify(z).xreplace(jet_d).xreplace(jet_0)
uj = Matrix([Rational(1, 2) + iu, Rational(-2, 3), Rational(3, 5) - 2 * iu / 7, iu / 3])
wj = dagger(uj)
hj = jsub(hk); dhj = jsub(dh); hb = jet_0[hbar]
chk("rational jet: h(t,k) Hermitian and d_t h = -(adot/a)(h - beta m c^2) at the jet", Matrix.vstack(hj - dagger(hj), dhj + Rational(-5, 4) / Rational(7, 3) * (hj - jsub(m * c**2) * beta)))
lhs_j = ((wj * (iu / hb) * hj) * hj * uj + wj * dhj * uj + wj * hj * (-(iu / hb) * hj * uj))[0, 0]
rhs_j = jsub(-(ad / a) * kin_pw.xreplace({uu[k]: uj[k] for k in range(4)}).xreplace({ww[k]: wj[k] for k in range(4)}))
chk("rational jet (a=7/3, adot=-5/4, k=(2/3,-5/7,3/4), w = u^dag): d/dt<h> on shell = -(adot/a)<kin>", lhs_j - rhs_j)

# ============================================================================= (e) pre-redefinition density at fixed psi
print("  --- (e) d_t of the pre-redefinition density at fixed psi")
eps_p = eps_psi_expected
expl_p = sp.diff(eps_p.xreplace({a: A}), A).xreplace({A: a}) * ad
expl_p_chi = expl_p.xreplace({**{psi[k]: K * chi[k] for k in range(4)}, **{psid[k]: K * chid[k] for k in range(4)}})
expl_p_chi = expl_p_chi.doit()
kin_c = kin_spatial(chi, chid, -iu * hbar * c / (2 * a)); mas_c = m * c**2 * mass(chi, chid)
chk("d_t eps_E|_{psi,psi^dag fixed} (then psi = a^{-3/2} chi) = (adot/a) [2 Kin + 3 m c^2 chibar chi]", expl_p_chi - ad / a * (2 * kin_c + 3 * mas_c))
chk("= d_t eps_E|_chi + 3 (adot/a) eps_E   and   3 adot/a = -2 (d_t K)/K", [expl_p_chi - expl - 3 * ad / a * eps, 3 * ad / a + 2 * sp.diff(K, t) / K])
chk("mass part: d_t(a^3 m c^2 psibar psi)|_psi = 3 (adot/a) m c^2 chibar chi  (pure dilution, absent in (d))",
    (sp.diff((a**3 * m * c**2 * mass(psi, psid)).xreplace({a: A}), A).xreplace({A: a}) * ad).xreplace({**{psi[k]: K * chi[k] for k in range(4)}, **{psid[k]: K * chid[k] for k in range(4)}}) - 3 * ad / a * mas_c)
ctrl("control: claim that int d_t eps|_psi equals dE/dt (it differs by 3 (adot/a) E_E)", expl_p_chi - expl)
# psi dynamics: the dilution term is cancelled by d_t psi ⊃ -(3 adot/(2a)) psi.  Momentum space with the psi EOM from route 2 / EL of L(psi)
ELp = Matrix([sp.diff(L_psi, psid[k]) - sp.diff(sp.diff(L_psi, sp.Derivative(psid[k], t)), t)
              - sum(sp.diff(sp.diff(L_psi, sp.Derivative(psid[k], X[j])), X[j]) for j in (1, 2, 3)) for k in range(4)])
ELpd = Matrix([[sp.diff(L_psi, psi[k]) - sp.diff(sp.diff(L_psi, sp.Derivative(psi[k], t)), t)
                - sum(sp.diff(sp.diff(L_psi, sp.Derivative(psi[k], X[j])), X[j]) for j in (1, 2, 3)) for k in range(4)]])
chk("EL of L(psi) wrt psi^dag = a^3 gamma^0 x (covariant Dirac eq.)  (Hubble term reproduced by the variational route)", ELp - a**3 * gamma[0] * DE_psi_expected)
solp = sp.solve([sp.expand(z.xreplace({sp.Derivative(psi[k], t): vdot[k] for k in range(4)})) for z in ELp], vdot, dict=True)[0]
solpd = sp.solve([sp.expand(z.xreplace({sp.Derivative(psid[k], t): wdot[k] for k in range(4)})) for z in ELpd], wdot, dict=True)[0]
Rpsi = Matrix([solp[vdot[k]] for k in range(4)]); Rpsid = Matrix([[solpd[wdot[k]] for k in range(4)]])
hpsi = -iu * hbar * c / a * sum((alpha[k] * sp.diff(psi, X[k]) for k in (1, 2, 3)), zeros(4, 1)) + m * c**2 * beta * psi
chk("psi EOM: i hbar d_t psi = h psi - i hbar (3 adot/(2a)) psi", iu * hbar * Rpsi - hpsi + iu * hbar * 3 * ad / (2 * a) * psi)
totp = expl_p
for k in range(4):
    totp += sp.diff(eps_p, psi[k]) * Rpsi[k] + sp.diff(eps_p, psid[k]) * Rpsid[k]
    for j in (1, 2, 3):
        totp += sp.diff(eps_p, sp.Derivative(psi[k], X[j])) * sp.diff(Rpsi[k], X[j]) + sp.diff(eps_p, sp.Derivative(psid[k], X[j])) * sp.diff(Rpsid[k], X[j])
hpsid = iu * hbar * c / a * sum((sp.diff(psid, X[k]) * alpha[k] for k in (1, 2, 3)), zeros(1, 4)) + m * c**2 * psid * beta
Jp = [-(c / (2 * a)) * a**3 * ((psid * alpha[k] * hpsi)[0, 0] + (hpsid * alpha[k] * psi)[0, 0]) for k in (1, 2, 3)]
expl_chi_in_psi = (-(ad / a) * a**3 * kin_spatial(psi, psid, -iu * hbar * c / (2 * a)))
chk("psi on shell: d eps/dt = -(adot/a) a^3 psibar(-i hbar c gamma d<->/(2a))psi + d_k J^k  (same rate as (d); the dilution term cancels)",
    totp - expl_chi_in_psi - sum(sp.diff(Jp[k - 1], X[k]) for k in (1, 2, 3)))
chk("decomposition: d_t eps|_psi = [d_t eps|_chi] + 3 (adot/a) eps_E, the second term cancelled by d_t psi ⊃ -(3 adot/(2a)) psi",
    expl_p - expl_chi_in_psi - 3 * ad / a * eps_p)

print(f"  controls: {CTRL}")
L.finish()
