"""Shared machinery for steps S65, S65b, S65c and S68: the coordinate-time Hamiltonian density H as the charge density of the
evolution vector tau, H vs (sqrt(-g)/N) n_mu tau_nu T^{mu nu} (Sec. IV C).

Uses the helpers of _jets53 (spinor symbols u = chi, v = chi^*, du, dv; lr, lr_plain, eps_E, nabla_gamma_residual).
Conventions: CONVENTIONS.md (mostly minus, Dirac representation, E[mu, I] storage, slot-J omega,
Gamma_mu = +omega_{mu IJ}[g^I, g^J]/8, D_mu chi = (d_mu + (i/hbar) q A_mu + Gamma_mu) chi).  Spinor components are commuting
(c-number) symbols; chi and chi^* (equivalently chibar = chi^dag gamma^0) and their first derivatives are independent.

A background `bg` (dict) is given by exact first-order jets at the test point:
  N0, dN[l]                lapse and its derivatives
  chiE, dchiE[l]           Schwinger-gauge vierbein chiE[mu, J] (chiE^mu_0 = n^mu) and d_l chiE
  V                        VierbeinJet of the same metric (g0, dg, ginv0, Gam)
  om                       omega^(chi)_{mu IJ} (slot J) of chiE
  n_lo, n_up, dn_lo[l]     unit normal and d_l n_mu
  dct, ddct                d_mu(ct) and the Hessian d_l d_mu (ct)
  tau, dtau[l]             evolution vector tau^mu = d x^mu/d(ct) at fixed y and d_l tau^mu
  Nsh, dNsh[l]             shift N^mu and d_l N^mu
  A                        gauge field A_mu at the point (its derivatives never enter)
  dy, dx                   d_mu y^i (rows) and d_i x^mu (columns) at the point (for the printed eps_E, Eq. (EnergyAfterRed))

Objects built by `pieces(bg)` (all scalar densities, bilinear in the spinor jets):
  calT^{mu nu} = sqrt(-g) T^{mu nu} = (i hbar c/4) N chibar(g_chi^mu D<->^nu + g_chi^nu D<->^mu) chi - g^{mu nu} L   (Sec. IV C, chi form)
  K_tau = (1/N) n_mu tau_nu calT^{mu nu}  = (sqrt(-g)/N) n_mu tau_nu T^{mu nu}
  H     = (i hbar c/2) tau^nu chi^dag d<->_nu chi - L   (Schroedinger form of L with d_t chi = c tau^nu d_nu chi)
  calS^{rho mu nu} = N chibar g_chi^{[rho} g_chi^mu g_chi^{nu]} chi  (= sqrt(-g) psibar gamma^{[rho mu nu]} psi; [..] with weight 1/3!)
  Div   = (i hbar c/4) d_rho( calS^{rho mu nu} N_mu d_nu ct )             (tangent vector density: spatial divergence)
  Rrot  = -(i hbar c/8) W_{ihat jhat} chi^dag [g^ihat, g^jhat] chi,  W_{ij} = g_{mu nu} chiE^mu_i (Lie_tau chiE_j)^nu
  EOM   = -(1/4) N_mu d_nu ct [ chibar sig^{mu nu} EL_chibar - EL_chi sig^{mu nu} chi ],  sig^{mu nu} = [g_chi^mu, g_chi^nu]/2
with the literal Euler-Lagrange expressions EL_chibar = dL/dchibar - d_mu dL/d(d_mu chibar) (column), EL_chi (row) of
Eq. (LagAfterRed), computed by hand from its first-order structure (cross-checked against the covariant form of S60
and, in S65, against the sparse-ring Euler operator of _el60).
Derivatives of products are taken with the exact first-order dual numbers `J1`.
"""
import os
import random
import sys
from itertools import combinations, permutations

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets53 import *                                   # noqa: E402,F401,F403
from _jets53 import Ledger3, SPATIAL, hbar, c, m, q, iu, g0   # noqa: E402,F401
import _jets53 as J                                     # noqa: E402

FS = list(J.u) + list(J.v) + [x for mu in IDX for x in J.du[mu]] + [x for mu in IDX for x in J.dv[mu]]
SIG = [None] + [sp.diag(s_, s_) for s_ in (sigma_x, sigma_y, sigma_z)]     # Sigma^k = diag(sigma^k, sigma^k)


def NS(**kw):
    return type("NS", (), kw)()


def X(e):
    return sp.expand(e)


def nz(expr):
    """True iff the exact expansion of expr (scalar or Matrix) is not identically zero."""
    return not is_zero(expr)


# ----------------------------------------------------------------------------- exact first-order dual numbers
class J1:
    """Value and first derivatives d[l] at the point; products by the Leibniz rule (matrix order kept)."""
    __slots__ = ("val", "d")

    def __init__(self, val, d):
        self.val, self.d = val, list(d)

    @staticmethod
    def zero(shape=None):
        z = zeros(*shape) if shape else sp.Integer(0)
        return J1(z, [z] * 4)

    def __add__(self, o):
        return J1(self.val + o.val, [a + b for a, b in zip(self.d, o.d)])

    def __sub__(self, o):
        return J1(self.val - o.val, [a - b for a, b in zip(self.d, o.d)])

    def __mul__(self, o):
        if isinstance(o, J1):
            return J1(self.val * o.val, [da * o.val + self.val * db for da, db in zip(self.d, o.d)])
        return J1(self.val * o, [da * o for da in self.d])

    def __rmul__(self, s):
        return J1(s * self.val, [s * da for da in self.d])


def _sign(p):
    s = 1
    p = list(p)
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


def antisym3(gj):
    """gamma^{[a b c]} = (1/3!) sum_perm sgn gamma^a gamma^b gamma^c as J1 matrices; dict keyed by ordered triples (zero if absent)."""
    out = {}
    for trip in combinations(IDX, 3):
        acc = J1.zero((4, 4))
        for p in permutations(trip):
            acc = acc + _sign(p) * (gj[p[0]] * gj[p[1]] * gj[p[2]])
        base = Rational(1, 6) * acc
        for p in permutations(trip):
            out[p] = _sign(p) * base
    return out


# ----------------------------------------------------------------------------- linear fits of coefficients
def fit(res, basis, names):
    """Solve res = sum_k x_k basis_k for numbers/expressions x_k by matching all field monomials (exact).
    Returns dict name -> value, 'inconsistent', or 'nonunique'."""
    xs = sp.symbols(f"xfit0:{len(basis)}")
    tot = X(res - sum((x * b for x, b in zip(xs, basis)), 0))
    eqs = list(sp.Poly(tot, *FS).as_dict().values()) if tot != 0 else []
    sol = sp.linsolve(eqs, list(xs))
    if sol == sp.EmptySet or len(sol) == 0:
        return "inconsistent"
    (vals,) = list(sol)
    if any(sp.sympify(val).free_symbols & set(xs) for val in vals):
        return "nonunique"
    return dict(zip(names, [X(val) for val in vals]))


# ----------------------------------------------------------------------------- the densities on one background
def pieces(bg):
    N0, chiE, dchiE, V, om, A = (bg[k] for k in ("N0", "chiE", "dchiE", "V", "om", "A"))
    dN = bg["dN"]
    gm, ginv, dg = V.g0, V.ginv0, V.dg
    G = Gamma_spinor(om, +1)
    gam = gamma_world(chiE)
    dgam = [[sum((dchiE[l][mu, K] * gamma[K] for K in IDX), zeros(4)) for mu in IDX] for l in IDX]   # dgam[l][mu] = d_l g_chi^mu
    n_lo, n_up, tau, Nsh, dct, ddct = (bg[k] for k in ("n_lo", "n_up", "tau", "Nsh", "dct", "ddct"))
    tau_lo = (gm * tau).applyfunc(X)
    N_lo = (gm * Nsh).applyfunc(X)
    dN_lo = [(dg[l] * Nsh + gm * bg["dNsh"][l]).applyfunc(X) for l in IDX]
    u, v, du, dv = J.u, J.v, J.du, J.dv
    chb = J.chibar()
    dchb = [dv[l].T * g0 for l in IDX]
    P = {}
    # ------------------------------------------------ tensor, Lagrangian, H
    B = [[J.lr(gam[mu], l, G, A) for l in IDX] for mu in IDX]                         # chibar g_chi^mu D<->_l chi
    Bup = [[X(sum(ginv[nu, l] * B[mu][l] for l in IDX)) for nu in IDX] for mu in IDX]
    Lg = X(N0 * ((iu * hbar * c / 2) * sum(B[mu][mu] for mu in IDX) - m * c**2 * (chb * u)[0, 0]))
    Tsym = Matrix(4, 4, lambda a, b: X((iu * hbar * c / 4) * N0 * (Bup[a][b] + Bup[b][a]) - ginv[a, b] * Lg))
    Tcan = Matrix(4, 4, lambda a, b: X((iu * hbar * c / 2) * N0 * Bup[a][b] - ginv[a, b] * Lg))
    Aanti = [[X((iu * hbar * c / 4) * N0 * (Bup[a][b] - Bup[b][a])) for b in IDX] for a in IDX]
    con = lambda T, x_, y_: X(sum(x_[a] * y_[b] * T[a, b] for a in IDX for b in IDX))
    P.update(L=Lg, Tsym=Tsym, Tcan=Tcan, Aanti=Aanti, tau_lo=tau_lo, N_lo=N_lo, dN_lo=dN_lo, G=G, gam=gam, dgam=dgam)
    P["Ktau"] = X(con(Tsym, n_lo, tau_lo) / N0)
    P["Kcan"] = X(con(Tcan, n_lo, tau_lo) / N0)               # canonical tensor, gamma index contracted with n
    P["Kcan_swap"] = X(con(Tcan, tau_lo, n_lo) / N0)          # canonical tensor, gamma index contracted with tau
    P["Neps"] = con(Tsym, n_lo, n_lo)                         # N eps_E = n n calT
    P["PN"] = X(con(Tsym, n_lo, N_lo) / N0)                   # (sqrt(-g)/N) n_mu N_nu T^{mu nu}
    P["H"] = X((iu * hbar * c / 2) * sum(tau[l] * J.lr_plain(l) for l in IDX) - Lg)
    P["Hcov"] = X((iu * hbar * c / 2) * sum(tau[l] * J.lr(g0, l, G, A) for l in IDX) - Lg)
    P["cdc"] = X((v.T * u)[0, 0])
    Bij = {(i, j): X((v.T * comm(gamma[i], gamma[j]) * u)[0, 0]) for i in SPATIAL for j in SPATIAL}
    P["Bij"] = Bij
    P["spin_tau"] = X(-(iu * hbar * c / 8) * sum(tau[mu] * om[mu][i][j] * Bij[(i, j)] for mu in IDX for i in SPATIAL for j in SPATIAL))
    P["spin_n"] = X(-(iu * hbar * c / 8) * N0 * sum(n_up[mu] * om[mu][i][j] * Bij[(i, j)] for mu in IDX for i in SPATIAL for j in SPATIAL))
    P["shift"] = X((iu * hbar * c / 2) * sum(Nsh[mu] * J.lr_plain(mu) for mu in IDX))
    P["covshift"] = X((iu * hbar * c / 2) * sum(Nsh[mu] * J.lr(g0, mu, G, A) for mu in IDX))
    P["tauA"] = X(sum(tau[mu] * A[mu] for mu in IDX))
    P["nA"] = X(N0 * sum(n_up[mu] * A[mu] for mu in IDX))
    P["NA"] = X(sum(Nsh[mu] * A[mu] for mu in IDX))
    P["gauge_tau"] = X(q * c * P["tauA"] * P["cdc"])
    P["gauge_n"] = X(q * c * P["nA"] * P["cdc"])
    P["epsP"] = J.eps_E(NS(chiE=chiE), bg["dy"], bg["dx"], G, A)          # printed Eq. (EnergyAfterRed)
    # ------------------------------------------------ spin tensor density and its divergence
    gj = [J1(gam[mu], [dgam[l][mu] for l in IDX]) for mu in IDX]
    G3 = antisym3(gj)
    Nj = J1(N0, dN)
    NG3 = {k: Nj * g3 for k, g3 in G3.items()}
    Nloj = [J1(N_lo[mu], [dN_lo[l][mu] for l in IDX]) for mu in IDX]
    dctj = [J1(dct[nu], [ddct[l, nu] for l in IDX]) for nu in IDX]

    def div_of(Mj):
        """sum_rho d_rho (chibar M^rho chi) at the point; Mj[rho] a J1 matrix."""
        return X(sum((dchb[r] * Mj[r].val * u + chb * Mj[r].d[r] * u + chb * Mj[r].val * du[r])[0, 0] for r in IDX))

    Mrho = []
    for r in IDX:
        acc = J1.zero((4, 4))
        for (a, b2, cc), M in NG3.items():
            if a == r:
                acc = acc + M * (Nloj[b2] * dctj[cc])
        Mrho.append(acc)
    P["Mrho"] = Mrho
    P["Div"] = X((iu * hbar * c / 4) * div_of(Mrho))
    P["Div_rho"] = [X((iu * hbar * c / 4) * (dchb[r] * Mrho[r].val * u + chb * Mrho[r].d[r] * u + chb * Mrho[r].val * du[r])[0, 0]) for r in IDX]
    zeroJ = J1.zero((4, 4))
    P["dS"] = {(a, b2): div_of([NG3.get((r, a, b2), zeroJ) for r in IDX]) for a in IDX for b2 in IDX}     # d_rho calS^{rho a b}
    P["Sval"] = {k: X((chb * M.val * u)[0, 0]) for k, M in NG3.items()}                                  # calS^{rho mu nu}
    P["SigShift"] = X((iu * hbar * c / 4) * sum((chb * M.val * u)[0, 0] * dN_lo[r][a] * dct[b2] for (r, a, b2), M in NG3.items()))
    # ------------------------------------------------ literal Euler-Lagrange expressions
    Om_ = [(iu / hbar) * q * A[mu] * I4 + G[mu] for mu in IDX]
    dNg = sum((dN[mu] * gam[mu] + N0 * dgam[mu][mu] for mu in IDX), zeros(4))                              # d_mu (N g_chi^mu)
    acG = sum((acomm(gam[mu], Om_[mu]) for mu in IDX), zeros(4))
    ELb = (N0 * (iu * hbar * c * sum((gam[mu] * du[mu] for mu in IDX), zeros(4, 1)) + (iu * hbar * c / 2) * acG * u - m * c**2 * u)
           + (iu * hbar * c / 2) * dNg * u).applyfunc(X)
    ELr = (N0 * ((iu * hbar * c / 2) * chb * acG - iu * hbar * c * sum((dchb[mu] * gam[mu] for mu in IDX), zeros(1, 4)) - m * c**2 * chb)
           - (iu * hbar * c / 2) * chb * dNg).applyfunc(X)
    P["ELb"], P["ELr"] = ELb, ELr
    lnsg = [X(sum(V.Gam[nu][nu][mu] for nu in IDX)) for mu in IDX]
    dln = [X(dN[mu] / N0 - lnsg[mu]) for mu in IDX]
    P["ELb_cov"] = (N0 * (iu * hbar * c * sum((gam[mu] * (du[mu] + Om_[mu] * u + dln[mu] / 2 * u) for mu in IDX), zeros(4, 1))
                          - m * c**2 * u)).applyfunc(X)
    P["ELr_cov"] = (-N0 * (iu * hbar * c * sum(((dchb[mu] - chb * Om_[mu] + dln[mu] / 2 * chb) * gam[mu] for mu in IDX), zeros(1, 4))
                           + m * c**2 * chb)).applyfunc(X)
    sig2 = lambda a, b: comm(gam[a], gam[b]) / 2
    P["eom_pair"] = lambda a, b: X((chb * sig2(a, b) * ELb)[0, 0] - (ELr * sig2(a, b) * u)[0, 0])
    P["EOM"] = X(-Rational(1, 4) * sum(N_lo[a] * dct[b2] * P["eom_pair"](a, b2) for a in IDX for b2 in IDX if N_lo[a] * dct[b2] != 0))
    # ------------------------------------------------ rotation rate of the dreibein under Lie transport along tau
    LchiE = Matrix(4, 4, lambda nu, K: X(sum(tau[l] * dchiE[l][nu, K] for l in IDX) - sum(chiE[l, K] * bg["dtau"][l][nu] for l in IDX)))
    W = Matrix(3, 3, lambda i, j: X(sum(gm[a, b2] * chiE[a, i + 1] * LchiE[b2, j + 1] for a in IDX for b2 in IDX)))
    P["W"] = W
    P["Rrot_of"] = lambda Wm: X(-(iu * hbar * c / 8) * sum(Wm[i - 1, j - 1] * Bij[(i, j)] for i in SPATIAL for j in SPATIAL))
    P["Rrot"] = P["Rrot_of"](W)
    return P


# ----------------------------------------------------------------------------- invariants of a background
def invariants(L3, bg):
    tag = bg["tag"]
    V, chiE, N0 = bg["V"], bg["chiE"], bg["N0"]
    n_lo, n_up, tau, Nsh, dct = (bg[k] for k in ("n_lo", "n_up", "tau", "Nsh", "dct"))
    dginv = [(-V.ginv0 * V.dg[l] * V.ginv0).applyfunc(X) for l in IDX]
    dn_up = [(dginv[l] * n_lo + V.ginv0 * bg["dn_lo"][l]).applyfunc(X) for l in IDX]
    Fr = NS(chiE=chiE, dchiE=bg["dchiE"], Gam=V.Gam)
    ok = (is_zero(V.e0.T * V.E0 - eye(4)) and is_zero((n_lo.T * V.ginv0 * n_lo)[0, 0] - 1) and is_zero(chiE[:, 0] - n_up)
          and is_zero(n_lo.T * chiE[:, 1:]) and is_zero(chiE * eta * chiE.T - V.ginv0))
    L3.check(f"{tag} invariants: e^T E = 1; n.n = 1; chiE^mu_0 = n^mu, n_mu chiE^mu_ihat = 0; chiE eta chiE^T = g^-1", ok)
    L3.check(f"{tag} invariant nabla_mu gamma_chi^nu = 0 (16 components, slot-J omega^(chi))", is_zero(nabla_gamma_residual(Fr, om=bg["om"])))
    comp = tau * dct.T + sum((bg["dx"][i] * bg["dy"][i].T for i in range(3)), zeros(4))
    L3.check(f"{tag} ADM: N = (g^ab d_a ct d_b ct)^(-1/2) = {N0}, n_mu = N d_mu ct, completeness tau d(ct) + d_i x d y^i = 1, tau = N n + N^mu, "
             f"n_mu N^mu = 0", is_zero((dct.T * V.ginv0 * dct)[0, 0] - 1 / N0**2) and is_zero(n_lo - N0 * dct) and is_zero(comp - eye(4))
             and is_zero(tau - N0 * n_up - Nsh) and is_zero((n_lo.T * Nsh)[0, 0]))
    L3.check(f"{tag} ADM jets: d_l tau = d_l N n + N d_l n + d_l N^mu (lapse/shift jets consistent with the metric jets); "
             f"d_l n_mu = d_l N d_mu ct + N d_l d_mu ct",
             all(is_zero(bg["dtau"][l] - bg["dN"][l] * n_up - N0 * dn_up[l] - bg["dNsh"][l]) for l in IDX)
             and all(is_zero(bg["dn_lo"][l] - bg["dN"][l] * dct - N0 * bg["ddct"][:, l]) for l in IDX))
    L3.check(f"{tag} data: shift N^mu != 0, N^mu A_mu != 0 (tau.A and N n.A differ)",
             any(x != 0 for x in Nsh) and X(sum(Nsh[mu] * bg["A"][mu] for mu in IDX)) != 0)


# ----------------------------------------------------------------------------- the main suite on one background
def suite(L3, bg, R_zero=False, onshell=True, controls=True, extra_tag="", omega_controls=False):
    """All checks of claim (a) and (b) on one background.  R_zero: the dreibein is Lie dragged along tau up to a symmetric
    part (declared beforehand: then 'R_rot dropped' is NOT DISCRIMINATING).  Returns the pieces."""
    tag = bg["tag"] + extra_tag
    P = pieces(bg)
    H, K, Hc = P["H"], P["Ktau"], P["Hcov"]
    # ---------- seams
    L3.check(f"{tag} literal EL operators = covariant form (S60: density term (1/2) d ln(N/sqrt(-g)), uses nabla gamma = 0)",
             is_zero(P["ELb"] - P["ELb_cov"]) and is_zero(P["ELr"] - P["ELr_cov"]))
    L3.check(f"{tag} n n calT = N eps_E with eps_E printed at Eq. (EnergyAfterRed) (S51 seam)", is_zero(P["Neps"] - bg["N0"] * P["epsP"]))
    L3.check(f"{tag} s54 relation (Sec. IV C): H = N eps_E + shift + spin(N n.omega) + q c N n.A chi^dag chi, pointwise off shell",
             is_zero(H - (P["Neps"] + P["shift"] + P["spin_n"] + P["gauge_n"])))
    # ---------- where the antisymmetric part goes
    L3.check(f"{tag} canonical tensor T_c (gamma index on n): (1/N) n_mu tau_nu T_c^{{mu nu}} = H_cov := (i hbar c/2) chibar g^0 tau.D<-> chi - L, "
             f"pointwise off shell", is_zero(P["Kcan"] - Hc))
    L3.check(f"{tag} H - H_cov = q c tau.A chi^dag chi - (i hbar c/8) tau^mu omega_{{mu ij}} chi^dag[g^i,g^j] chi (gauge and spin from the "
             f"partial derivative of H)", is_zero(H - Hc - P["gauge_tau"] - P["spin_tau"]))
    Acon = X(sum(P["N_lo"][a] * bg["dct"][b] * P["Aanti"][a][b] for a in IDX for b in IDX))
    L3.check(f"{tag} K_tau - H_cov = N_mu d_nu ct A^{{mu nu}}, A = antisymmetric part (i hbar c/4) N chibar(g^mu D<->^nu - g^nu D<->^mu) chi "
             f"(n n contraction kills it)", is_zero(K - Hc - Acon) and nz(Acon))
    # Dirac identity for the antisymmetric part, fitted per index pair
    okA, coefA = True, set()
    for a in IDX:
        for b in range(a + 1, 4):
            f = fit(P["Aanti"][a][b], [P["dS"][(a, b)], P["eom_pair"](a, b)], ["alpha", "beta"])
            if not isinstance(f, dict):
                okA = False
                coefA.add(str(f))
                continue
            coefA.add((f["alpha"], f["beta"]))
            okA &= X(f["alpha"] + iu * hbar * c / 4) == 0 and X(f["beta"] - Rational(1, 4)) == 0
    L3.check(f"{tag} Dirac identity, all 6 pairs, coefficients fitted: A^{{mu nu}} = alpha d_rho calS^{{rho mu nu}} + beta [chibar sig^{{mu nu}} EL_chibar "
             f"- EL_chi sig^{{mu nu}} chi] with (alpha, beta) = {coefA} (expected (-i hbar c/4, 1/4))", okA)
    L3.check(f"{tag} rotation-rate identity: spin(tau.omega) - (i hbar c/4) calS^{{rho mu nu}} d_rho N_mu d_nu ct = R_rot = -(i hbar c/8) "
             f"g(chiE_i, Lie_tau chiE_j) chi^dag[g^i,g^j] chi", is_zero(P["spin_tau"] - P["SigShift"] - P["Rrot"]))
    # ---------- divergence is spatial
    dct = bg["dct"]
    tang = all(is_zero(sum((P["Mrho"][r].val * dct[r] for r in IDX), zeros(4))) and
               all(is_zero(sum((P["Mrho"][r].d[l] * dct[r] + P["Mrho"][r].val * bg["ddct"][r, l] for r in IDX), zeros(4))) for l in IDX)
               for _ in (0,))
    L3.check(f"{tag} U^rho = calS^{{rho mu nu}} N_mu d_nu ct is tangent to Sigma_t (U.d ct = 0 and d_l(U.d ct) = 0): Div is a spatial divergence",
             tang)
    if bg.get("adapted"):
        L3.check(f"{tag} adapted coordinates: the rho = 0 term of Div vanishes identically, Div = d_i(...)", P["Div_rho"][0] == 0)
        # explicit forms in hypersurface-adapted coordinates (manuscript notation), N_jhat = N_mu chiE^mu_jhat (frame shift)
        chiE, dchiE, N_lo, dN_lo, Bij = bg["chiE"], bg["dchiE"], P["N_lo"], P["dN_lo"], P["Bij"]
        u, v, du, dv = J.u, J.v, J.du, J.dv
        Nh = [J1(X(sum(N_lo[mu] * chiE[mu, jh] for mu in IDX)),
                 [X(sum(dN_lo[l][mu] * chiE[mu, jh] + N_lo[mu] * dchiE[l][mu, jh] for mu in IDX)) for l in IDX]) for jh in IDX]
        div_ad = 0
        for i in SPATIAL:
            Mi = J1.zero((4, 4))
            for ih in SPATIAL:
                for jh in SPATIAL:
                    if ih != jh:
                        Mi = Mi + (J1(chiE[i, ih], [dchiE[l][i, ih] for l in IDX]) * Nh[jh]) * comm(gamma[ih], gamma[jh])
            div_ad += (dv[i].T * Mi.val * u + v.T * Mi.d[i] * u + v.T * Mi.val * du[i])[0, 0]
        div_ad = X((iu * hbar * c / 8) * div_ad)
        L3.check(f"{tag} adapted form: Div = (i hbar c/8) d_i( chiE^(i y)_ihat N_jhat chi^dag[g^ihat, g^jhat] chi ), N_jhat = N_mu chiE^mu_jhat",
                 X(P["Div"] - div_ad) == 0)
        L3.control(f"{tag} adapted form of Div with N^jhat (index raised, N^jhat = -N_jhat) in place of N_jhat", X(P["Div"] + div_ad) == 0)
        sig_ad = X((iu * hbar * c / 8) * sum(chiE[i, ih] * chiE[j, jh] * dN_lo[i][j] * Bij[(ih, jh)]
                                             for i in SPATIAL for j in SPATIAL for ih in SPATIAL for jh in SPATIAL))
        L3.check(f"{tag} adapted form: (i hbar c/4) calS^(rho mu nu) d_rho N_mu d_nu ct = (i hbar c/8) chiE^(i y)_ihat chiE^(j y)_jhat d_i N_j "
                 f"chi^dag[g^ihat, g^jhat] chi (spin times curl of the shift covector)", X(P["SigShift"] - sig_ad) == 0)
        Nsl = sum((N_lo[mu] * P["gam"][mu] for mu in IDX), zeros(4))
        eom_ad = X(-((J.chibar() * comm(Nsl, g0) * P["ELb"])[0, 0] - (P["ELr"] * comm(Nsl, g0) * u)[0, 0]) / (8 * bg["N0"]))
        L3.check(f"{tag} adapted form: EOM = -(1/(8N)) [chibar [N-slash, g^0] EL_chibar - EL_chi [N-slash, g^0] chi], N-slash = N_mu g_chi^mu = N_jhat g^jhat",
                 X(P["EOM"] - eom_ad) == 0)
        hl = bg["V"].g0 - bg["n_lo"] * bg["n_lo"].T
        W_ad = Matrix(3, 3, lambda i, j: X(sum(hl[k, l] * chiE[k, i + 1] * dchiE[0][l, j + 1] for k in SPATIAL for l in SPATIAL)))
        L3.check(f"{tag} adapted form: W_ij = h^(y)_kl chiE^(k y)_ihat d_0 chiE^(l y)_jhat (d_0 = d/d(ct))", is_zero(P["W"] - W_ad))
        # spin language: S^k = (hbar/2) Sigma^k (frame components, upper index)
        div_sp = 0
        for i in SPATIAL:
            Mi = J1.zero((4, 4))
            for ih in SPATIAL:
                for jh in SPATIAL:
                    for kh in SPATIAL:
                        if eps3(ih, jh, kh) != 0:
                            Mi = Mi + (J1(chiE[i, ih], [dchiE[l][i, ih] for l in IDX]) * Nh[jh]) * (eps3(ih, jh, kh) * (hbar / 2) * SIG[kh])
            div_sp += (dv[i].T * Mi.val * u + v.T * Mi.d[i] * u + v.T * Mi.val * du[i])[0, 0]
        L3.check(f"{tag} spin form: Div = (c/2) d_i( eps^(ihat jhat khat) chiE^(i y)_ihat N_jhat chi^dag S^khat chi ), S = (hbar/2) Sigma",
                 X(P["Div"] - (c / 2) * div_sp) == 0)
    Rsp = X(-(c / 2) * sum(eps3(i, j, k) * P["W"][i - 1, j - 1] * (J.v.T * (hbar / 2) * SIG[k] * J.u)[0, 0]
                           for i in SPATIAL for j in SPATIAL for k in SPATIAL))
    L3.check(f"{tag} spin form: [g^i, g^j] = -2i eps^(ijk) Sigma^k, so R_rot = -(c/2) eps^(ijk) W_ij chi^dag S^k chi (= -omega_rot.S, "
             f"omega_rot^k = (c/2) eps^(ijk) W_ij)", all(is_zero(comm(gamma[i], gamma[j]) + 2 * iu * sum((eps3(i, j, k) * SIG[k] for k in SPATIAL), zeros(4)))
                                                         for i in SPATIAL for j in SPATIAL) and X(P["Rrot"] - Rsp) == 0)
    # ---------- MAIN: fitted coefficients
    Bb = P["Bij"]
    basis = [q * c * P["cdc"], P["Div"], P["EOM"], Bb[(1, 2)], Bb[(1, 3)], Bb[(2, 3)]]
    names = ["kappa", "a_div", "e_eom", "c12", "c13", "c23"]
    f = fit(H - K, basis, names)
    W = P["W"]
    if isinstance(f, dict):
        pred = {"kappa": P["tauA"], "a_div": 1, "e_eom": 1}
        for (i, j), nm in (((1, 2), "c12"), ((1, 3), "c13"), ((2, 3), "c23")):
            pred[nm] = X(-(iu * hbar * c / 8) * (W[i - 1, j - 1] - W[j - 1, i - 1]))
        okf = all(X(f[k_] - pred[k_]) == 0 for k_ in names)
        L3.check(f"{tag} MAIN fit: H - K_tau = kappa q c chi^dag chi + a Div + e EOM + sum c_ij chi^dag[g^i,g^j] chi is consistent and unique; "
                 f"kappa = tau.A = {f['kappa']}, a = {f['a_div']}, e = {f['e_eom']}, c_ij = -(i hbar c/8)(W_ij - W_ji)", okf)
        L3.control(f"{tag} fitted kappa = N n.A (= {P['nA']}) instead of tau.A", X(f["kappa"] - P["nA"]) == 0)
    else:
        L3.check(f"{tag} MAIN fit consistent and unique (got {f})", False)
    full = X(K + P["gauge_tau"] + P["Div"] + P["Rrot"] + P["EOM"])
    L3.check(f"{tag} MAIN: H = (sqrt(-g)/N) n_mu tau_nu T^{{mu nu}} + q c tau.A chi^dag chi + Div + R_rot + EOM, exactly, off shell", is_zero(H - full))
    Wsym = (W + W.T) / 2
    if R_zero:
        L3.check(f"{tag} declared Lie-dragged (up to symmetric strain): W antisymmetric part = 0, R_rot = 0 (W = {list(W)})",
                 is_zero(W - W.T) and P["Rrot"] == 0)
    else:
        L3.check(f"{tag} dreibein rotates along tau: W - W^T != 0, R_rot != 0", nz(W - W.T) and nz(P["Rrot"]))
    # ---------- claim (b)
    L3.check(f"{tag} (b) K_tau = N eps_E + P_N, P_N = (sqrt(-g)/N) n_mu N_nu T^{{mu nu}} (momentum density along the shift)",
             is_zero(K - P["Neps"] - P["PN"]))
    fb = fit(P["PN"] - P["covshift"], [P["Div"], P["SigShift"], P["EOM"]], ["a", "s", "e"])
    L3.check(f"{tag} (b) fit: P_N - (i hbar c/2) N^mu chibar g^0 D<->_mu chi = a Div + s (i hbar c/4) calS^{{rho mu nu}} d_rho N_mu d_nu ct + e EOM: "
             f"{fb} (expected a = -1, s = 1, e = -1)", isinstance(fb, dict) and fb["a"] == -1 and fb["s"] == 1 and fb["e"] == -1)
    L3.check(f"{tag} (b) printed shift + spin (Sec. IV C) = P_N + q c N^mu A_mu chi^dag chi + Div + R_rot + EOM, off shell",
             is_zero(P["shift"] + P["spin_n"] - (P["PN"] + q * c * P["NA"] * P["cdc"] + P["Div"] + P["Rrot"] + P["EOM"])))
    # ---------- controls
    if controls:
        rest = X(P["gauge_tau"] + P["Div"] + P["Rrot"] + P["EOM"])
        L3.control(f"{tag} unsymmetrized (canonical) tensor in place of the symmetric one", is_zero(H - (P["Kcan"] + rest)))
        L3.control(f"{tag} canonical tensor with the gamma index on tau", is_zero(H - (P["Kcan_swap"] + rest)))
        L3.control(f"{tag} n_mu n_nu in place of n_mu tau_nu (N eps_E)", is_zero(H - (P["Neps"] + rest)))
        L3.control(f"{tag} gauge term dropped", is_zero(H - (K + P["Div"] + P["Rrot"] + P["EOM"])))
        L3.control(f"{tag} gauge term q c N n.A (Sec. IV C form) instead of q c tau.A", is_zero(H - (K + P["gauge_n"] + P["Div"] + P["Rrot"] + P["EOM"])))
        L3.control(f"{tag} gauge term with the opposite sign", is_zero(H - (K - P["gauge_tau"] + P["Div"] + P["Rrot"] + P["EOM"])))
        L3.control(f"{tag} divergence with the opposite sign", is_zero(H - (K + P["gauge_tau"] - P["Div"] + P["Rrot"] + P["EOM"])))
        L3.control(f"{tag} divergence with factor 1/2", is_zero(H - (K + P["gauge_tau"] + P["Div"] / 2 + P["Rrot"] + P["EOM"])))
        L3.control(f"{tag} EL remainder dropped (off shell)", is_zero(H - (K + P["gauge_tau"] + P["Div"] + P["Rrot"])))
        L3.control(f"{tag} R_rot dropped (the form without the rotation-rate term)", is_zero(H - (K + P["gauge_tau"] + P["Div"] + P["EOM"])),
                   expect="NOT DISCRIMINATING" if R_zero else "KILLED")
        L3.control(f"{tag} R_rot with W -> W^T (sense of the rotation rate reversed)",
                   is_zero(H - (K + P["gauge_tau"] + P["Div"] + P["Rrot_of"](W.T) + P["EOM"])),
                   expect="NOT DISCRIMINATING" if R_zero else "KILLED")
        L3.control(f"{tag} R_rot with an extra symmetric part of W (declared invisible: [g^i, g^j] is antisymmetric)",
                   is_zero(H - (K + P["gauge_tau"] + P["Div"] + P["Rrot_of"](W + Matrix(3, 3, lambda i, j: Rational(i + j + 2, 3))) + P["EOM"])),
                   expect="NOT DISCRIMINATING")
        L3.control(f"{tag} Dirac identity with calS normalised without the 1/3! (weight 1)",
                   is_zero(P["Aanti"][0][1] + (iu * hbar * c / 4) * 6 * P["dS"][(0, 1)] - P["eom_pair"](0, 1) / 4))
    # ---------- the identity as a test of the spin connection (R_rot uses no omega, spin(tau.omega) does)
    if omega_controls:
        for nm, omx in (("alternative slot-I omega", bg["V"].spin_connection(bg["chiE"], bg["dchiE"], slot="I")),
                        ("generic antisymmetric omega", rr_antisym_omega(random.Random(6900)))):
            Px = pieces(dict(bg, om=omx))
            L3.control(f"{tag} MAIN identity with the {nm} in L, D and the spin term (needs nabla gamma_chi = 0)",
                       X(Px["H"] - Px["Ktau"] - Px["gauge_tau"] - Px["Div"] - Px["Rrot"] - Px["EOM"]) == 0)
    # ---------- on shell (adapted coordinates: solve EL for d_0 chi, d_0 chi^*)
    if onshell and bg.get("adapted"):
        sh = onshell_map(P["ELb"], P["ELr"])
        S_ = lambda e: X(sp.sympify(e).xreplace(sh))
        L3.check(f"{tag} on shell: EL_chibar = EL_chi = 0 after solving for d_0 chi, d_0 chi^* (coefficient i hbar c g^0 invertible)",
                 is_zero(P["ELb"].xreplace(sh).applyfunc(X)) and is_zero(P["ELr"].xreplace(sh).applyfunc(X)) and S_(P["EOM"]) == 0)
        L3.check(f"{tag} on shell: H = K_tau + q c tau.A chi^dag chi + Div + R_rot (no EL term)", S_(H - K - P["gauge_tau"] - P["Div"] - P["Rrot"]) == 0)
        L3.check(f"{tag} on shell: L = 0 (S60) and K_tau = (i hbar c/2) chibar g^0 tau.D<-> chi + N_mu d_nu ct A^{{mu nu}}", S_(P["L"]) == 0)
        resid = S_(H - K - P["gauge_tau"] - P["Div"])
        if R_zero:
            L3.check(f"{tag} on shell: the form H = K_tau + q c tau.A chi^dag chi + Div holds (R_rot = 0)", resid == 0)
        else:
            L3.check(f"{tag} on shell: the form without R_rot fails by exactly R_rot (derivative-free spin term, not a divergence)",
                     X(resid - P["Rrot"]) == 0 and resid != 0)
        if controls:
            L3.control(f"{tag} on shell: EL remainder dropped (expected invisible on shell)", S_(H - (K + P["gauge_tau"] + P["Div"] + P["Rrot"])) == 0,
                       expect="NOT DISCRIMINATING")
            L3.control(f"{tag} on shell: divergence dropped", S_(H - (K + P["gauge_tau"] + P["Rrot"])) == 0)
    return P


def onshell_map(ELb, ELr):
    """Solve EL_chibar = 0 for d_0 chi and EL_chi = 0 for d_0 chi^* (adapted coordinates x^0 = ct)."""
    ut, vt = J.du[0], J.dv[0]
    Mt = ELb.jacobian(ut)
    b0 = ELb.xreplace({x: 0 for x in ut})
    su = (-Mt.inv() * b0).applyfunc(X)
    ELrT = ELr.T
    Mr = ELrT.jacobian(vt)
    r0 = ELrT.xreplace({x: 0 for x in vt})
    sv = (-Mr.inv() * r0).applyfunc(X)
    return {**{ut[a]: su[a] for a in IDX}, **{vt[a]: sv[a] for a in IDX}}


# ----------------------------------------------------------------------------- backgrounds in ADM-adapted coordinates
def unit(i):
    return Matrix([1 if k == i else 0 for k in IDX])


def bg_adapted(tag, N0, dN, S0, dS, F0, dF, A):
    """Route A: x = (ct, y), chiE^mu_0 = n^mu = (1/N, -N^i/N), chiE^mu_ihat = (0, F^i_ihat); tau = delta_0, d_mu ct = delta^0_mu."""
    adm = ADMFrameJet(N0, dN, S0, dS, F0, dF)
    return dict(tag=tag, N0=N0, dN=list(dN), chiE=adm.chiE, dchiE=adm.dchiE, V=adm.V, om=adm.om, n_lo=adm.n0, n_up=adm.n_up,
                dn_lo=[dN[l] * unit(0) for l in IDX], dct=unit(0), ddct=zeros(4), tau=unit(0), dtau=[zeros(4, 1)] * 4,
                Nsh=Matrix([0, *list(S0)]), dNsh=[Matrix([0, *list(dS[:, l])]) for l in IDX], A=A,
                dy=[unit(i) for i in SPATIAL], dx=[unit(i) for i in SPATIAL], adapted=True)
