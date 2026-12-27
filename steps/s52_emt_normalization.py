"""S52 -- Sign and normalization of the printed energy-momentum tensor (Sec. IV C).

  (c1) Flat spacetime, E^mu_I = delta, constant-time foliation t = x^0bar/c (N = 1, N^i = 0, y^i = x^i):
       eps_E = n_mu n_nu T^{mu nu} equals the free Dirac Hamiltonian density
           -(i hbar c/2)[psi^dag alpha^j d_j psi - d_j psi^dag alpha^j psi] + m c^2 psi^dag beta psi    (alpha^j = g^0 g^j, beta = g^0)
       OFF SHELL; on a positive-energy plane wave psi = u exp(-i p_mu x^mu/hbar), H u = +E u, it equals +E u^dag u > 0.
  (c2) The printed T^{mu nu} equals the tensor obtained by varying the manuscript action with respect to the vierbein,
           T_{mu nu} = (1/sqrt(-g)) e_{nu I} dS/dE^mu_I, symmetrized in (mu nu)     [= (2/sqrt(-g)) dS/dg^{mu nu} for the metric part],
       at first order around flat space (i.e. the functional derivative evaluated on the flat background), with psi and the
       one-form A_mu held fixed. The sign convention of this definition is not stated in the manuscript: it is CALIBRATED here with the
       same code path on a real scalar field, requiring T_00 = (1/2) sum_mu (d_mu phi)^2 + (1/2) mu^2 phi^2 >= 0 (mostly-minus).
       The spin-connection part of the variation (a total derivative, -d_rho B^rho) is shown to be antisymmetric in (mu nu), so it drops
       out on symmetrization (checked, not assumed).
Representation: spinor components and first derivatives independent symbols (off shell); vierbein perturbation E = 1 + eps H(x)
with H and dH = d_rho H independent symbols (an exact first-order jet), truncated consistently at O(eps).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # steps/
from _energy50 import *                                                             # noqa: F401,F403

L = Ledger("S52", "Sign/normalization of T^{mu nu}: flat Dirac Hamiltonian, plane wave, vierbein variation (Sec. IV C)")

# =============================================================================== (c1) flat space, constant-time foliation
Vf = VierbeinJet(eye(4), [zeros(4) for _ in IDX])
gam0, ginv0 = Vf.gam, Vf.ginv0
Gsp0 = Gamma_spinor(Vf.om, +1)
L.check("(c1) invariant flat: e^T E = 1, g = eta, Gamma_mu = 0, nabla_mu gamma^nu = 0",
        is_zero(Vf.e0.T * Vf.E0 - I4) and Vf.g0 == eta and all(is_zero(G) for G in Gsp0) and is_zero(nabla_gamma(gam0, Vf.dgam, Vf.Gam, Gsp0)))
n_lo = Matrix([1, 0, 0, 0])                                              # n_mu = N d_mu(x^0bar), N = (g^{00})^{-1/2} = 1
Nf = 1 / sqrt(ginv0[0, 0])
L.check("(c1) constant-time foliation: N = 1, n_mu n^mu = 1, shift N^mu = 0 (tau = n for x^i = y^i)", Nf == 1 and (n_lo.T * ginv0 * n_lo)[0, 0] == 1)
alpha = [None] + [gamma[0] * gamma[j] for j in (1, 2, 3)]
beta = gamma[0]
Azero = [0, 0, 0, 0]

# ---- off shell
psi = Matrix(symbols("u0:4")); psid = Matrix(symbols("ud0:4")).T                          # psi, psi^dagger independent
dpsi = [Matrix(symbols(f"d{mu}u0:4")) for mu in IDX]; dpsid = [Matrix(symbols(f"d{mu}ud0:4")).T for mu in IDX]
psib = psid * gamma[0]; dpsib = [dpsid[mu] * gamma[0] for mu in IDX]
Dpsi, Dpsib = covariant(psi, psib, dpsi, dpsib, Gsp0, A=Azero)
Tf, Lf = T_upper(gam0, ginv0, psi, psib, Dpsi, Dpsib)
epsE = sp.expand(contract_nn(Tf, n_lo))                                 # sqrt(-g)/N = 1
epsH = sp.expand(-(i_unit * hbar * c / 2) * sum((psid * alpha[j] * dpsi[j] - dpsid[j] * alpha[j] * psi)[0, 0] for j in (1, 2, 3))
                 + m * c**2 * (psid * beta * psi)[0, 0])
L.check("(c1) OFF SHELL: eps_E = psi^dag [ c alpha.p + beta m c^2 ] psi (symmetrized p = -i hbar d)", is_zero(epsE - epsH))
control(L, "(c1) off shell: T without the -g^{mu nu} L term is not the Hamiltonian density",
        nz(contract_nn(T_upper(gam0, ginv0, psi, psib, Dpsi, Dpsib, Lcoef=0)[0], n_lo) - epsH))
control(L, "(c1) off shell: overall sign of T flipped", nz(-epsE - epsH))

# ---- plane waves
def plane_wave(pmag_over_mc, direction, phi):
    """Positive-energy plane wave with |p| = r m c, E = sqrt(1 + r^2) m c^2 rational (Pythagorean r)."""
    pv = [pmag_over_mc * m * c * d for d in direction]
    Ep = sqrt(1 + pmag_over_mc**2) * m * c**2
    assert sqrt(1 + pmag_over_mc**2).is_Rational
    sp_ = sum((pv[j] * [sigma_x, sigma_y, sigma_z][j] for j in range(3)), zeros(2))
    u = Matrix.vstack((Ep + m * c**2) * phi, c * sp_ * phi)
    p_lo = [Ep / c, -pv[0], -pv[1], -pv[2]]                               # p_mu, p_mu x^mu = E t - p.x
    H = c * sum((pv[j] * alpha[j + 1] for j in range(3)), zeros(4)) + beta * m * c**2
    return u, p_lo, Ep, H

PW = [(Rational(3, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7)), Matrix([Rational(2, 3) + i_unit / 2, -Rational(1, 5) + 3 * i_unit / 7])),
      (Rational(12, 5), (Rational(2, 3), -Rational(1, 3), Rational(2, 3)), Matrix([-Rational(3, 4) + i_unit / 3, Rational(5, 6) - i_unit / 4]))]
for k, (r, d, phi) in enumerate(PW):
    tag = f"[plane wave {k + 1}: |p| = {r} m c]"
    u, p_lo, Ep, H = plane_wave(r, d, phi)
    ud = dagger(u)
    L.check(f"{tag} invariant H_D u = +E u with E = {sp.factor(Ep)} > 0", is_zero(H * u - Ep * u) and bool(Ep > 0))
    L.check(f"{tag} invariant Dirac eq. of the manuscript (i hbar c gamma^mu d_mu - m c^2) psi = 0, i.e. (c gamma^mu p_mu - m c^2) u = 0",
            is_zero(c * sum((p_lo[mu] * gam0[mu] for mu in IDX), zeros(4)) * u - m * c**2 * u))
    vals = {}
    for a in range(4):
        vals[psi[a]] = u[a]; vals[psid[a]] = ud[a]
        for mu in IDX:
            vals[dpsi[mu][a]] = -(i_unit / hbar) * p_lo[mu] * u[a]
            vals[dpsid[mu][a]] = (i_unit / hbar) * p_lo[mu] * ud[a]
    eps_pw = sp.expand(epsE.subs(vals, simultaneous=True))
    norm = sp.expand((ud * u)[0, 0])
    L.check(f"{tag} (c1) eps_E = n n T^{{mu nu}} = +E u^dag u", is_zero(eps_pw - Ep * norm))
    L.check(f"{tag} (c1) u^dag u > 0, hence eps_E > 0", bool(sp.expand(norm / (m**2 * c**4)) > 0))
    L.check(f"{tag} on shell L = 0 (so the g^{{mu nu}} L term is invisible on shell)", is_zero(Lf.subs(vals, simultaneous=True)))
    T00_kin = sp.expand(((i_unit * hbar * c / 2) * sbil(psib, gam0[0], Dpsi[0], Dpsib[0], psi)).subs(vals, simultaneous=True))
    L.check(f"{tag} second route: normal-derivative form (i hbar c/2) psibar gamma^0 d<->_0 psi = +E u^dag u", is_zero(T00_kin - Ep * norm))
    control(L, f"{tag} kinetic sign flipped in T (-(i hbar c/4)...) gives -E u^dag u",
            nz(sp.expand(contract_nn(T_upper(gam0, ginv0, psi, psib, Dpsi, Dpsib, kin=-Rational(1, 4))[0], n_lo).subs(vals, simultaneous=True)) - Ep * norm))
    control(L, f"{tag} L coefficient 0 instead of 1 (on shell L = 0, so this cannot be seen here; pinned off shell in S50)",
            nz(sp.expand(contract_nn(T_upper(gam0, ginv0, psi, psib, Dpsi, Dpsib, Lcoef=0)[0], n_lo).subs(vals, simultaneous=True)) - Ep * norm),
            discriminating=False)
    # negative-energy partner (classical mode, for the record): w with H w = -E w
    sp_ = sum((p * s for p, s in zip([r * m * c * dd for dd in d], [sigma_x, sigma_y, sigma_z])), zeros(2))
    w = Matrix.vstack(-c * sp_ * phi, (Ep + m * c**2) * phi)
    L.check(f"{tag} negative-energy spinor: H_D w = -E w", is_zero(H * w + Ep * w))
    k_lo = [-Ep / c] + p_lo[1:]
    wd = dagger(w)
    valsw = {}
    for a in range(4):
        valsw[psi[a]] = w[a]; valsw[psid[a]] = wd[a]
        for mu in IDX:
            valsw[dpsi[mu][a]] = -(i_unit / hbar) * k_lo[mu] * w[a]
            valsw[dpsid[mu][a]] = (i_unit / hbar) * k_lo[mu] * wd[a]
    L.check(f"{tag} negative-energy classical mode: eps_E = -E w^dag w (sign of the classical density follows H_D)",
            is_zero(epsE.subs(valsw, simultaneous=True) - (-Ep) * sp.expand((wd * w)[0, 0])))

# =============================================================================== (c2) vierbein variation around flat space
eps = symbols("epsilon")
Hs = Matrix(4, 4, lambda mu, I: symbols(f"h_{mu}{I}"))                     # E^mu_I = delta + eps H[mu, I]
dHs = [Matrix(4, 4, lambda mu, I: symbols(f"dh_{r}{mu}{I}")) for r in IDX]  # d_rho H[mu, I]


def tr1(x):
    """truncate a polynomial in eps (scalar or Matrix) at O(eps)."""
    if hasattr(x, "applyfunc"):
        return x.applyfunc(tr1)
    x = sp.expand(x)
    return x.coeff(eps, 0) + eps * x.coeff(eps, 1)


E1 = eye(4) + eps * Hs
dE1 = [eps * dHs[r] for r in IDX]
e1 = (eye(4) - eps * Hs).T                                                 # (E^{-1})^T to O(eps)
L.check("(c2) invariant e^T E = 1 + O(eps^2)", is_zero(tr1(e1.T * E1) - I4))
g1 = tr1(e1 * eta * e1.T)
ginv1 = tr1(E1 * eta * E1.T)
L.check("(c2) invariant g g^{-1} = 1 + O(eps^2)", is_zero(tr1(g1 * ginv1) - I4))
g1lin = lambda Hm: -(Hm.T * eta + eta * Hm)                                # O(eps) part of g_{mu nu} as a function of H
L.check("(c2) O(eps) part of g_{mu nu} is -(H^T eta + eta H)", is_zero(g1 - eta - eps * g1lin(Hs)))
dg1 = [eps * g1lin(dHs[r]) for r in IDX]                                    # d_rho g_{mu nu}
sqrtmg1 = 1 - eps * Hs.trace()                                              # sqrt(-g) = 1/det E
L.check("(c2) invariant (sqrt(-g))^2 = -det g + O(eps^2)", is_zero(tr1(sqrtmg1**2 + g1.det())))
Gam1 = [[[tr1(sum(ginv1[nu, r] * (dg1[mu][r, s] + dg1[s][r, mu] - dg1[r][mu, s]) for r in IDX) / 2) for s in IDX] for mu in IDX] for nu in IDX]
om1 = [[[tr1(sum(g1[nu, lam] * E1[lam, I] * (dE1[mu][nu, J] + sum(Gam1[nu][mu][s] * E1[s, J] for s in IDX)) for nu in IDX for lam in IDX))
         for J in IDX] for I in IDX] for mu in IDX]                         # omega_{mu IJ}, paper formula (slot J)
Gsp1 = Gamma_spinor(om1, +1)
gam1 = gamma_world(E1)
dgam1 = [[sum((dE1[mu][nu, I] * gamma[I] for I in IDX), zeros(4)) for nu in IDX] for mu in IDX]
L.check("(c2) invariant nabla_mu gamma^nu = 0 to O(eps) for the perturbed vierbein (all mu, nu)", is_zero(tr1(nabla_gamma(gam1, dgam1, Gam1, Gsp1))))
L.check("(c2) invariant omega_{mu IJ} = -omega_{mu JI} to O(eps)", all(is_zero(om1[mu][I][J] + om1[mu][J][I]) for mu in IDX for I in IDX for J in IDX))

hflat = {s: 0 for s in list(Hs) + [x for M_ in dHs for x in M_]}


def variational_tensor(Lag, field_syms, dfield_syms):
    """Theta_mu^I = dL1/dH[mu,I] - d_rho (dL1/d dH[rho][mu,I]),  T_{mu nu} = Theta_mu^I e_{nu I} at flat (e_{nu I} = eta_{I nu}).
    Returns (T_sym, T_unsym, T_from_B) with T_from_B the -d_rho B part alone.  d_rho acts by the chain rule on the field symbols."""
    L1 = sp.expand(Lag).coeff(eps, 1)
    Th = zeros(4); ThB = zeros(4)
    for mu in IDX:
        for I in IDX:
            A_ = sp.diff(L1, Hs[mu, I]).subs(hflat)
            Bt = 0
            for r in IDX:
                Bc = sp.expand(sp.diff(L1, dHs[r][mu, I]).subs(hflat))
                assert not (Bc.free_symbols & (set(dfield_syms[r]) | set(Avec))), "B must depend on the fields only"
                Bt += sum(sp.diff(Bc, f) * df_ for f, df_ in zip(field_syms, dfield_syms[r]))
            Th[mu, I] = sp.expand(A_ - Bt)
            ThB[mu, I] = sp.expand(-Bt)
    Tun = Th * eta                                                          # T_{mu nu} = Theta_mu^I eta_{I nu}
    TB = ThB * eta
    return (Tun + Tun.T) / 2, Tun, TB


# ---- calibration on a real scalar field: L = sqrt(-g)[ (1/2) g^{mu nu} d phi d phi - (1/2) mu^2 phi^2 ]
phi_, mus = symbols("phi mu_s", positive=True)
dphi = list(symbols("dphi0:4"))
Ls = sqrtmg1 * (sum(ginv1[a, b] * dphi[a] * dphi[b] for a in IDX for b in IDX) / 2 - mus**2 * phi_**2 / 2)
Ts, _, _ = variational_tensor(Ls, [phi_], [[0]] * 4)
Ls0 = sum(eta[a, a] * dphi[a]**2 for a in IDX) / 2 - mus**2 * phi_**2 / 2
L.check("(c2) calibration, scalar: T_{mu nu} = d_mu phi d_nu phi - eta_{mu nu} L   [definition T = (1/sqrt(-g)) e_{nu I} dS/dE^mu_I, sym]",
        is_zero(Ts - Matrix(4, 4, lambda a, b: dphi[a] * dphi[b] - eta[a, b] * Ls0)))
L.check("(c2) calibration, scalar: T_00 = (1/2) sum_mu (d_mu phi)^2 + (1/2) mu^2 phi^2 >= 0  (sign convention fixed)",
        is_zero(Ts[0, 0] - (sum(d**2 for d in dphi) / 2 + mus**2 * phi_**2 / 2)))

# ---- Dirac action, manuscript Eq. (LagOriginal), psi and A_mu fixed
xi = Matrix(symbols("w0:4")); xib = Matrix(symbols("wb0:4")).T
dxi = [Matrix(symbols(f"d{mu}w0:4")) for mu in IDX]; dxib = [Matrix(symbols(f"d{mu}wb0:4")).T for mu in IDX]
Dx1, Dxb1 = covariant(xi, xib, dxi, dxib, Gsp1)
Ld = sqrtmg1 * ((i_unit * hbar * c / 2) * sum(sbil(xib, gam1[mu], Dx1[mu], Dxb1[mu], xi) for mu in IDX) - m * c**2 * (xib * xi)[0, 0])
fields = list(xi) + list(xib)
dfields = [list(dxi[r]) + list(dxib[r]) for r in IDX]
Tvar, Tvar_un, TB = variational_tensor(Ld, fields, dfields)
Dx0, Dxb0 = covariant(xi, xib, dxi, dxib, Gsp0)
Tp_up, _ = T_upper(gam0, ginv0, xi, xib, Dx0, Dxb0)
Tp = (eta * Tp_up * eta).applyfunc(sp.expand)                              # printed T_{mu nu} at flat
L.check("(c2) MAIN: symmetrized vierbein-variational T_{mu nu} = printed T_{mu nu} (sign and factor), off shell, A_mu included", is_zero(Tvar - Tp))
L.check("(c2) spin-connection part -d_rho B^rho of the variation is antisymmetric in (mu nu) ...", is_zero(TB + TB.T))
L.check("(c2) ... and nonzero (so its dropping out under symmetrization is a real cancellation)", nz(TB))
control(L, "(c2) unsymmetrized variational tensor vs printed symmetric T (off shell the antisymmetric part survives)", nz(Tvar_un - Tp))
Tp_k = (eta * T_upper(gam0, ginv0, xi, xib, Dx0, Dxb0, kin=Rational(1, 2))[0] * eta).applyfunc(sp.expand)
control(L, "(c2) printed T with kinetic prefactor i hbar c/2 instead of i hbar c/4", nz(Tvar - Tp_k))
Tp_L = (eta * T_upper(gam0, ginv0, xi, xib, Dx0, Dxb0, Lcoef=-1)[0] * eta).applyfunc(sp.expand)
control(L, "(c2) printed T with +g^{mu nu} L/sqrt(-g)", nz(Tvar - Tp_L))
control(L, "(c2) overall sign: -T_printed (the definition with the opposite sign convention)", nz(Tvar + Tp))

L.finish()
