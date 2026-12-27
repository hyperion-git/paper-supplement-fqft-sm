"""Helpers for steps S50-S52 and S39 (Eulerian energy density, Sec. IV C).

Builds on ../common.py (gamma matrices, VierbeinJet, Ledger, ...), which is imported unchanged.
Everything here is exact (Rational / symbols); no floats.

Objects:
  * spinor_symbols(...)    independent symbols for psi, psibar and their first derivatives (off shell by construction)
  * T_upper(...)           the printed symmetric tensor  T^{mu nu} = (i hbar c/4) psibar(g^mu D<->^nu + g^nu D<->^mu)psi - g^{mu nu} L/sqrt(-g)
                           with knobs for the controls (kinetic factor, L coefficient, unsymmetrized variant)
  * rational_hyperboloid   point E^(n)_I on the unit hyperboloid with RATIONAL C^+_I (from a Pythagorean pair c^2 = 1 + s^2)
  * foliation_jet(...)     S38-type foliation at the point: n_mu = e_mu^J E^(n)_J, d_mu(ct) = n_mu / N0 (rational lapse N0),
                           generic rational d_mu y^i, and a rational symmetric Hessian d_mu d_nu (ct) for the first-order jet of n_mu
  * K_jet(...)             jet of T^{-1} = C^+_I gamma^0 gamma^I for a jet of E^(n)_I (copied from steps/s37_modspin.py, not imported:
                           importing a step executes it)
  * Lambda_of(T, Tinv)     M[I, J] = Lambda_J^I from T gamma^I T^{-1} = Lambda_J^I gamma^J
  * nabla_gamma(...)       nabla_mu gamma^nu = d_mu gamma^nu + Gamma^nu_{mu lam} gamma^lam + [Gamma_mu, gamma^nu]  for all mu, nu
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root (common.py)
from common import *                                                                  # noqa: F401,F403

hbar, c, m, q = symbols("hbar c m q", positive=True)
Avec = list(symbols("A0:4"))           # A_mu, generic (commuting) symbols


def spinor_symbols(name):
    """psi (4x1), psibar (1x4), dpsi[mu] (4x1), dpsibar[mu] (1x4): all independent symbols."""
    psi = Matrix(symbols(f"{name}0:4"))
    psib = Matrix(symbols(f"{name}b0:4")).T
    dpsi = [Matrix(symbols(f"d{mu}{name}0:4")) for mu in IDX]
    dpsib = [Matrix(symbols(f"d{mu}{name}b0:4")).T for mu in IDX]
    return psi, psib, dpsi, dpsib


def covariant(psi, psib, dpsi, dpsib, Gsp, A=None):
    """D_mu psi = (d_mu + (i/hbar) q A_mu + Gamma_mu) psi,  D_mu psibar = d_mu psibar - psibar((i/hbar) q A_mu + Gamma_mu)."""
    A = A if A is not None else Avec
    Dpsi = [dpsi[mu] + (i_unit * q / hbar) * A[mu] * psi + Gsp[mu] * psi for mu in IDX]
    Dpsib = [dpsib[mu] - psib * ((i_unit * q / hbar) * A[mu] * I4 + Gsp[mu]) for mu in IDX]
    return Dpsi, Dpsib


def sbil(psib, M, Dpsi_nu, Dpsib_nu, psi):
    """psibar M D<->_nu psi = psibar M (D_nu psi) - (D_nu psibar) M psi  (scalar)."""
    return (psib * M * Dpsi_nu - Dpsib_nu * M * psi)[0, 0]


def T_upper(gam, ginv, psi, psib, Dpsi, Dpsib, kin=Rational(1, 4), Lcoef=1, symmetrize=True):
    """T^{mu nu} = kin * i hbar c * psibar(gamma^mu D<->^nu + gamma^nu D<->^mu) psi - Lcoef * g^{mu nu} L/sqrt(-g),
    L/sqrt(-g) = psibar[(i hbar c/2) gamma^mu D<->_mu - m c^2] psi,  D<->^nu = g^{nu lam} D<->_lam.
    symmetrize=False: kin * i hbar c * 2 psibar gamma^mu D<->^nu psi (canonical-type, unsymmetrized) - Lcoef g L."""
    B = [[sbil(psib, gam[mu], Dpsi[lam], Dpsib[lam], psi) for lam in IDX] for mu in IDX]     # psibar g^mu D<->_lam psi
    Bup = [[sum(ginv[nu, lam] * B[mu][lam] for lam in IDX) for nu in IDX] for mu in IDX]    # psibar g^mu D<->^nu psi
    Lsc = (i_unit * hbar * c / 2) * sum(B[mu][mu] for mu in IDX) - m * c**2 * (psib * psi)[0, 0]
    T = zeros(4)
    for mu in IDX:
        for nu in IDX:
            k = (Bup[mu][nu] + Bup[nu][mu]) if symmetrize else 2 * Bup[mu][nu]
            T[mu, nu] = kin * i_unit * hbar * c * k - Lcoef * ginv[mu, nu] * Lsc
    return T, Lsc


def contract_nn(T, n_lo):
    return sum(n_lo[mu] * n_lo[nu] * T[mu, nu] for mu in IDX for nu in IDX)


# ----------------------------------------------------------------------------- frame-fixing data
def rational_hyperboloid(s, direction):
    """E^(n)_I = (1 + 2 s^2, 2 s cc u) with cc = sqrt(1+s^2) rational, u a rational unit vector.
    Then C^+_0 = sqrt((E0+1)/2) = cc and sqrt((E0-1)/2) = s are rational, so T_{gamma0}^{-1} is rational.
    (Sign of the spatial part: E_ihat = +2 s cc u_ihat; the boost direction is -E_ihat/E^(n).)"""
    cc = sqrt(1 + s**2)
    assert cc.is_Rational, "need a Pythagorean pair"
    assert sum(d**2 for d in direction) == 1
    return Matrix([1 + 2 * s**2, *[2 * s * cc * d for d in direction]])


def K_jet(En0, dEn):
    """Jet of T^{-1} = C^+_I(E^(n)) gamma^0 gamma^I for a jet (En0, dEn[mu]) of the hyperboloid point (exact).
    Copied verbatim in content from steps/s37_modspin.py."""
    E0 = En0[0]; Ev = En0[1:, :]
    Emag = sqrt(sum(Ev[i]**2 for i in range(3)))
    C0 = sqrt((E0 + 1) / 2); Cm = sqrt((E0 - 1) / 2)
    C = [C0, *[-Cm * Ev[i] / Emag for i in range(3)]]
    Tinv0 = sum((C[I] * gamma[0] * gamma[I] for I in IDX), zeros(4))
    dTinv = []
    for mu in IDX:
        dE0 = dEn[mu][0]; dEv = dEn[mu][1:, :]
        dEmag = sum(Ev[i] * dEv[i] for i in range(3)) / Emag
        dC0 = dE0 / (4 * C0); dCm = dE0 / (4 * Cm)
        dC = [dC0, *[-(dCm * Ev[i] / Emag + Cm * dEv[i] / Emag - Cm * Ev[i] * dEmag / Emag**2) for i in range(3)]]
        dTinv.append(sum((dC[I] * gamma[0] * gamma[I] for I in IDX), zeros(4)))
    return Tinv0, dTinv


def Lambda_of(T, Tinv):
    """M[I, J] = Lambda_J^I  with  T gamma^I T^{-1} = Lambda_J^I gamma^J  (trace projection, eta diagonal)."""
    M = zeros(4)
    for I in IDX:
        A = (T * gamma[I] * Tinv).applyfunc(sp.expand)
        for J in IDX:
            M[I, J] = sp.expand((A * eta[J, J] * gamma[J]).trace() / 4)
    return M


def nabla_gamma(gam, dgam, Gam, Gsp):
    """List of 16 matrices nabla_mu gamma^nu = d_mu gamma^nu + Gamma^nu_{mu lam} gamma^lam + [Gamma_mu, gamma^nu]."""
    out = []
    for mu in IDX:
        for nu in IDX:
            out.append(dgam[mu][nu] + sum((Gam[nu][mu][lam] * gam[lam] for lam in IDX), zeros(4)) + comm(Gsp[mu], gam[nu]))
    return Matrix.vstack(*out)


def foliation_jet(V, En, N0, seed):
    """Foliation data at the test point (S38 construction, extended by a first-order jet of n_mu).

    n_mu = e_mu^J E^(n)_J  (so E^(n)_I = n_mu E^mu_I exactly),  d_mu(ct) = n_mu / N0  => lapse N = N0 (rational),
    d_mu y^i = generic rational rows,  Hessian H_{mu nu} = d_mu d_nu (ct) = generic rational symmetric.
    Jet:  d_mu N = -(1/2) N^3 [ d_mu g^{ab} d_a ct d_b ct + 2 g^{ab} H_{mu a} d_b ct ],
          d_mu n_nu = (d_mu N) d_nu ct + N H_{mu nu},   d_mu E^(n)_I = (d_mu n_nu) E^nu_I + n_nu d_mu E^nu_I.
    """
    E, e, g, ginv = V.E0, V.e0, V.g0, V.ginv0
    n_lo = e * En
    n_up = ginv * n_lo
    rows = (eye(4) + rand_rational_matrix(200 + seed, den=(3, 4, 5)) / 3)[1:, :]
    Jco = Matrix.vstack(n_lo.T / N0, rows)                 # rows: d_mu(ct), d_mu y^i
    Jvec = Jco.inv()                                       # columns: tau^mu, d_i x^mu
    dct = Jco[0, :].T
    dy = [Jco[i, :].T for i in (1, 2, 3)]
    tau = Jvec[:, 0]
    dx = [Jvec[:, i] for i in (1, 2, 3)]
    N = 1 / sqrt((dct.T * ginv * dct)[0, 0])
    Nshift = tau - N * n_up
    Ny = [(Nshift.T * dy[i])[0, 0] for i in range(3)]
    h_up = ginv - n_up * n_up.T
    h_lo = g - n_lo * n_lo.T
    hy_up = Matrix(3, 3, lambda i, j: (dy[i].T * h_up * dy[j])[0, 0])
    hy_lo = Matrix(3, 3, lambda i, j: (dx[i].T * h_lo * dx[j])[0, 0])
    # first-order jet of the normal from a rational symmetric Hessian of ct
    Hr = rand_rational_matrix(300 + seed, den=(2, 3, 5, 7)) / 5
    Hct = (Hr + Hr.T) / 2
    dginv = [V.dE[mu] * eta * E.T + E * eta * V.dE[mu].T for mu in IDX]
    dN = [-(N**3 / 2) * ((dct.T * dginv[mu] * dct)[0, 0] + 2 * (Hct[mu, :] * ginv * dct)[0, 0]) for mu in IDX]
    dn_lo = [dN[mu] * dct + N * Hct[:, mu] for mu in IDX]                          # dn_lo[mu][nu] = d_mu n_nu
    dEn = [E.T * dn_lo[mu] + V.dE[mu].T * n_lo for mu in IDX]                       # d_mu E^(n)_I
    return dict(n_lo=n_lo, n_up=n_up, Jco=Jco, Jvec=Jvec, dct=dct, dy=dy, tau=tau, dx=dx, N=N, Nshift=Nshift, Ny=Ny,
                h_up=h_up, h_lo=h_lo, hy_up=hy_up, hy_lo=hy_lo, Hct=Hct, dN=dN, dn_lo=dn_lo, dEn=dEn)


def generic_foliation(V, seed):
    """S11-type foliation: fully generic rational Jacobian rows (irrational lapse N = 1/sqrt(rational))."""
    g, ginv = V.g0, V.ginv0
    Jco = eye(4) + rand_rational_matrix(100 + seed, den=(3, 4, 5)) / 3
    Jvec = Jco.inv()
    dct = Jco[0, :].T
    dy = [Jco[i, :].T for i in (1, 2, 3)]
    tau = Jvec[:, 0]
    dx = [Jvec[:, i] for i in (1, 2, 3)]
    norm2 = (dct.T * ginv * dct)[0, 0]
    assert norm2 > 0
    N = 1 / sqrt(norm2)
    n_lo = N * dct
    n_up = ginv * n_lo
    Nshift = tau - N * n_up
    Ny = [(Nshift.T * dy[i])[0, 0] for i in range(3)]
    h_up = ginv - n_up * n_up.T
    h_lo = g - n_lo * n_lo.T
    hy_up = Matrix(3, 3, lambda i, j: (dy[i].T * h_up * dy[j])[0, 0])
    hy_lo = Matrix(3, 3, lambda i, j: (dx[i].T * h_lo * dx[j])[0, 0])
    return dict(n_lo=n_lo, n_up=n_up, Jco=Jco, Jvec=Jvec, dct=dct, dy=dy, tau=tau, dx=dx, N=N, Nshift=Nshift, Ny=Ny,
                h_up=h_up, h_lo=h_lo, hy_up=hy_up, hy_lo=hy_lo)


def control(L, label, residual_nonzero, discriminating=True):
    """Three-way control verdict. A control is a deliberately wrong variant that MUST produce a nonzero residual.
    residual_nonzero True  -> KILLED (the check can fail: PASS of the control)
    residual_nonzero False -> SURVIVED (bad: the check is blind to this mutation), unless discriminating=False is declared
    beforehand, in which case it is reported as NOT DISCRIMINATING (structurally invisible, documented).
    A control declared with discriminating=False that is KILLED counts as a failure: the declaration is wrong."""
    if residual_nonzero:
        verdict = "KILLED"
        ok = discriminating
    elif not discriminating:
        verdict = "NOT DISCRIMINATING"
        ok = True
    else:
        verdict = "SURVIVED"
        ok = False
    L.n += 1
    if not ok:
        L.fails += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] control {verdict}: {label}")
    return verdict


def nz(expr):
    """True iff the exact expansion of expr (scalar or Matrix) is not identically zero."""
    return not is_zero(expr)
