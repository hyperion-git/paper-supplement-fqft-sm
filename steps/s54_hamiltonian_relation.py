"""S54 -- Relation between the coordinate-time Hamiltonian density and the Eulerian energy density (Sec. IV C).

Claim (Sec. IV C): decomposing Eq. (LagAfterADM)
    L = chibar[(i hbar c/2)(gamma^0 Dfrak<->^(tau)_t + N gamma_chi^{(y)i} Dfrak<->^{(y)}_i) - N m c^2] chi
via  N gamma_chi^{(y)i} = N chiE^{i(y)}_ihat gamma^ihat - N^{(y)i} gamma^0  and  tau^mu - N^mu = N n^mu  gives the exact relation
    H = N eps_E + (i hbar c/2) N^mu chi^dag d<->_mu chi - (i hbar c/8) N n^mu omega^(chi)_{mu ihat jhat} chi^dag [g^ihat, g^jhat] chi
        + q c N n^mu A_mu chi^dag chi,
with eps_E from Eq. (EnergyAfterRed).  H is defined by the Schroedinger form of the Lagrangian,
L = (i hbar/2) chi^dag d<->_t chi - H with d_t chi = c tau^nu d_nu chi.  A second route defines H canonically,
H = pi_chi d_t chi + d_t chi^* pi_{chi^*} - L with pi = dL/d(d_t chi), and must agree.
Method: generic world coordinates x, generic foliation and spatial coordinates y(x) (Route G of _jets53), boosted vierbein chiE
with its actual omega^(chi) and, separately, a generic antisymmetric rational omega (the identity is algebraic in omega);
symbolic spinors chi, chi^* and their first derivatives as independent symbols; both the covariant form (Eq. (LagAfterRed))
and the ADM form (Eq. (LagAfterADM)) of L.  Exact zero tests (expand); controls three-way.
"""
import random

from _jets53 import *            # noqa: F401,F403
from _jets53 import Ledger3, SEEDS_G, SPATIAL, hbar, c, m, q, iu, g0

L = Ledger3("S54", "H = N eps_E + shift + spin-rotation + gauge (Sec. IV C)")

ut, vt = Matrix(sp.symbols("ut0:4")), Matrix(sp.symbols("vt0:4"))                 # tau^nu d_nu chi, tau^nu d_nu chi^*
uy = [Matrix(sp.symbols(f"uy{i}_0:4")) for i in SPATIAL]                          # d_i^(y) x^nu d_nu chi
vy = [Matrix(sp.symbols(f"vy{i}_0:4")) for i in SPATIAL]
ra, rb = Matrix(sp.symbols("ra0:4", real=True)), Matrix(sp.symbols("rb0:4", real=True))
rp = [Matrix(sp.symbols(f"rp{mu}_0:4", real=True)) for mu in IDX]
rq = [Matrix(sp.symbols(f"rq{mu}_0:4", real=True)) for mu in IDX]
REAL_SUB = {}
for a in IDX:
    REAL_SUB[u[a]] = ra[a] + iu * rb[a]
    REAL_SUB[v[a]] = ra[a] - iu * rb[a]
    for mu in IDX:
        REAL_SUB[du[mu][a]] = rp[mu][a] + iu * rq[mu][a]
        REAL_SUB[dv[mu][a]] = rp[mu][a] - iu * rq[mu][a]


def is_real(expr):
    z = sp.expand(expr.xreplace(REAL_SUB))
    return sp.expand(z - sp.conjugate(z)) == 0


def chidag_M_chi(Mat):
    return sp.expand((v.T * Mat * u)[0, 0])


for seed, En, N0 in SEEDS_G:
    rng = random.Random(2000 + seed)
    V = generic_vierbein_jet(seed)
    fol = foliation_normal(V, En, N0, rng)
    Fr = FrameJet(V, fol["n0"], fol["Dn"])
    Jco, Jvec, dy, tau, dx = foliation_coords(rng, fol["T1"])
    A = Matrix([rr(rng) for _ in IDX])
    n0, n_up = fol["n0"], Fr.n_up
    tag = f"[G{seed}]"
    # ---------------------------------------------------------------- invariants
    L.check(f"{tag} e^T E = 1, n.n = 1, Jacobian: tau^mu d_mu ct = 1, tau^mu d_mu y^i = 0, d_i x^mu d_mu y^j = delta",
            is_zero(V.e0.T * V.E0 - eye(4)) and is_zero((n0.T * V.ginv0 * n0)[0, 0] - 1) and is_zero(Jco * Jvec - eye(4)))
    L.check(f"{tag} nabla_mu gamma_chi^nu = 0 (slot-J omega^(chi) of the boosted frame)", is_zero(nabla_gamma_residual(Fr)))
    L.check(f"{tag} lapse 1/sqrt(g^ab d_a ct d_b ct) = N = {N0}", is_zero((fol['T1'].T * V.ginv0 * fol['T1'])[0, 0] - 1 / N0**2))
    h_mix = eye(4) - n_up * n0.T                                     # h^mu_nu = delta^mu_nu - n^mu n_nu
    Nsh = h_mix * tau                                                # N^mu := h^mu_nu tau^nu (independent definition)
    Ny = [sp.expand((Nsh.T * dy[i])[0, 0]) for i in range(3)]
    L.check(f"{tag} shift N^mu = h^mu_nu tau^nu non-zero: N^(y)i = {Ny}", all(x != 0 for x in Ny))
    # ---------------------------------------------------------------- auxiliary decompositions
    gam_chi = gamma_world(Fr.chiE)
    gam_chi_y = [sum((dy[i][mu] * gam_chi[mu] for mu in IDX), zeros(4)) for i in range(3)]
    Ey = chiE_y(Fr, dy)
    L.check(f"{tag} tau^mu - N^mu = N n^mu", is_zero(tau - Nsh - N0 * n_up))
    L.check(f"{tag} chiE^{{i(y)}}_0 = n^mu d_mu y^i = -N^(y)i/N", is_zero(Matrix([Ey[i, 0] + Ny[i] / N0 for i in range(3)])))
    L.check(f"{tag} N gamma_chi^(y)i = N chiE^{{i(y)}}_ihat gamma^ihat - N^(y)i gamma^0 (i = 1,2,3)",
            is_zero_list([N0 * gam_chi_y[i] - (N0 * sum((Ey[i, a] * gamma[a] for a in SPATIAL), zeros(4)) - Ny[i] * g0) for i in range(3)]))
    L.control(f"{tag} same decomposition with + N^(y)i gamma^0",
              is_zero_list([N0 * gam_chi_y[i] - (N0 * sum((Ey[i, a] * gamma[a] for a in SPATIAL), zeros(4)) + Ny[i] * g0) for i in range(3)]))
    L.check(f"{tag} N^(y)i d_i x^nu = N^nu (shift tangent to Sigma_t, so N^(y)i D_i^(y) = N^nu D_nu)",
            is_zero(sum((Ny[i] * dx[i] for i in range(3)), zeros(4, 1)) - Nsh))
    L.check(f"{tag} {{gamma^0, [gamma^0, gamma^j]}} = 0 and {{gamma^0, [gamma^i, gamma^j]}} = 2 gamma^0 [gamma^i, gamma^j]",
            is_zero_list([acomm(g0, comm(g0, gamma[j])) for j in SPATIAL])
            and is_zero_list([acomm(g0, comm(gamma[i], gamma[j])) - 2 * g0 * comm(gamma[i], gamma[j]) for i in SPATIAL for j in SPATIAL]))

    for om_name, om in (("actual omega^(chi)", Fr.om), ("generic antisymmetric omega", rr_antisym_omega(random.Random(6000 + seed)))):
        tg = f"{tag}[{om_name}]"
        G = Gamma_spinor(om, +1)
        # ------------------------------------------------------------ the Lagrangian, two forms
        L_cov = sp.expand(N0 * ((iu * hbar * c / 2) * sum(lr(gam_chi[mu], mu, G, A) for mu in IDX) - m * c**2 * (chibar() * u)[0, 0]))
        L_adm = sp.expand((iu * hbar * c / 2) * (sum(tau[nu] * lr(g0, nu, G, A) for nu in IDX)
                                                 + N0 * sum(dx[i][nu] * lr(gam_chi_y[i], nu, G, A) for i in range(3) for nu in IDX))
                          - N0 * m * c**2 * (chibar() * u)[0, 0])
        L.check(f"{tg} Eq. (LagAfterRed) = Eq. (LagAfterADM) with spinors, Gamma and A", is_zero(L_cov - L_adm))
        # ------------------------------------------------------------ H from the Schroedinger form
        schr = sp.expand((iu * hbar * c / 2) * sum(tau[nu] * lr_plain(nu) for nu in IDX))   # (i hbar/2) chi^dag d<->_t chi
        H_def = sp.expand(schr - L_adm)
        eE = eps_E(Fr, dy, dx, G, A)
        t_eps = sp.expand(N0 * eE)
        t_shift = sp.expand((iu * hbar * c / 2) * sum(Nsh[mu] * lr_plain(mu) for mu in IDX))
        spin_bil = sp.expand(sum(n_up[mu] * om[mu][i][j] * chidag_M_chi(comm(gamma[i], gamma[j])) for mu in IDX for i in SPATIAL for j in SPATIAL))
        t_spin = sp.expand(-(iu * hbar * c / 8) * N0 * spin_bil)
        t_gauge = sp.expand(q * c * N0 * sum(n_up[mu] * A[mu] for mu in IDX) * chidag_M_chi(I4))
        H_claim = t_eps + t_shift + t_spin + t_gauge
        L.check(f"{tg} H := (i hbar/2) chi^dag d<->_t chi - L equals the printed relation (Sec. IV C) exactly", is_zero(H_def - H_claim))
        L.check(f"{tg} same from the covariant form of L", is_zero(sp.expand(schr - L_cov) - H_claim))
        # ------------------------------------------------------------ canonical route and absence of velocities
        sub = {}
        for a in IDX:
            for mu in IDX:
                sub[du[mu][a]] = fol["T1"][mu] * ut[a] + sum(dy[i][mu] * uy[i][a] for i in range(3))
                sub[dv[mu][a]] = fol["T1"][mu] * vt[a] + sum(dy[i][mu] * vy[i][a] for i in range(3))
        Ls = sp.expand(L_adm.xreplace(sub))
        Hs = sp.expand(H_claim.xreplace(sub))
        pi_u = [sp.diff(Ls, ut[a]) for a in IDX]
        pi_v = [sp.diff(Ls, vt[a]) for a in IDX]
        L.check(f"{tg} pi_chi = dL/d(d_t chi) = (i hbar/2) chi^dag = i hbar chibar gamma^0/2 (Sec. III A); pi_chi* = -(i hbar/2) chi",
                all(sp.expand(pi_u[a] / c - iu * hbar / 2 * v[a]) == 0 and sp.expand(pi_v[a] / c + iu * hbar / 2 * u[a]) == 0 for a in IDX))
        H_can = sp.expand(sum(pi_u[a] * ut[a] + pi_v[a] * vt[a] for a in IDX) - Ls)
        L.check(f"{tg} canonical H = pi d_t chi + d_t chi^* pi* - L equals the printed relation", is_zero(H_can - Hs))
        L.check(f"{tg} printed H contains no time derivative d_t chi, d_t chi^* (genuine Hamiltonian density)",
                all(sp.diff(Hs, ut[a]) == 0 and sp.diff(Hs, vt[a]) == 0 for a in IDX))
        # ------------------------------------------------------------ reality of each term (c-number spinors)
        L.check(f"{tg} each term real: N eps_E, shift, spin-rotation, gauge (and L)",
                all(is_real(t) for t in (t_eps, t_shift, t_spin, t_gauge, L_adm)))
        # ------------------------------------------------------------ equivalent alternative form
        cov_shift = sp.expand((iu * hbar * c / 2) * sum(Nsh[mu] * lr(g0, mu, G, A) for mu in IDX))
        tau_spin = sp.expand(-(iu * hbar * c / 8) * sum(tau[mu] * om[mu][i][j] * chidag_M_chi(comm(gamma[i], gamma[j])) for mu in IDX for i in SPATIAL for j in SPATIAL))
        tau_gauge = sp.expand(q * c * sum(tau[mu] * A[mu] for mu in IDX) * chidag_M_chi(I4))
        L.check(f"{tg} equivalent form: covariant shift term chibar gamma^0 D<->_mu with tau^mu (not N n^mu) in spin and gauge terms",
                is_zero(H_def - (t_eps + cov_shift + tau_spin + tau_gauge)))
        # ------------------------------------------------------------ controls
        L.control(f"{tg} factor 1/4 instead of 1/8 in the spin term", is_zero(H_def - (t_eps + t_shift + 2 * t_spin + t_gauge)))
        L.control(f"{tg} opposite sign of the spin term", is_zero(H_def - (t_eps + t_shift - t_spin + t_gauge)))
        L.control(f"{tg} shift term dropped", is_zero(H_def - (t_eps + t_spin + t_gauge)))
        L.control(f"{tg} covariant derivative in the shift term with N n^mu in spin and gauge terms", is_zero(H_def - (t_eps + cov_shift + t_spin + t_gauge)))
        L.control(f"{tg} tau^mu A_mu instead of N n^mu A_mu in the gauge term", is_zero(H_def - (t_eps + t_shift + t_spin + tau_gauge)))
        L.control(f"{tg} opposite sign of the gauge term", is_zero(H_def - (t_eps + t_shift + t_spin - t_gauge)))
        L.control(f"{tg} tau^mu instead of N n^mu in the spin term (plain shift derivative)", is_zero(H_def - (t_eps + t_shift + tau_spin + t_gauge)))
        L.control(f"{tg} Schroedinger form with the opposite sign, H = -(i hbar/2) chi^dag d<->_t chi - L", is_zero(sp.expand(-schr - L_adm) - H_claim))
        L.control(f"{tg} eps_E without the factor N", is_zero(H_def - (eE + t_shift + t_spin + t_gauge)))
L.finish()
