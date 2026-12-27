"""S53 -- Spin-connection content of the Eulerian energy density (Sec. IV C).

Starting point: Eq. (EnergyAfterRed),
    eps_E = chibar[ -(i hbar c/2) chiE^{i(y)}_ihat gamma^ihat Dfrak<->^{(y)}_i + m c^2 ] chi,
Claims (paragraph on the spin connection in Sec. IV C):
  (a) Gamma^(chi)_mu enters eps_E only via chiE^mu_khat chibar {gamma^khat, Gamma^(chi)_mu} chi;
  (b) chiE^mu_khat chiE^nu_jhat nabla_mu n_nu is symmetric in khat, jhat for every foliation n_mu = N d_mu(ct) (Levi-Civita);
      relation of the mixed components omega^(chi)_{mu 0 jhat} to nabla_mu n_nu (slot-J omega, chiE^nu_0 = n^nu);
  (c) {gamma^k, [gamma^0, gamma^j]} = -2 gamma^0 [gamma^k, gamma^j], and with (b) all mixed omega^(chi)_{mu 0 j} drop out of eps_E;
  (d) the remainder is the totally antisymmetric spatial combination ~ gamma^1 gamma^2 gamma^3; coefficient;
  (e) the remainder vanishes whenever chiE^{i(y)}_ihat is diagonal (tested with generic lapse, NON-zero shift, full x-dependence;
      counterexamples with non-diagonal triads).
Method: exact rational first-order jets (Route G: generic vierbein + time function with second derivatives in generic world
coordinates, boosted to Schwinger gauge through the rational boost matrix; Route A: Schwinger-gauge frame built directly from
lapse, shift and triad jets in adapted coordinates), symbolic spinors chi, chi^* and their first derivatives as independent
symbols. Every check is an exact zero after expand; controls are three-way (KILLED / SURVIVED / NOT DISCRIMINATING).
"""
import random
import types

from _jets53 import *            # noqa: F401,F403
from _jets53 import Ledger3, SEEDS_G, SPATIAL, eps3, hbar, c, m, q, iu, g0, g123

L = Ledger3("S53", "Spin-connection reduction in eps_E (Sec. IV C)")
Ad = Matrix(4, 4, lambda a, b: eta[a, b])


def mat_K(Fr, legs, nab):
    """K[k-1, j-1] = legs^mu_k legs^nu_j nab[mu, nu] for hatted spatial k, j."""
    return Matrix(3, 3, lambda k, j: sp.expand(sum(legs[mu, k + 1] * legs[nu, j + 1] * nab[mu, nu] for mu in IDX for nu in IDX)))


# =============================================================================== 0. invariants (asserted first)
print("--- 0. invariants of both constructions")
GJ = {}
for seed, En, N0 in SEEDS_G:
    rng = random.Random(2000 + seed)
    V = generic_vierbein_jet(seed)
    L.check(f"[G{seed}] e^T E = 1", is_zero(V.e0.T * V.E0 - eye(4)))
    fol = foliation_normal(V, En, N0, rng)
    n0, Dn = fol["n0"], fol["Dn"]
    dginv = dginv_of(V)
    L.check(f"[G{seed}] n_mu n^mu = 1 at the point, N = {N0}", is_zero((n0.T * V.ginv0 * n0)[0, 0] - 1))
    L.check(f"[G{seed}] d_mu (g^ab n_a n_b) = 0 (unit normal to first order; tests the d_mu N formula)",
            is_zero(Matrix([(n0.T * dginv[mu] * n0)[0, 0] + 2 * (Dn[mu, :] * V.ginv0 * n0)[0, 0] for mu in IDX])))
    L.check(f"[G{seed}] Frobenius n_[a d_b n_c] = 0 (hypersurface orthogonal)", is_zero(frobenius(n0, Dn)))
    L.check(f"[G{seed}] d_mu d_nu ct has no zero entries (S generic)", all(x != 0 for x in fol["S"]))
    Fr = FrameJet(V, n0, Dn)
    Tinv, _ = K_matrix(Fr.En, +1)
    T = Tinv.inv()
    L.check(f"[G{seed}] rational boost matrix M[I,J] = Lambda_J^I reproduces T_g0 gamma^I T_g0^-1 = Lambda_J^I gamma^J",
            is_zero_list([T * gamma[I] * Tinv - sum((Fr.M0[I, J] * gamma[J] for J in IDX), zeros(4)) for I in IDX]))
    L.check(f"[G{seed}] chiE eta chiE^T = g^{{mu nu}}", is_zero(Fr.chiE * eta * Fr.chiE.T - V.ginv0))
    L.check(f"[G{seed}] d(chiE eta chiE^T) = d g^{{mu nu}} (boost jet is Lorentz to first order)",
            is_zero_list([Fr.dchiE[mu] * eta * Fr.chiE.T + Fr.chiE * eta * Fr.dchiE[mu].T - dginv[mu] for mu in IDX]))
    L.check(f"[G{seed}] chiE^mu_0 = n^mu and d_mu chiE^nu_0 = d_mu n^nu (boost jet tied to the foliation jet)",
            is_zero(Fr.chiE[:, 0] - Fr.n_up) and is_zero_list([Fr.dchiE[mu][:, 0] - Fr.dn_up[mu] for mu in IDX]))
    L.check(f"[G{seed}] n_mu chiE^mu_J = delta^0_J and d_mu(n_nu chiE^nu_J) = 0 (Schwinger gauge to first order)",
            is_zero(n0.T * Fr.chiE - Matrix([[1, 0, 0, 0]])) and is_zero_list([Dn[mu, :] * Fr.chiE + n0.T * Fr.dchiE[mu] for mu in IDX]))
    L.check(f"[G{seed}] omega^(chi) antisymmetric", all(sp.expand(Fr.om[a][I][J] + Fr.om[a][J][I]) == 0 for a in IDX for I in IDX for J in IDX))
    L.check(f"[G{seed}] nabla_mu gamma_chi^nu = 0 for all mu, nu (slot-J omega, Gamma = +omega[g,g]/8)", is_zero(nabla_gamma_residual(Fr)))
    L.control(f"[G{seed}] nabla_mu gamma_chi^nu = 0 with the alternative slot-I omega", is_zero(nabla_gamma_residual(Fr, Fr.om_I)))
    GJ[seed] = (V, fol, Fr, rng)

AJ = {}
for seed in (1, 2):
    for kind in ("diagonal", "generic"):
        Fa = random_adm_jet(seed, kind)
        tag = f"[A{seed}-{kind}]"
        L.check(f"{tag} e^T E = 1", is_zero(Fa.V.e0.T * Fa.V.E0 - eye(4)))
        L.check(f"{tag} chiE^mu_0 = g^{{mu nu}} n_nu with n_mu = N delta^0_mu (normal of t = const)", is_zero(Fa.n_up - Fa.chiE[:, 0]))
        L.check(f"{tag} lapse (g^00)^(-1/2) = N = {Fa.N0} != 1", is_zero(Fa.ginv[0, 0] - 1 / Fa.N0**2) and Fa.N0 != 1)
        tau = Matrix([1, 0, 0, 0])
        L.check(f"{tag} shift N^mu = tau^mu - N n^mu = (0, N^i) with N^i = {list(Fa.S0)} all non-zero",
                is_zero(tau - Fa.N0 * Fa.n_up - Matrix([0, *Fa.S0])) and all(x != 0 for x in Fa.S0))
        L.check(f"{tag} omega antisymmetric", all(sp.expand(Fa.om[a][I][J] + Fa.om[a][J][I]) == 0 for a in IDX for I in IDX for J in IDX))
        L.check(f"{tag} nabla_mu gamma_chi^nu = 0 for all mu, nu", is_zero(nabla_gamma_residual(Fa)))
        if kind == "diagonal":
            L.check(f"{tag} h^(y)_ij = g_ij diagonal, g_0i != 0 (4-metric NOT diagonal), d_t F != 0",
                    all(Fa.g[i, j] == 0 for i in SPATIAL for j in SPATIAL if i != j) and all(Fa.g[0, i] != 0 for i in SPATIAL)
                    and any(x != 0 for x in Fa.dchiE[0][1:, 1:]))
        AJ[(seed, kind)] = Fa

# =============================================================================== (a) where Gamma^(chi) enters eps_E
print("--- (a) Gamma^(chi)_mu enters eps_E only via chiE^mu_k chibar{gamma^k, Gamma_mu} chi")
for seed, (V, fol, Fr, rng) in GJ.items():
    Jco, Jvec, dy, tau, dx = foliation_coords(rng, fol["T1"])
    A = Matrix([rr(rng) for _ in IDX])
    G = Gamma_spinor(Fr.om, +1)
    Gz = [zeros(4)] * 4
    Ey = chiE_y(Fr, dy)
    L.check(f"[G{seed}] chiE^{{i(y)}}_ihat d_i x^nu = chiE^nu_ihat (needs n_mu chiE^mu_ihat = 0)",
            is_zero_list([sum((Ey[i, a] * dx[i] for i in range(3)), zeros(4, 1)) - Fr.chiE[:, a] for a in SPATIAL]))
    Ey_unb = Matrix(3, 4, lambda i, J: sum(V.E0[mu, J] * dy[i][mu] for mu in IDX))
    L.control(f"[G{seed}] same projection with the unboosted E^mu_ihat (n_mu E^mu_ihat != 0)",
              is_zero_list([sum((Ey_unb[i, a] * dx[i] for i in range(3)), zeros(4, 1)) - V.E0[:, a] for a in SPATIAL]))
    eG = eps_E(Fr, dy, dx, G, A)
    e0A = eps_E(Fr, dy, dx, Gz, A)
    e00 = eps_E(Fr, dy, dx, Gz, zeros(4, 1))
    acomm_term = sp.expand(-(iu * hbar * c / 2) * (chibar() * full_kernel(Fr, Fr.om) * u)[0, 0])
    L.check(f"[G{seed}] eps_E(Gamma) - eps_E(0) = -(i hbar c/2) chiE^mu_k chibar{{gamma^k, Gamma^(chi)_mu}} chi",
            is_zero(eG - e0A - acomm_term))
    comm_term = 0
    for mu in IDX:
        comm_term += sum(Fr.chiE[mu, k] * (chibar() * comm(gamma[k], G[mu]) * u)[0, 0] for k in SPATIAL)
    L.control(f"[G{seed}] same with the commutator chibar[gamma^k, Gamma_mu]chi (wrong-sign D chibar)",
              is_zero(eG - e0A - sp.expand(-(iu * hbar * c / 2) * comm_term)))
    gauge = sp.expand(q * c * sum(Fr.chiE[mu, k] * A[mu] * (chibar() * gamma[k] * u)[0, 0] for mu in IDX for k in SPATIAL))
    L.check(f"[G{seed}] gauge part: eps_E(A) - eps_E(A=0) = q c chiE^mu_k A_mu chibar gamma^k chi (Gamma = 0)", is_zero(e0A - e00 - gauge))

# =============================================================================== (b) symmetry of chiE chiE nabla n; mixed omega
print("--- (b) chiE^mu_k chiE^nu_j nabla_mu n_nu symmetric; omega^(chi)_{mu 0 j} = -chiE^nu_j nabla_mu n_nu")
for seed, (V, fol, Fr, rng) in GJ.items():
    K = mat_K(Fr, Fr.chiE, Fr.nabla_n)
    L.check(f"[G{seed}] K_kj = chiE^mu_k chiE^nu_j nabla_mu n_nu symmetric", is_zero(K - K.T))
    L.check(f"[G{seed}] K is not degenerate (all 9 entries non-zero)", all(x != 0 for x in K))
    rel0j = Matrix(4, 3, lambda mu, j: sp.expand(Fr.om[mu][0][j + 1] + sum(Fr.chiE[nu, j + 1] * Fr.nabla_n[mu, nu] for nu in IDX)))
    relj0 = Matrix(4, 3, lambda mu, j: sp.expand(Fr.om[mu][j + 1][0] - sum(Fr.chiE[nu, j + 1] * Fr.nabla_n[mu, nu] for nu in IDX)))
    L.check(f"[G{seed}] omega^(chi)_{{mu 0 j}} = -chiE^nu_j nabla_mu n_nu for all mu, j", is_zero(rel0j))
    L.check(f"[G{seed}] omega^(chi)_{{mu j 0}} = +chiE^nu_j nabla_mu n_nu for all mu, j", is_zero(relj0))
    P = Matrix(3, 3, lambda k, j: sp.expand(sum(Fr.chiE[mu, k + 1] * Fr.om[mu][0][j + 1] for mu in IDX)))
    L.check(f"[G{seed}] chiE^mu_k omega^(chi)_{{mu 0 j}} = -K_kj (symmetric)", is_zero(P + K) and is_zero(P - P.T))
    acc = Matrix(3, 1, lambda j, _: sp.expand(sum(Fr.n_up[mu] * Fr.om[mu][0][j + 1] for mu in IDX)
                                              - sum(Fr.chiE[nu, j + 1] * fol["dN"][nu] for nu in IDX) / fol["N0"]))
    L.check(f"[G{seed}] n^mu omega^(chi)_{{mu 0 j}} = chiE^nu_j d_nu ln N (Eulerian acceleration a_nu = -h_nu^mu d_mu ln N)", is_zero(acc))
    # controls
    rel0j_I = Matrix(4, 3, lambda mu, j: sp.expand(Fr.om_I[mu][0][j + 1] + sum(Fr.chiE[nu, j + 1] * Fr.nabla_n[mu, nu] for nu in IDX)))
    L.control(f"[G{seed}] omega_{{mu0j}} = -chiE_j nabla_mu n with the slot-I omega", is_zero(rel0j_I))
    P_I = Matrix(3, 3, lambda k, j: sp.expand(sum(Fr.chiE[mu, k + 1] * Fr.om_I[mu][0][j + 1] for mu in IDX)))
    L.control(f"[G{seed}] symmetry of chiE^mu_k omega_{{mu0j}} with the slot-I omega", is_zero(P_I - P_I.T), "NOT DISCRIMINATING")
    rel_partial = Matrix(4, 3, lambda mu, j: sp.expand(Fr.om[mu][0][j + 1] + sum(Fr.chiE[nu, j + 1] * fol["Dn"][mu, nu] for nu in IDX)))
    L.control(f"[G{seed}] omega_{{mu0j}} = -chiE_j d_mu n (partial instead of nabla)", is_zero(rel_partial))
    Kp = mat_K(Fr, Fr.chiE, fol["Dn"])
    L.control(f"[G{seed}] symmetry with d_mu n_nu instead of nabla_mu n_nu (Christoffel term symmetric in mu nu)",
              is_zero(Kp - Kp.T), "NOT DISCRIMINATING")
    Ku = mat_K(Fr, V.E0, Fr.nabla_n)
    L.control(f"[G{seed}] symmetry with the unboosted legs E^mu_k E^nu_j (n_nu E^nu_j != 0, d_mu N term survives)", is_zero(Ku - Ku.T))
    rngT = random.Random(3000 + seed)
    Ktor = [[[0] * 4 for _ in IDX] for _ in IDX]
    for lam in IDX:
        for a in IDX:
            for b in range(a + 1, 4):
                x = rr(rngT)
                Ktor[lam][a][b], Ktor[lam][b][a] = x, -x
    nab_T = Matrix(4, 4, lambda a, b: sp.expand(Fr.nabla_n[a, b] - sum(Ktor[l][a][b] * fol["n0"][l] for l in IDX)))
    KT = mat_K(Fr, Fr.chiE, nab_T)
    L.control(f"[G{seed}] symmetry with a torsionful connection Gamma + K^l_[mu nu]", is_zero(KT - KT.T))
    # non-hypersurface-orthogonal unit covector u
    nh = non_ho_normal(V, Fr.En, random.Random(4000 + seed))
    L.check(f"[G{seed}/u] control frame: u unit to first order but Frobenius u_[a d_b u_c] != 0",
            is_zero(Matrix([(nh['n0'].T * dginv_of(V)[mu] * nh['n0'])[0, 0] + 2 * (nh['Dn'][mu, :] * V.ginv0 * nh['n0'])[0, 0] for mu in IDX]))
            and not is_zero(frobenius(nh["n0"], nh["Dn"])))
    Fu = FrameJet(V, nh["n0"], nh["Dn"])
    L.check(f"[G{seed}/u] nabla gamma_chi = 0 also for the u-adapted frame", is_zero(nabla_gamma_residual(Fu)))
    rel_u = Matrix(4, 3, lambda mu, j: sp.expand(Fu.om[mu][0][j + 1] + sum(Fu.chiE[nu, j + 1] * Fu.nabla_n[mu, nu] for nu in IDX)))
    L.check(f"[G{seed}/u] omega_{{mu0j}} = -chiE_j nabla_mu u holds for ANY unit u with chiE_0 = u (frame identity)", is_zero(rel_u))
    KU = mat_K(Fu, Fu.chiE, Fu.nabla_n)
    L.control(f"[G{seed}/u] symmetry of chiE chiE nabla u for non-hypersurface-orthogonal u", is_zero(KU - KU.T))
    GJ[seed] = (V, fol, Fr, rng, Fu)

# =============================================================================== (c) Clifford identity; mixed components drop out
print("--- (c) {g^k,[g^0,g^j]} = -2 g^0 [g^k,g^j]; mixed omega^(chi)_{mu0j} drop out")
L.check("{gamma^k, [gamma^0, gamma^j]} = -2 gamma^0 [gamma^k, gamma^j] for all k, j = 1..3",
        is_zero_list([acomm(gamma[k], comm(gamma[0], gamma[j])) + 2 * gamma[0] * comm(gamma[k], gamma[j]) for k in SPATIAL for j in SPATIAL]))
L.control("same identity with +2 gamma^0 [gamma^k, gamma^j]",
          is_zero_list([acomm(gamma[k], comm(gamma[0], gamma[j])) - 2 * gamma[0] * comm(gamma[k], gamma[j]) for k in SPATIAL for j in SPATIAL]))
for seed, (V, fol, Fr, rng, Fu) in GJ.items():
    L.check(f"[G{seed}] mixed part chiE^mu_k {{gamma^k, Gamma^mix_mu}} = 0 (foliation)", is_zero(mixed_part_kernel(Fr, Fr.om)))
    Pu = Matrix(3, 3, lambda k, j: sp.expand(sum(Fu.chiE[mu, k + 1] * Fu.om[mu][0][j + 1] for mu in IDX)))
    pred = -Rational(1, 2) * g0 * sum((Pu[k - 1, j - 1] * comm(gamma[k], gamma[j]) for k in SPATIAL for j in SPATIAL), zeros(4))
    L.check(f"[G{seed}/u] mixed part = -(1/2) gamma^0 (chiE^mu_k omega_{{mu0j}}) [gamma^k, gamma^j] (non-symmetric P, non-trivial)",
            is_zero(mixed_part_kernel(Fu, Fu.om) - pred))
    L.control(f"[G{seed}/u] mixed part vanishes for non-hypersurface-orthogonal u", is_zero(mixed_part_kernel(Fu, Fu.om)))
    L.control(f"[G{seed}] mixed part vanishes with the slot-I omega", is_zero(mixed_part_kernel(Fr, Fr.om_I)), "NOT DISCRIMINATING")

# =============================================================================== (d) the remainder
print("--- (d) {g^k,[g^i,g^j]} = 4 eps^{kij} g^1 g^2 g^3; remainder of eps_E")
L.check("{gamma^k, [gamma^i, gamma^j]} = 4 eps^{kij} gamma^1 gamma^2 gamma^3 for all 27 (k, i, j), eps^{123} = +1",
        is_zero_list([acomm(gamma[k], comm(gamma[i], gamma[j])) - 4 * eps3(k, i, j) * g123 for k in SPATIAL for i in SPATIAL for j in SPATIAL]))
L.control("same with 2 eps^{kij} gamma^1 gamma^2 gamma^3",
          is_zero_list([acomm(gamma[k], comm(gamma[i], gamma[j])) - 2 * eps3(k, i, j) * g123 for k in SPATIAL for i in SPATIAL for j in SPATIAL]))
L.check("gamma^0 gamma^1 gamma^2 gamma^3 = -i gamma^5 (gamma^5 = i g^0 g^1 g^2 g^3, Hermitian)", is_zero(g0 * g123 + iu * gamma5) and is_zero(dagger(gamma5) - gamma5))
for seed, (V, fol, Fr, rng, Fu) in GJ.items():
    eA = epsA(Fr, Fr.om)
    eC = epsC_lie(Fr)
    L.check(f"[G{seed}] eps^{{kij}} A_kij != 0 here (A_kij = chiE^mu_k omega^(chi)_{{mu ij}}), so the remainder is generic: {eA}", eA != 0)
    L.check(f"[G{seed}] second route: eps^{{kij}} A_kij = (1/2) eps^{{kij}} g(e_i, [e_k, e_j]) (Lie bracket, no Christoffel)", is_zero(eA - eC / 2))
    L.check(f"[G{seed}] spatial part chiE^mu_k {{gamma^k, Gamma^sp_mu}} = (1/2) eps^{{kij}} A_kij gamma^1 gamma^2 gamma^3",
            is_zero(spatial_part_kernel(Fr, Fr.om) - eA / 2 * g123))
    Rem = (-(iu * hbar * c / 2) * g0 * full_kernel(Fr, Fr.om)).applyfunc(sp.expand)     # eps_E contains chi^dagger Rem chi
    pred = -(hbar * c / 4) * eA * gamma5
    L.check(f"[G{seed}] full Gamma-term of eps_E = -(i hbar c/4) eps^{{kij}} A_kij chibar g^1g^2g^3 chi = -(hbar c/4) eps^{{kij}} A_kij chi^dag g^5 chi",
            is_zero(Rem - pred) and is_zero(Rem - (-(iu * hbar * c / 4) * eA * g0 * g123)))
    L.check(f"[G{seed}] remainder kernel Hermitian (real bilinear)", is_zero(dagger(Rem) - Rem))
    Rem4 = (-(iu * hbar * c / 2) * g0 * full_kernel(Fr, Fr.om, factor=Rational(1, 4))).applyfunc(sp.expand)
    L.control(f"[G{seed}] remainder with Gamma = omega[g,g]/4", is_zero(Rem4 - pred))
    L.control(f"[G{seed}] remainder with +(hbar c/4)", is_zero(Rem - (hbar * c / 4) * eA * gamma5))
    RemU = (-(iu * hbar * c / 2) * g0 * full_kernel(Fu, Fu.om)).applyfunc(sp.expand)
    L.control(f"[G{seed}/u] remainder formula for the non-hypersurface-orthogonal frame (mixed part survives)",
              is_zero(RemU - (-(hbar * c / 4) * epsA(Fu, Fu.om) * gamma5)))
    eA_I = epsA(Fr, Fr.om_I)
    L.control(f"[G{seed}] Lie-bracket route with the slot-I omega", is_zero(eA_I - eC / 2))
    RemI = (-(iu * hbar * c / 2) * g0 * full_kernel(Fr, Fr.om_I)).applyfunc(sp.expand)
    L.control(f"[G{seed}] remainder formula with slot-I omega on both sides", is_zero(RemI - (-(hbar * c / 4) * eA_I * gamma5)), "NOT DISCRIMINATING")

# =============================================================================== (e) diagonal triad
print("--- (e) remainder for a diagonal triad chiE^{i(y)}_ihat (generic lapse, non-zero shift, full x-dependence)")
for seed in (1, 2):
    Fa = AJ[(seed, "diagonal")]
    tag = f"[A{seed}-diagonal]"
    eA = epsA(Fa, Fa.om)
    L.check(f"{tag} eps^{{kij}} A_kij = 0", eA == 0)
    L.check(f"{tag} Lie-bracket route: eps^{{kij}} g(e_i,[e_k,e_j]) = 0", epsC_lie(Fa) == 0)
    L.check(f"{tag} coframe helicity eps^{{pmn}} theta^a_p d_m theta^a_n = 0",
            coframe_helicity(Fa.F0, [Fa.dchiE[mm][1:, 1:] for mm in SPATIAL]) == 0)
    L.check(f"{tag} mixed part = 0 and spatial part = 0 separately", is_zero(mixed_part_kernel(Fa, Fa.om)) and is_zero(spatial_part_kernel(Fa, Fa.om)))
    L.check(f"{tag} whole chiE^mu_k {{gamma^k, Gamma^(chi)_mu}} = 0 (eps_E reduces to partial derivatives + gauge term)",
            is_zero(full_kernel(Fa, Fa.om)))
    L.check(f"{tag} not vacuous: omega^(chi) has non-zero spatial components A_kij", any(x != 0 for x in frame_A(Fa, Fa.om).values()))
for seed in (1, 2):
    for kind in ("generic", "diag_point", "diag_slice", "permuted"):
        Fa = AJ.get((seed, kind)) or random_adm_jet(seed, kind)
        tag = f"[A{seed}-{kind}]"
        eA = epsA(Fa, Fa.om)
        eC = epsC_lie(Fa)
        H = coframe_helicity(Fa.F0, [Fa.dchiE[mm][1:, 1:] for mm in SPATIAL])
        L.check(f"{tag} three routes agree: eps A = (1/2) eps C(Lie) = -det(F) * coframe helicity",
                is_zero(eA - eC / 2) and is_zero(eA + Fa.F0.det() * H))
        if kind == "permuted":
            L.check(f"{tag} permuted diagonal triad: eps A = 0", eA == 0)
        elif kind == "diag_slice":
            L.check(f"{tag} diagonal on Sigma_t, off-diagonal d_t F (= {Fa.dchiE[0][1, 2]} != 0): eps A = 0",
                    eA == 0 and Fa.dchiE[0][1, 2] != 0)
        else:
            L.check(f"{tag} counterexample: eps A = {eA} != 0, remainder -(hbar c/4)(eps A) chi^dag g^5 chi survives", eA != 0)
            Rem = (-(iu * hbar * c / 2) * g0 * full_kernel(Fa, Fa.om)).applyfunc(sp.expand)
            L.check(f"{tag} its remainder kernel = -(hbar c/4) eps A gamma^5 (mixed part still zero)", is_zero(Rem + (hbar * c / 4) * eA * gamma5))
    # lapse, shift and time derivatives do not enter eps A
    Fa = AJ[(seed, "generic")]
    Fb = random_adm_jet(seed, "generic", tamper="background")
    L.check(f"[A{seed}] same triad + spatial triad derivatives, different lapse/shift/d_t data: eps A unchanged",
            is_zero(epsA(Fa, Fa.om) - epsA(Fb, Fb.om)) and Fa.N0 != Fb.N0)
    nA = [sp.expand(sum(Fa.n_up[mu] * Fa.om[mu][1][2] for mu in IDX)), sp.expand(sum(Fb.n_up[mu] * Fb.om[mu][1][2] for mu in IDX))]
    L.check(f"[A{seed}] (not vacuous) the background change does change n^mu omega_{{mu 12}}: {nA[0]} vs {nA[1]}", nA[0] != nA[1])

# flat Minkowski, constant-time foliation, helically rotated triad (closed form, symbolic)
X = sp.symbols("x0:4", real=True)
s = sp.Function("s")(X[3])
cph, sph = (1 - s**2) / (1 + s**2), 2 * s / (1 + s**2)          # rational parametrisation of cos(phi), sin(phi), phi = 2 atan(s)
phip = 2 * sp.diff(s, X[3]) / (1 + s**2)                        # d phi / dz
Eh = Matrix([[1, 0, 0, 0], [0, cph, -sph, 0], [0, sph, cph, 0], [0, 0, 0, 1]])   # columns: chiE_0, chiE_1, chiE_2, chiE_3
ratz = lambda z: sp.expand(sp.numer(sp.together(z))) == 0
L.check("[flat-helix] chiE eta chiE^T = eta (flat, orthonormal frame, chiE_0 = n = d_0)", all(ratz(x) for x in (Eh * eta * Eh.T - eta)))
Gh = christoffel(eta, eta, X)
omh = spin_connection_paper(Eh, eta, Gh, X)
Frh = types.SimpleNamespace(chiE=Eh)
eAh = sum(eps3(k, i, j) * sum(Eh[mu, k] * omh[mu][i][j] for mu in IDX) for k in SPATIAL for i in SPATIAL for j in SPATIAL)
L.check("[flat-helix] eps^{kij} A_kij = 2 phi'(z) for e_1 = cos(phi) d_x + sin(phi) d_y, e_2 = -sin(phi) d_x + cos(phi) d_y, e_3 = d_z",
        ratz(eAh - 2 * phip))
Remh = -(iu * hbar * c / 2) * g0 * full_kernel(Frh, omh)
L.check("[flat-helix] remainder = -(hbar c/2) phi'(z) chi^dag gamma^5 chi in flat space (pure frame artefact)",
        all(ratz(x) for x in (Remh + (hbar * c / 2) * phip * gamma5)))
L.finish()
