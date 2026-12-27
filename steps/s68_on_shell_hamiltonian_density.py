"""S68 -- H and the energy density of the evolution vector: the printed on-shell statement (Sec. IV C).

Printed: for an on-shell configuration and a dreibein that does not rotate in time, i.e. h^(y)_kl chiE^k_ihat d_t chiE^l_jhat symmetric in
(ihat, jhat),
  (a) H - q c tau^mu chi^dagger A_mu chi = (sqrt(-g)/N) n_mu tau_nu T^{mu nu}
                                          + d_i[ (i hbar c/8) h^(y)_jk N^(y)k chiE^i_ihat chiE^j_jhat chi^dagger [gamma^ihat, gamma^jhat] chi ];
  (b) the shift and spacetime-magnetic couplings together with -q c N^mu chi^dagger A_mu chi account for the shift-projected contribution
      (sqrt(-g)/N) n_mu N_nu T^{mu nu}.
Both are evaluated in y coordinates, with h^(y)_jk taken from the metric.  In (a) the divergence is the printed one; (b) holds under the same
conditions and up to the same divergence, not pointwise.
S65 derives the off-shell identity with the rotation-rate and field-equation remainders and tests it on more backgrounds.
Controls: a dreibein with an antisymmetric part of h_kl chiE^k_i d_t chiE^l_j and off-shell spinors must fail in (a), the omitted divergence in
(a) and in (b).
"""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _jets65 import *                                                      # noqa: F401,F403
from _jets65 import J, pieces, onshell_map, bg_adapted
from _jets53 import Ledger3, SPATIAL, hbar, c, q, iu, rr, rr_matrix, rr_sym

L = Ledger3("S68", "Printed on-shell relation between H and T^{mu nu}")


def printed_div(bg):
    """d_i[(i hbar c/8) h_jk N^k chiE^i_ihat chiE^j_jhat chi^dag [g^ihat, g^jhat] chi] by the product rule on the background jets."""
    gm, dg, chiE, dchiE, Nsh, dNsh = bg["V"].g0, bg["V"].dg, bg["chiE"], bg["dchiE"], bg["Nsh"], bg["dNsh"]
    u, v, du, dv = J.u, J.v, J.du, J.dv
    # in y coordinates h_jk = g_jk (spatial block)
    Nlo = [sum(gm[j, k] * Nsh[k] for k in SPATIAL) for j in IDX]
    dNlo = [[sum(dg[l][j, k] * Nsh[k] + gm[j, k] * dNsh[l][k] for k in SPATIAL) for j in IDX] for l in IDX]
    tot = 0
    for i in SPATIAL:
        M, dM = zeros(4), zeros(4)
        for a in SPATIAL:
            for b in SPATIAL:
                if a == b:
                    continue
                Cab = comm(gamma[a], gamma[b])
                fb = sum(Nlo[j] * chiE[j, b] for j in SPATIAL)
                dfb = sum(dNlo[i][j] * chiE[j, b] + Nlo[j] * dchiE[i][j, b] for j in SPATIAL)
                M += chiE[i, a] * fb * Cab
                dM += (dchiE[i][i, a] * fb + chiE[i, a] * dfb) * Cab
        tot += (dv[i].T * M * u + v.T * dM * u + v.T * M * du[i])[0, 0]
    return sp.expand(iu * hbar * c / 8 * tot)


def gen_adm(seed, mode):
    """Generic rational lapse, shift and triad jets in y coordinates; the time derivative of the triad F^i_khat depends on the mode."""
    rng = random.Random(6800 + seed)
    N0, dN = abs(rr(rng)) + 1, [rr(rng) for _ in IDX]
    S0, dS = Matrix([rr(rng) for _ in range(3)]), rr_matrix(rng, 3, 4)
    F0 = 2 * eye(3) + rr_matrix(rng, 3, 3) / 3
    dF = [rr_matrix(rng, 3, 3) for _ in IDX]
    if mode == "strain":
        dF[0] = F0 * rr_sym(rng, 3)                                        # F^-1 d_t F symmetric and non-zero
    elif mode == "diagonal":                                               # diagonal, time-dependent dreibein with shift
        F0 = sp.diag(*[rr(rng) for _ in range(3)])
        dF = [sp.diag(*[rr(rng) for _ in range(3)]) for _ in IDX]
    return N0, dN, S0, dS, F0, dF, Matrix([rr(rng) for _ in IDX])


BACKGROUNDS = (("pure strain", 1, "strain", True), ("diagonal", 2, "diagonal", True), ("rotating", 3, "generic", False))


def rate(bg):
    """R_ij = h_kl chiE^k_ihat d_0 chiE^l_jhat."""
    gm, chiE, dt = bg["V"].g0, bg["chiE"], bg["dchiE"][0]
    return Matrix(3, 3, lambda a, b: sp.expand(sum(gm[k, l] * chiE[k, a + 1] * dt[l, b + 1] for k in SPATIAL for l in SPATIAL)))


for tag, seed, mode, symmetric in BACKGROUNDS:
    bg = bg_adapted(tag, *gen_adm(seed, mode))
    invariants(L, bg)
    P = pieces(bg)
    R = rate(bg)
    L.check(f"[{tag}] background: h_kl chiE^k_i d_t chiE^l_j is " + ("symmetric but non-zero" if symmetric else "not symmetric"),
            (is_zero(R - R.T) and not is_zero(R)) if symmetric else not is_zero(R - R.T))
    sh = onshell_map(P["ELb"], P["ELr"])
    on = lambda z: sp.expand(sp.sympify(z).xreplace(sh))
    D = printed_div(bg)
    resA = P["H"] - P["gauge_tau"] - P["Ktau"] - D
    resB = P["shift"] + P["spin_n"] - q * c * P["NA"] * P["cdc"] - P["PN"] - D
    if symmetric:
        L.check(f"[{tag}] (a) H - q c tau.A chi^dag chi = (sqrt(-g)/N) n_mu tau_nu T^(mu nu) + printed divergence, on shell", on(resA) == 0)
        L.check(f"[{tag}] (b) shift + spin coupling - q c N.A chi^dag chi = (sqrt(-g)/N) n_mu N_nu T^(mu nu) + printed divergence, on shell", on(resB) == 0)
        L.control(f"[{tag}] (a) divergence omitted", on(resA + D) == 0)
        L.control(f"[{tag}] (a) divergence with the opposite sign", on(resA + 2 * D) == 0)
        L.control(f"[{tag}] (b) divergence omitted (pointwise equality)", on(resB + D) == 0)
        L.control(f"[{tag}] (a) off shell", sp.expand(resA) == 0)
    else:
        L.control(f"[{tag}] (a) with a rotating dreibein", on(resA) == 0)
        L.check(f"[{tag}] the remainder is the rotation-rate term -(i hbar c/8) R_ij chi^dag [g^i, g^j] chi", on(resA - P["Rrot"]) == 0)
L.finish()
