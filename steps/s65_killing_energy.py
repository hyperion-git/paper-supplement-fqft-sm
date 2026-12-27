"""S65 -- Coordinate-time Hamiltonian density as the charge density of the evolution vector (Sec. IV C).

Question: does  H = (sqrt(-g)/N) n_mu tau_nu T^{mu nu} + (gauge term) + (spatial divergence)  hold,
as eps_E = (sqrt(-g)/N) n_mu n_nu T^{mu nu} belongs to n?  Here H is defined by L = (i hbar/2) chi^dag d<->_t chi - H,
T^{mu nu} is the symmetric tensor of Sec. IV C, tau^mu = N n^mu + N^mu.

Result (see _jets65 for the objects):
  H = K_tau + q c tau^mu A_mu chi^dag chi + (i hbar c/4) d_rho(calS^{rho mu nu} N_mu d_nu ct) + R_rot + EOM      (exact, off shell)
  K_tau = (sqrt(-g)/N) n_mu tau_nu T^{mu nu},  calS^{rho mu nu} = N chibar g_chi^{[rho} g_chi^mu g_chi^{nu]} chi = sqrt(-g) psibar g^{[rho mu nu]} psi,
  R_rot = -(i hbar c/8) g_{mu nu} chiE^mu_ihat (Lie_tau chiE_jhat)^nu chi^dag [g^ihat, g^jhat] chi,
  EOM   = -(1/4) N_mu d_nu ct [chibar sig^{mu nu} EL_chibar - EL_chi sig^{mu nu} chi]  (vanishes on shell).
So this form holds on shell iff the dreibein is Lie dragged along tau up to a symmetric strain (R_rot = 0); tau need not
be Killing.  Pieces: canonical vs symmetric tensor differ by the antisymmetric part A^{mu nu}, which n n kills and which, contracted
with N_mu d_nu ct, is the divergence of the totally antisymmetric spin tensor plus a spin--shift-vorticity term; the latter and the
spin-connection term of H combine into R_rot.

Blocks:
  (a) Route A (ADM-adapted coordinates (ct, y), generic lapse/shift/triad jets, gauge field): A1, A2 generic triad rotating along tau;
      A3 diagonal on the slice, rotating only through d_t F; A4 Lie dragged (d_t F = 0) with time-dependent lapse and shift (tau not
      Killing); A5 pure strain d_t F = F Sym.  Fitted coefficients, literal-ring EL cross-check (A1), on-shell route.
  (b) decomposition K_tau = N eps_E + P_N; P_N vs printed shift + spin; residual rotations R(x) (static along tau / not).
Split for run time: S65b = the same identity in generic (non-adapted) world coordinates + psi-side seam of the tensor;
S65c = (c) rotating frame in flat spacetime incl. int H = E - Omega.J and the factor of S, (d) Kerr.
Exact zero tests (expand), no floats, no simplify as zero test, no nsimplify.  Controls three-way.
"""
import os
import random
import sys
import time

T_START = time.time()
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets65 import *                                   # noqa: E402,F401,F403
from _jets65 import (Ledger3, SPATIAL, hbar, c, m, q, iu, g0, J, X, NS, J1, FS, SIG, fit, pieces, invariants, suite,  # noqa: E402
                     onshell_map, unit, bg_adapted)
import _el60 as E60                                     # noqa: E402

L3 = Ledger3("S65", "H = (sqrt(-g)/N) n_mu tau_nu T^{mu nu} + q c tau.A chi^dag chi + Div + R_rot + EL terms (Sec. IV C)")
u, v, du, dv = J.u, J.v, J.du, J.dv
rr, rr_matrix, rr_sym = J.rr, J.rr_matrix, J.rr_sym


def elapsed():
    return f"{time.time() - T_START:.0f}s"


# ============================================================================ (a) Route A backgrounds
def gen_adm(seed, mode):
    rng = random.Random(6500 + seed)
    N0 = abs(rr(rng)) + 1
    dN = [rr(rng) for _ in IDX]
    S0 = Matrix([rr(rng) for _ in range(3)])
    dS = rr_matrix(rng, 3, 4)
    if mode == "diag_slice":
        F0 = sp.diag(*[rr(rng) for _ in range(3)])
        dF = [rr_matrix(rng, 3, 3)] + [sp.diag(*[rr(rng) for _ in range(3)]) for _ in range(3)]
    else:
        F0 = 2 * eye(3) + rr_matrix(rng, 3, 3) / 3
        dF = [rr_matrix(rng, 3, 3) for _ in IDX]
    if mode == "dragged":
        dF[0] = zeros(3)
    elif mode == "strain":
        dF[0] = F0 * rr_sym(rng, 3)
    A = Matrix([rr(rng) for _ in IDX])
    assert F0.det() != 0
    return N0, dN, S0, dS, F0, dF, A


ROUTE_A = [("A1 generic", 1, "generic", False), ("A2 generic", 2, "generic", False), ("A3 diag on slice, d_t F off-diagonal", 3, "diag_slice", False),
           ("A4 Lie dragged d_t F = 0, d_t g != 0", 4, "dragged", True), ("A5 pure strain d_t F = F Sym", 5, "strain", True)]
print("  --- (a) Route A: ADM-adapted coordinates, generic jets")
BG, PC = {}, {}
for name, seed, mode, Rz in ROUTE_A:
    bg = bg_adapted(f"[{name}]", *gen_adm(seed, mode))
    invariants(L3, bg)
    if mode in ("dragged", "strain"):
        L3.check(f"[{name}] tau = d_0 is not a Killing vector here: d_0 g_{{mu nu}} != 0 (time-dependent lapse/shift{'/triad' if mode == 'strain' else ''})",
                 nz(bg["V"].dg[0]))
    if mode == "strain":
        L3.check(f"[{name}] d_0 F != 0 but F^-1 d_0 F symmetric", nz(bg["dchiE"][0]))
    PC[name] = suite(L3, bg, R_zero=Rz, omega_controls=(seed == 1))
    BG[name] = bg
    print(f"  ... {name} done ({elapsed()})")

# ---------------------------------------------------------------------------- literal Euler operator (sparse ring) on A1
bg = BG["A1 generic"]
P = PC["A1 generic"]
Ujet = E60.SpinorJet("chi", val=u, d=du)
Vjet = E60.SpinorJet("chis", val=v, d=dv)
JRv = E60.JetRing([Ujet, Vjet])
rngD = random.Random(6590)
dG = [[E60.rand_spin_matrix(rngD) for _ in IDX] for _ in IDX]          # d_nu Gamma_mu: arbitrary, must drop out
dA = rr_matrix(rngD, 4, 4)
prefR = JRv.scalar(bg["N0"], bg["dN"])
gamR = E60.rgammas(JRv, JRv.matrix(bg["chiE"], bg["dchiE"]))
GR = [JRv.matrix(P["G"][mu], [dG[mu][nu] for nu in IDX]) for mu in IDX]
AR = [JRv.scalar(bg["A"][mu], [dA[mu, nu] for nu in IDX]) for mu in IDX]
vG, dvG = JRv.field(Vjet)
uG, duG = JRv.field(Ujet)
g0R = JRv.const(g0)
Wv = [sum((vG[b_] * g0R[b_][a_] for b_ in IDX), JRv.R.zero) for a_ in IDX]
dWv = [[sum((dvG[mu][b_] * g0R[b_][a_] for b_ in IDX), JRv.R.zero) for a_ in IDX] for mu in IDX]
Lv = E60.lag_ring(JRv, Wv, dWv, uG, duG, prefR, gamR, GR, AR)
ELv = E60.euler_lagrange(JRv, Lv, Vjet)
ELu = E60.euler_lagrange(JRv, Lv, Ujet)
L3.check("[A1] seam: ring Lagrangian at the point = L of the pieces", is_zero(JRv.expr(JRv.at0(Lv)) - P["L"]))
L3.check("[A1] literal EL from the sparse-ring Euler operator (X-dependent background, 2nd-order field jets) = hand EL of _jets65: "
         "gamma^0 EL_(chi^*) = EL_chibar, EL_chi^T = EL_chi", is_zero(g0 * ELv - P["ELb"]) and is_zero(ELu - P["ELr"].T))
print(f"  ... ring EL check done ({elapsed()})")

# ============================================================================ (b) residual local rotations on A1
print("  --- (b) residual local spatial rotations of the dreibein")


def quat_U(qv):
    """Spinor rotation U = q0 + q1 g2 g3 + q2 g3 g1 + q3 g1 g2 (unitary for a real unit quaternion)."""
    return qv[0] * I4 + qv[1] * gamma[2] * gamma[3] + qv[2] * gamma[3] * gamma[1] + qv[3] * gamma[1] * gamma[2]


def rotate_bg(bg, q0, dq, tag):
    U0 = quat_U(q0)
    dU = [quat_U(dq[l]) for l in IDX]
    Ui0 = quat_U([q0[0], -q0[1], -q0[2], -q0[3]])
    dUi = [-(Ui0 * dU[l] * Ui0) for l in IDX]
    Lam = Matrix(4, 4, lambda a, b: X((Ui0 * gamma[a] * U0 * eta[b, b] * gamma[b]).trace() / 4))          # U^-1 g^J U = Lam[J,K] g^K
    dLam = [Matrix(4, 4, lambda a, b: X(((dUi[l] * gamma[a] * U0 + Ui0 * gamma[a] * dU[l]) * eta[b, b] * gamma[b]).trace() / 4)) for l in IDX]
    chiE2 = (bg["chiE"] * Lam).applyfunc(X)
    dchiE2 = [(bg["dchiE"][l] * Lam + bg["chiE"] * dLam[l]).applyfunc(X) for l in IDX]
    V2 = VierbeinJet(chiE2, dchiE2)
    bg2 = dict(bg)
    bg2.update(tag=tag, chiE=chiE2, dchiE=dchiE2, V=V2, om=V2.om)
    sub = {}
    for a in IDX:
        sub[u[a]] = (U0 * u)[a]
        sub[v[a]] = (U0.conjugate() * v)[a]
        for l in IDX:
            sub[du[l][a]] = (dU[l] * u + U0 * du[l])[a]
            sub[dv[l][a]] = (dU[l].conjugate() * v + U0.conjugate() * dv[l])[a]
    ok = (is_zero(U0 * Ui0 - I4) and all(is_zero(dU[l] * Ui0 + U0 * quat_U([dq[l][0], -dq[l][1], -dq[l][2], -dq[l][3]])) for l in IDX)
          and is_zero(Lam * eta * Lam.T - eta) and Lam[0, 0] == 1 and is_zero(Lam[0, 1:]) and is_zero(Lam[1:, 0])
          and all(is_zero(dLam[l] * eta * Lam.T + Lam * eta * dLam[l].T) for l in IDX)
          and is_zero(V2.g0 - bg["V"].g0) and all(is_zero(V2.dg[l] - bg["V"].dg[l]) for l in IDX))
    return bg2, sub, ok


q0 = [Rational(1, 5), Rational(2, 5), Rational(2, 5), Rational(4, 5)]
rngQ = random.Random(6600)


def perp(w):
    s_ = sum(w[i] * q0[i] for i in IDX)
    return [X(w[i] - s_ * q0[i]) for i in IDX]


dq_static = [[0, 0, 0, 0]] + [perp([rr(rngQ) for _ in IDX]) for _ in range(3)]
dq_moving = [perp([rr(rngQ) for _ in IDX]) for _ in IDX]
PA = PC["A1 generic"]
for case, dq in (("static along tau (d_0 R = 0, R(y) varies in space)", dq_static), ("varying along tau (d_0 R != 0)", dq_moving)):
    bg2, sub, okr = rotate_bg(BG["A1 generic"], q0, dq, f"[A1 rotated, {case}]")
    tg = f"[A1 rotated, {case}]"
    L3.check(f"{tg} U unitary rotation lift: U U^-1 = 1 (jet), Lam in SO(3) (jet), chiE' = chiE Lam has the same metric jets", okr)
    L3.check(f"{tg} new frame is again Schwinger gauge with nabla gamma_chi' = 0 (omega' recomputed from chiE' jets)",
             is_zero(bg2["chiE"][:, 0] - bg2["n_up"]) and is_zero(nabla_gamma_residual(NS(chiE=bg2["chiE"], dchiE=bg2["dchiE"], Gam=bg2["V"].Gam), om=bg2["om"])))
    P2 = pieces(bg2)
    T_ = lambda key: X(sp.sympify(PA[key]).xreplace(sub))
    same = lambda key: X(T_(key) - P2[key]) == 0
    L3.check(f"{tg} invariant pointwise: L, K_tau, N eps_E, P_N, covariant shift term, Div, spin-shift-vorticity term, EL remainder, q c tau.A chi^dag chi",
             all(same(k_) for k_ in ("L", "Ktau", "Neps", "PN", "covshift", "Div", "SigShift", "EOM", "gauge_tau")))
    L3.check(f"{tg} H - R_rot invariant pointwise (= K_tau + gauge + Div + EOM)", X(T_("H") - T_("Rrot") - (P2["H"] - P2["Rrot"])) == 0)
    L3.check(f"{tg} printed shift term alone and printed spin term alone are NOT invariant (R varies along the shift)",
             not same("shift") and not same("spin_n"))
    dH = X(P2["H"] - T_("H"))
    if dq is dq_static:
        L3.check(f"{tg} H, R_rot and printed shift + spin are invariant (S63: rotations constant along tau)",
                 dH == 0 and same("Rrot") and X(T_("shift") + T_("spin_n") - P2["shift"] - P2["spin_n"]) == 0)
    else:
        L3.check(f"{tg} H changes, by exactly the change of R_rot (spin times rotation rate d_0 R): Delta H = Delta R_rot != 0",
                 dH != 0 and X(dH - (P2["Rrot"] - T_("Rrot"))) == 0)
        L3.control(f"{tg} H invariant", dH == 0)
print(f"  ... rotations done ({elapsed()})")

print(f"  [TIME] {elapsed()}")
L3.finish()
