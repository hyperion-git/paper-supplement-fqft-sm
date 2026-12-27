"""S39 -- Local Lorentz transformation of the initial vierbein: induced rotation of chi (Sec. III A).

Printed statements: under psi' = T psi at fixed foliation, chi transforms as chi' = T'_{gamma0} T T_{gamma0}^{-1} chi, a local spatial
rotation that commutes with gamma^0 and preserves the Schwinger time gauge; d^4x L is invariant under LLTs of the initial vierbein.

T'_{gamma0} is the frame-fixing boost of the transformed vierbein E'^mu_I = Lambda_I^J E^mu_J, for which E'^(n)_I = Lambda_I^J E^(n)_J.
Claims, with R := T'_{gamma0} T T_{gamma0}^{-1}:
  (a) the printed vierbein law E'^mu_I = Lambda_I^J E^mu_J is the one implied by gamma'^mu = T gamma^mu T^{-1}; reading the two indices in
      the opposite order (transposed matrix) fails as soon as T contains a rotation;
  (b) [R, gamma^0] = 0, R^dagger R = 1, and R is not trivial, also for a pure boost that is not along E^(n);
  (c) chiE'^mu_0 = n^mu = chiE^mu_0, and the spatial legs of chiE' are those of chiE rotated by the SO(3) matrix belonging to R;
  (d) for position-dependent T(x): Gamma^(chi')_mu, computed from the vierbein chiE' alone, equals R Gamma^(chi)_mu R^{-1} + R d_mu(R^{-1});
      hence L[chi', chiE'] = L[chi, chiE] for the redefined Lagrangian (the lapse N and gamma^0 are unchanged).
Method: exact first-order jets of a generic vierbein, of the normal n_mu and of T(x).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _energy50 import *                                                    # noqa: F401,F403

SP = (1, 2, 3)
L = Ledger("S39", "Induced local rotation of chi under an LLT of the initial vierbein")


red = sp.expand                                                          # all numbers are rational by construction, see below


def Z(M):
    return all(red(x) == 0 for x in M)


def ex(M):
    """Expand a matrix or a list of matrices (keeps the exact complex rationals short)."""
    return [ex(x) for x in M] if isinstance(M, list) else M.applyfunc(red)


def frame_boost_inv(En, dEn):
    """T_{gamma0}^-1 = C^+_I gamma^0 gamma^I and its jet, with C^+_0 = sqrt((E_0 + 1)/2) and C^+_i = -E_i/(2 C^+_0)  (E = E^(n))."""
    C0 = sqrt((En[0] + 1) / 2)
    assert C0.is_Rational
    C = [C0, *[-En[i] / (2 * C0) for i in SP]]
    out = []
    for d in dEn:
        dC0 = d[0] / (4 * C0)
        out.append([dC0, *[-d[i] / (2 * C0) + En[i] * dC0 / (2 * C0**2) for i in SP]])
    mat = lambda co: ex(sum((co[I] * gamma[0] * gamma[I] for I in IDX), zeros(4)))
    return mat(C), [mat(co) for co in out]


def boost(ch, sh, a):
    return ch * I4 + sh * gamma[0] * gamma[a]


def vec(A, B):
    """Matrix V[I, J] with A gamma^I B = V[I, J] gamma^J, i.e. V[I, J] = tr(A gamma^I B gamma_J)/4."""
    out = zeros(4)
    for I in IDX:
        M = ex(ex(A * gamma[I]) * B)
        for J in IDX:
            out[I, J] = red((M * (eta[J, J] * gamma[J])).trace() / 4)
    return out


def rot(co, si, a, b):
    return co * I4 + si * gamma[a] * gamma[b]


U = (Rational(1, 3), Rational(2, 3), Rational(2, 3))
ROT = rot(Rational(3, 5), Rational(4, 5), 2, 3) * rot(Rational(12, 13), Rational(5, 13), 1, 2)
# (name, s of the initial E^(n) with E0 = 1 + 2 s^2, T).  The points are chosen such that 2(1 + E^(n)_0) and 2(1 + E'^(n)_0) are both squares
# of rationals; then T_{gamma0} and T'_{gamma0} are rational and every test below is exact rational arithmetic.
LLTS = (("boost x rotation", Rational(3, 4), ROT * boost(Rational(13, 5), Rational(12, 5), 2)),
        ("pure boost", Rational(12, 5), boost(Rational(5, 4), Rational(3, 4), 3)),
        ("pure rotation", Rational(3, 4), ROT))

for seed, (name, s0, T0) in enumerate(LLTS, 1):
    V = test_jet(seed)
    En = rational_hyperboloid(s0, U)
    fol = foliation_jet(V, En, Rational(3, 2), seed)
    n_lo, n_up, dn_lo, dEn = fol["n_lo"], fol["n_up"], fol["dn_lo"], fol["dEn"]
    T0 = ex(T0)
    T0inv = ex(gamma[0] * dagger(T0) * gamma[0])
    dEn = ex(dEn)
    L.check(f"[{name}] invariant: gamma^0 T^dagger gamma^0 = T^-1", Z(T0 * T0inv - I4))
    # jet of T(x): d_mu T = X_mu T with X_mu = lambda_{mu IJ}[g^I, g^J]/8, generic rational lambda
    dT, dTinv = [], []
    for mu in IDX:
        r = rand_rational_matrix(700 + 10 * seed + mu, den=(2, 3, 5))
        X = sum(((r - r.T)[I, J] * sigma_gen(I, J) for I in IDX for J in IDX), zeros(4))
        dT.append(ex(X * T0))
        dTinv.append(ex(-T0inv * X))
    # Lam[I, J] = Lambda_I^J :  T gamma^J T^-1 = Lambda_I^J gamma^I
    Lam = vec(T0, T0inv).T
    dLam = [(vec(dT[mu], T0inv) + vec(T0, dTinv[mu])).T for mu in IDX]
    # (a) printed law, stored as E'[mu, I] = sum_J Lam[I, J] E[mu, J]
    E1 = ex(V.E0 * Lam.T)
    dE1 = ex([V.dE[mu] * Lam.T + V.E0 * dLam[mu].T for mu in IDX])
    gam, gam1 = gamma_world(V.E0), gamma_world(E1)
    L.check(f"[{name}] (a) E'^mu_I = Lambda_I^J E^mu_J  =>  gamma'^mu = T gamma^mu T^-1 and the metric is unchanged",
            Z(Matrix.vstack(*[gam1[mu] - T0 * gam[mu] * T0inv for mu in IDX])) and Z(E1 * eta * E1.T - V.ginv0))
    wrong = gamma_world(V.E0 * Lam)
    differs = not Z(Matrix.vstack(*[wrong[mu] - T0 * gam[mu] * T0inv for mu in IDX]))
    if name == "pure boost":
        L.check(f"[{name}] (a) control: the transposed matrix gives the same result (a pure boost cannot tell the index order)", not differs)
    else:
        L.check(f"[{name}] (a) control: the transposed matrix FAILS", differs)
    # frame-fixing boosts before and after
    bar = lambda M: ex(gamma[0] * dagger(M) * gamma[0])                     # = inverse for a boost
    Kinv, dKinv = frame_boost_inv(En, dEn)                                  # T_{gamma0}^-1 and its jet
    K, dK = bar(Kinv), [bar(d) for d in dKinv]
    En1 = ex(E1.T * n_lo)
    dEn1 = ex([dE1[mu].T * n_lo + E1.T * dn_lo[mu] for mu in IDX])
    L.check(f"[{name}] T'_{{gamma0}} data: E'^(n)_I = Lambda_I^J E^(n)_J lies on the hyperboloid with E'^(n)_0 > 0",
            Z(En1 - Lam * En) and red((En1.T * eta * En1)[0, 0] - 1) == 0 and bool(En1[0] > 0))
    K1inv, dK1inv = frame_boost_inv(En1, dEn1)
    K1, dK1 = bar(K1inv), [bar(d) for d in dK1inv]
    L.check(f"[{name}] invariant: T'_{{gamma0}} T'_{{gamma0}}^-1 = 1 and T'_{{gamma0}} E'^(n)_I gamma^I T'_{{gamma0}}^-1 = gamma^0",
            Z(K1 * K1inv - I4) and Z(K1 * sum((En1[I] * gamma[I] for I in IDX), zeros(4)) * K1inv - gamma[0]))
    # (b)
    R = (K1 * T0 * Kinv).applyfunc(red)
    Rinv = (K * T0inv * K1inv).applyfunc(red)
    L.check(f"[{name}] (b) [R, gamma^0] = 0", Z(comm(R, gamma[0])))
    L.check(f"[{name}] (b) R^dagger R = 1 and R R^-1 = 1", Z(dagger(R) * R - I4) and Z(R * Rinv - I4))
    L.check(f"[{name}] (b) R is a non-trivial rotation", not Z(R - I4) and not Z(R + I4))
    if name == "pure rotation":
        L.check(f"[{name}] (b) R = T: a rotation of the initial vierbein is handed on unchanged", Z(R - T0))
    else:
        L.check(f"[{name}] (b) control: T alone does NOT commute with gamma^0", not Z(comm(T0, gamma[0])))
    # (c) boosted vierbeins, chiE^mu_J = E^mu_I Lambda_J^I with T_{gamma0} gamma^I T_{gamma0}^-1 = Lambda_J^I gamma^J
    B, B1 = vec(K, Kinv), vec(K1, K1inv)
    chiE, chiE1 = (V.E0 * B).applyfunc(red), (E1 * B1).applyfunc(red)
    Q = vec(R, Rinv)                                  # R gamma^I R^-1 = Q[I, J] gamma^J
    L.check(f"[{name}] (c) chiE'^mu_0 = chiE^mu_0 = n^mu", Z(chiE[:, 0] - n_up) and Z(chiE1[:, 0] - n_up))
    L.check(f"[{name}] (c) chiE'^mu_J gamma^J = R chiE^mu_J gamma^J R^-1, with an SO(3) matrix acting on the spatial legs only",
            Z(chiE1 - chiE * Q) and Q[0, 0] == 1 and Z(Q[0, 1:]) and Z(Q[1:, 0]) and Z(Q[1:, 1:] * Q[1:, 1:].T - eye(3))
            and red(Q[1:, 1:].det() - 1) == 0)
    L.check(f"[{name}] (c) time gauge kept: n_mu chiE'^mu_0 = 1, n_mu chiE'^mu_ihat = 0", Z((n_lo.T * chiE1).T - Matrix([1, 0, 0, 0])))
    # (d) connection of chiE' from its own jet versus the gauge-transformed one
    jetB = lambda k, ki, dk, dki: [vec(dk[mu], ki) + vec(k, dki[mu]) for mu in IDX]
    dB, dB1 = jetB(K, Kinv, dK, dKinv), jetB(K1, K1inv, dK1, dK1inv)
    dchiE = [(V.dE[mu] * B + V.E0 * dB[mu]).applyfunc(red) for mu in IDX]
    dchiE1 = [(dE1[mu] * B1 + E1 * dB1[mu]).applyfunc(red) for mu in IDX]
    G = [g_.applyfunc(red) for g_ in Gamma_spinor(V.spin_connection(chiE, dchiE))]
    G1 = [g_.applyfunc(red) for g_ in Gamma_spinor(V.spin_connection(chiE1, dchiE1))]
    dRinv = [(dK[mu] * T0inv * K1inv + K * dTinv[mu] * K1inv + K * T0inv * dK1inv[mu]).applyfunc(red) for mu in IDX]
    dR = [(dK1[mu] * T0 * Kinv + K1 * dT[mu] * Kinv + K1 * T0 * dKinv[mu]).applyfunc(red) for mu in IDX]
    L.check(f"[{name}] (d) R(x) is position dependent, d(R R^-1) = 0, [d_mu R, gamma^0] = 0",
            any(not Z(d) for d in dR) and all(Z(dR[mu] * Rinv + R * dRinv[mu]) and Z(comm(dR[mu], gamma[0])) for mu in IDX))
    L.check(f"[{name}] (d) Gamma^(chi') from chiE' = R Gamma^(chi) R^-1 + R d(R^-1)",
            all(Z(G1[mu] - R * G[mu] * Rinv - R * dRinv[mu]) for mu in IDX))
    L.check(f"[{name}] (d) control: without the inhomogeneous term R d(R^-1) this FAILS", any(not Z(G1[mu] - R * G[mu] * Rinv) for mu in IDX))
    # Lagrangian: N chibar' gamma_chi'^mu D'<->_mu chi' (i hbar c/2) - N m c^2 chibar' chi'; the mass term needs only R^-1 R = 1
    gc, gc1 = ex(gamma_world(chiE)), ex(gamma_world(chiE1))
    # chibar g^mu (d_mu chi + G_mu chi) - (d_mu chibar - chibar G_mu) g^mu chi as three coefficient matrices per mu:
    # chibar [..] d_mu chi,  d_mu chibar [..] chi,  chibar [..] chi; chi' = R chi, chibar' = chibar R^-1
    ok = all(Z(Rinv * gc1[mu] * R - gc[mu]) for mu in IDX)
    m1 = sum((ex(Rinv * gc1[mu]) * ex(dR[mu] + G1[mu] * R) - ex(dRinv[mu] - Rinv * G1[mu]) * ex(gc1[mu] * R) for mu in IDX), zeros(4))
    m0 = sum((gc[mu] * G[mu] + G[mu] * gc[mu] for mu in IDX), zeros(4))
    L.check(f"[{name}] (d) kinetic term of the redefined Lagrangian is invariant: the coefficients of chibar d chi, d chibar chi and chibar chi", ok and Z(m1 - m0))
    L.check(f"[{name}] (d) control: this FAILS if chi' keeps the connection Gamma^(chi)",
            not Z(sum((ex(Rinv * gc1[mu]) * ex(dR[mu] + G[mu] * R) - ex(dRinv[mu] - Rinv * G[mu]) * ex(gc1[mu] * R) for mu in IDX), zeros(4)) - m0))
L.finish()
