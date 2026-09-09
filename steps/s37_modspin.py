"""S37 -- Boosted spin connection, Eq. (modSpin) (lines 716-727).

Claim: the substitution psi = (-g)^{-1/4} sqrt(N) T_{gamma0}^{-1} chi turns the Lagrangian into N chibar[(i hbar c/2) gamma_chi^mu Dfrak_mu - m c^2] chi
with Gamma^(chi)_mu = omega^(chi)_{mu IJ}[g^I,g^J]/8, omega^(chi) = the paper's omega formula (line 726: slot J) evaluated on chiE^mu_J = E^mu_I Lambda_J^I.
S35(g) established algebraically that the substitution produces Gamma^(chi)_mu = T Gamma_mu T^{-1} + T d_mu(T^{-1}) = T Gamma_mu T^-1 - (d_mu T) T^-1.
Here we test, on exact jets, whether  s * omega^(chi)[g,g]/8  equals that expression, for s = +1 (printed) and s = -1,
with T = T_{gamma0}(x) built from an x-dependent hyperboloid point E^(n)_I(x) (jet: rational point + rational tangent derivative).
This is S36 specialized to the frame-fixing boost.  (Whether E^(n)(x) = n_mu E^mu_I for an actual foliation is irrelevant for the identity.)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S37", "Eq. (modSpin): omega^(chi) from the boosted vierbein vs T Gamma T^-1 + T d(T^-1)")

def K_jet(En0, dEn):
    """Jet of T^{-1} = C^+_I(E^(n)) gamma^0 gamma^I for a jet of the hyperboloid point (exact)."""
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

for seed, En0 in ((1, hyperboloid_point()), (2, hyperboloid_point(Rational(5, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7))))):
    V = test_jet(seed)
    # tangent jet: E^(n).eta.dE^(n) = 0  ->  choose spatial derivatives freely, solve for dE0
    dEn = []
    for mu in IDX:
        v = rand_rational_matrix(50 + 10 * seed + mu, n=3, m=1)
        dE0 = sum(En0[i + 1] * v[i] for i in range(3)) / En0[0]      # E0 dE0 - E_i dE_i = 0
        dEn.append(Matrix([dE0, *v]))
    L.check(f"[seed {seed}] tangent jet keeps E^(n) on the hyperboloid to first order", Matrix([2 * (En0.T * eta * dEn[mu])[0, 0] for mu in IDX]))
    Tinv0, dTinv = K_jet(En0, dEn)
    T0 = Tinv0.inv()
    dT = [-(T0 * dTinv[mu] * T0) for mu in IDX]
    L.check(f"[seed {seed}] jet consistency: d(T) T^-1 + T d(T^-1) = 0", Matrix.vstack(*[(dT[mu] * Tinv0 + T0 * dTinv[mu]).applyfunc(sp.simplify) for mu in IDX]))
    # boosted vierbein jet: chiE = E M with M[I,J] = Lambda_J^I from T g^I T^-1 = M[I,J] g^J
    M = zeros(4); dM = [zeros(4) for _ in IDX]
    for I in IDX:
        A = (T0 * gamma[I] * Tinv0).applyfunc(sp.simplify)
        dA = [(dT[mu] * gamma[I] * Tinv0 + T0 * gamma[I] * dTinv[mu]).applyfunc(sp.simplify) for mu in IDX]
        for J in IDX:
            M[I, J] = sp.simplify((A * eta[J, J] * gamma[J]).trace() / 4)
            for mu in IDX:
                dM[mu][I, J] = sp.simplify((dA[mu] * eta[J, J] * gamma[J]).trace() / 4)
    chiE = V.E0 * M
    dchiE = [V.dE[mu] * M + V.E0 * dM[mu] for mu in IDX]
    L.check(f"[seed {seed}] chiE eta chiE^T = g^{{mu nu}}", (chiE * eta * chiE.T - V.ginv0).applyfunc(sp.simplify))
    om_chi = V.spin_connection(chiE, dchiE)
    L.check(f"[seed {seed}] omega^(chi) antisymmetric", all(sp.simplify(om_chi[m][I][J] + om_chi[m][J][I]) == 0 for m in IDX for I in IDX for J in IDX))
    for sgn in (+1, -1):
        G0 = Gamma_spinor(V.om, sgn); Gchi_formula = Gamma_spinor(om_chi, sgn)
        Gchi_subst = [(T0 * G0[mu] * Tinv0 + T0 * dTinv[mu]) for mu in IDX]
        d = Matrix.vstack(*[(Gchi_formula[mu] - Gchi_subst[mu]).applyfunc(sp.simplify) for mu in IDX])
        if sgn > 0:
            L.check(f"[seed {seed}] Eq.(modSpin), manuscript omega: omega^(chi)[g,g]/8 = T Gamma T^-1 + T d(T^-1)", d)
        else:
            L.check(f"[seed {seed}] control: with Gamma = -omega[g,g]/8 (= alternative slot-I omega) on both sides Eq.(modSpin) FAILS", d != zeros(16, 4))
L.finish()
