"""S41 -- Spacetime-magnetic (gravito-magnetic) interaction in the linearized limit (Sec. IV B, lines 816-833).

Definitions (manuscript): L_sm = (i hbar c/2) N chibar {Gamma^(chi)_mu, gamma_chi^mu} chi;  g = eta + hfrak (symmetric, x-dependent);
symmetric-gauge vierbein E^mu_I = delta^mu_I - hfrak_{I sigma} eta^{sigma mu}/2;  n_mu = delta^0_mu (1 + hfrak_00/2) + delta^i_mu delta n_i(x).
Gamma^(chi)_mu is taken as produced by the substitution (S35 g): Gamma^(chi) = T Gamma T^-1 + T d(T^-1), with T = T_{gamma0}(E^(n)(x)), for
both signs s of Gamma_mu = s omega[g,g]/8 (s=+1 is the manuscript; omega with the derivative on slot J) (S00(e): only the totally antisymmetric part of omega enters {Gamma, gamma}; it vanishes for the
symmetric-gauge vierbein at first order, so s drops out).
Claim:  L_sm = chi^dagger (i hbar c/4) [gamma^i, gamma^j] ( d_i delta n_j - d_i hfrak_{j0}/2 ) chi   at first order.
Method: bookkeeping eps multiplies hfrak and delta n; everything expanded to O(eps) by differentiation at eps = 0 (never by substituting powers to 0).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S41", "Linearized spacetime-magnetic term")
eps = symbols("eps")
X = symbols("x0:4", real=True)
hbar, c = symbols("hbar c", positive=True)
hf = Matrix(4, 4, lambda i, j: sp.Function(f"h{min(i,j)}{max(i,j)}")(*X))
dn = [sp.Function(f"dn{i}")(*X) for i in (1, 2, 3)]
def o1(z):
    """First-order coefficient (in eps) of an expression / matrix."""
    if hasattr(z, "applyfunc"):
        return z.applyfunc(lambda w: sp.diff(w, eps).subs(eps, 0))
    return sp.diff(z, eps).subs(eps, 0)
def o0(z):
    return z.applyfunc(lambda w: w.subs(eps, 0)) if hasattr(z, "applyfunc") else z.subs(eps, 0)

g = eta + eps * hf
E = eye(4) - eps * Rational(1, 2) * eta * hf          # E[mu, I] = delta^mu_I - (1/2) eta^{mu sigma} hfrak_{sigma I}  (= -(1/2) hfrak_{I sigma} eta^{sigma mu})
n_lo = Matrix([1 + eps * hf[0, 0] / 2, *[eps * dn[i] for i in range(3)]])
# check: E E^T eta ~ g^{-1} and n.n = 1 to first order
ginv = eta - eps * eta * hf * eta
L.check("E eta E^T = g^{mu nu} to O(eps)", o1(E * eta * E.T - ginv))
L.check("n_mu n^mu = 1 to O(eps)", sp.expand(o1((n_lo.T * ginv * n_lo)[0, 0])))
En = (E.T * n_lo).applyfunc(sp.expand)               # E^(n)_I = n_mu E^mu_I
L.check("E^(n)_0 = 1 + O(eps^2), E^(n)_i = eps (delta n_i - hfrak_{i0}/2)", Matrix.vstack(Matrix([o1(En[0])]), Matrix([sp.expand(o1(En[i + 1]) - (dn[i] - hf[i + 1, 0] / 2)) for i in range(3)])))
# boost: to first order T^{-1} = 1 + theta_i g^0 g^i/2 with theta_i = -E^(n)_i (rapidity ~ |E|, direction -E_i/|E|); T = 1 - theta_i g^0 g^i/2
Tinv = I4 + sum((-En[i + 1] / 2 * gamma[0] * gamma[i + 1] for i in range(3)), zeros(4))
T = I4 - sum((-En[i + 1] / 2 * gamma[0] * gamma[i + 1] for i in range(3)), zeros(4))
gamma_t_N = sum((En[I] * gamma[I] for I in IDX), zeros(4))   # N gamma_t = n_mu gamma^mu
L.check("N T gamma_t T^-1 = gamma^0 to O(eps) (frame fixing at linear order)", o1(T * gamma_t_N * Tinv - gamma[0]).applyfunc(sp.expand))
L.check("T T^-1 = 1 to O(eps)", o1(T * Tinv))
# Christoffel and spin connection of the symmetric-gauge vierbein at first order
Gam = christoffel(g, ginv, X)
om = spin_connection_paper(E, g, Gam, X)
om1 = [[[sp.expand(o1(om[m][I][J])) for J in IDX] for I in IDX] for m in IDX]
L.check("omega_{mu IJ} antisymmetric at O(eps)", all(om1[m][I][J] + om1[m][J][I] == 0 for m in IDX for I in IDX for J in IDX))
gam = gamma_world(E)
gam_chi = [(T * gam[mu] * Tinv) for mu in IDX]
dTinv = [sp.diff(Tinv, X[mu]) for mu in IDX]
target = sum((i_unit * hbar * c / 4 * comm(gamma[i], gamma[j]) * (sp.diff(dn[j - 1], X[i]) - sp.diff(hf[j, 0], X[i]) / 2) for i in (1, 2, 3) for j in (1, 2, 3)), zeros(4))
for sgn in (+1, -1):
    G = Gamma_spinor(om1, sgn)                       # already O(eps^1) coefficient -> multiply by eps for consistent bookkeeping
    Gchi = [T * (eps * G[mu]) * Tinv + T * dTinv[mu] for mu in IDX]
    # N chibar {Gamma^chi, gamma_chi} chi = chi^dagger N gamma^0 {Gamma^chi, gamma_chi} chi ; N = 1 + O(eps) multiplies an O(eps) quantity -> N -> 1
    Msm = (i_unit * hbar * c / 2) * gamma[0] * sum((acomm(Gchi[mu], gam_chi[mu]) for mu in IDX), zeros(4))
    M1 = o1(Msm).applyfunc(sp.expand)
    L.check(f"[s = {sgn:+d}] O(eps^0) part vanishes", o0(Msm).applyfunc(sp.expand))
    L.check(f"[s = {sgn:+d}] L_sm = chi^dagger (i hbar c/4)[g^i,g^j](d_i dn_j - d_i h_{{j0}}/2) chi  (no additional terms)", (M1 - target).applyfunc(sp.expand))
    # decomposition of the omega contribution alone
    Mom = (i_unit * hbar * c / 2) * gamma[0] * sum((acomm(G[mu], gamma[mu]) for mu in IDX), zeros(4))
    L.check(f"[s = {sgn:+d}] the original spin connection contributes nothing to {{Gamma, gamma}} at O(eps) (symmetric gauge)", Mom.applyfunc(sp.expand))
L.finish()
