"""S69 -- Azimuthal quantum number in the spherical dreibein (Appendix A 1).

Printed: "m_phi is half-integer in the spherical dreibein, where -i hbar d_phi generates the total axial angular momentum."

Let S(theta, phi) be the spinor rotation from the dreibein (e_r, e_theta, e_phi) = (1, 2, 3) to the Cartesian one, chi_Cartesian = S chi.
  (a) S gamma^k S^-1 = e_k . gamma for the three unit vectors;
  (b) S^-1 [ L_z + (hbar/2) Sigma^3 ] S = -i hbar d_phi, with L_z = -i hbar d_phi on Cartesian components and Sigma^3 = i gamma^1 gamma^2;
  (c) S(phi + 2 pi) = -S(phi): a single-valued Cartesian spinor is antiperiodic in the spherical dreibein, so exp(i m phi) needs half-integer m.
The dreibein of the Eulerian observers in Kerr spacetime is diagonal in (r, theta, phi) and independent of phi, so (b) and (c) carry over.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S69", "Half-integer m_phi and -i hbar d_phi = J_z in the spherical dreibein")
hbar = symbols("hbar", positive=True)
th, ph = symbols("theta phi", real=True)
simp = lambda M: M.applyfunc(lambda z: sp.simplify(sp.expand(z.rewrite(sp.exp)))) if isinstance(M, sp.MatrixBase) else sp.simplify(M)
rot = lambda al, a, b: sp.cos(al / 2) * I4 + sp.sin(al / 2) * gamma[a] * gamma[b]          # rotates gamma^a towards gamma^b
S0 = (I4 + gamma[1] * gamma[2] + gamma[2] * gamma[3] + gamma[3] * gamma[1]) / 2
S0 = S0 if is_zero(S0 * gamma[1] - gamma[3] * S0) else dagger(S0)                          # cyclic relabelling (1, 2, 3) -> (z, x, y)
S = rot(ph, 1, 2) * rot(th, 3, 1) * S0
Sinv = (dagger(S0) * rot(-th, 3, 1) * rot(-ph, 1, 2))
L.check("S S^-1 = 1", simp(S * Sinv - I4))
e = {1: (sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)), 2: (sp.cos(th) * sp.cos(ph), sp.cos(th) * sp.sin(ph), -sp.sin(th)), 3: (-sp.sin(ph), sp.cos(ph), 0)}
for k, nm in ((1, "r"), (2, "theta"), (3, "phi")):
    L.check(f"(a) S gamma^{k} S^-1 = e_{nm} . gamma", simp(S * gamma[k] * Sinv - sum((e[k][j] * gamma[j + 1] for j in range(3)), zeros(4))))
Sig3 = i_unit * gamma[1] * gamma[2]
f = Matrix([sp.Function(f"f{a}")(th, ph) for a in range(4)])
Jz = -i_unit * hbar * (S * f).diff(ph) + hbar / 2 * Sig3 * S * f
L.check("(b) S^-1 [L_z + (hbar/2) Sigma^3] S f = -i hbar d_phi f", simp(Sinv * Jz + i_unit * hbar * f.diff(ph)))
L.check("(b) control: L_z alone is NOT -i hbar d_phi in this dreibein", not is_zero(simp(Sinv * (-i_unit * hbar) * (S * f).diff(ph) + i_unit * hbar * f.diff(ph))))
L.check("(c) S(theta, phi + 2 pi) = -S(theta, phi)", simp(S.subs(ph, ph + 2 * sp.pi) + S))
for m2 in (1, 3, -1, 2, 0):
    mode = sp.exp(i_unit * Rational(m2, 2) * ph) * S
    periodic = is_zero(simp(mode.subs(ph, ph + 2 * sp.pi) - mode))
    L.check(f"(c) exp(i m phi), m = {Rational(m2, 2)}: Cartesian components single-valued: {periodic}", periodic == (m2 % 2 == 1))
L.finish()
