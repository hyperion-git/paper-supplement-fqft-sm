"""S00 -- Constant gamma matrices: Clifford algebra and Hermiticity properties (Main.tex Sec. II, first paragraph).

Claims blocked here (used by every later step):
  (a) {gamma^I, gamma^J} = 2 eta^{IJ}  with eta = diag(+,-,-,-)          [paper: Clifford algebra]
  (b) gamma^0 is Hermitian, gamma^i anti-Hermitian; gamma^0 (gamma^I)^dagger gamma^0 = gamma^I
  (c) in Dirac representation gamma^0 is block-diagonal ("even"), gamma^i block-off-diagonal ("odd")   [Sec. IV C]
  (d) (gamma^0 gamma^i)(gamma^0 gamma^j) + (i<->j) = 2 delta^{ij}, i.e. X = a_i gamma^0 gamma^i squares to |a|^2   [used for K]
  (e) {[gamma^I,gamma^J], gamma^K} is totally antisymmetric in IJK  (only the axial part of a connection survives {Gamma_mu, gamma^mu})
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S00", "Clifford algebra of the constant gamma matrices")

# (a)
ok = True
for I in IDX:
    for J in IDX:
        ok &= (acomm(gamma[I], gamma[J]) - 2 * eta[I, J] * I4) == zeros(4)
L.check("{gamma^I,gamma^J} = 2 eta^{IJ}, eta=diag(+,-,-,-)", ok)

# (b)
L.check("gamma^0 Hermitian", dagger(gamma[0]) - gamma[0])
L.check("gamma^i anti-Hermitian", Matrix.vstack(*[dagger(gamma[i]) + gamma[i] for i in (1, 2, 3)]))
L.check("gamma^0 (gamma^I)^dag gamma^0 = gamma^I", Matrix.vstack(*[gamma[0] * dagger(gamma[I]) * gamma[0] - gamma[I] for I in IDX]))

# (c) even/odd
def offdiag_blocks(A):
    return Matrix.vstack(A[:2, 2:], A[2:, :2])
def diag_blocks(A):
    return Matrix.vstack(A[:2, :2], A[2:, 2:])
L.check("gamma^0 is block-diagonal (even)", offdiag_blocks(gamma[0]))
L.check("gamma^i are block-off-diagonal (odd)", Matrix.vstack(*[diag_blocks(gamma[i]) for i in (1, 2, 3)]))

# (d)
a1, a2, a3 = symbols("a1 a2 a3", real=True)
X = a1 * gamma[0] * gamma[1] + a2 * gamma[0] * gamma[2] + a3 * gamma[0] * gamma[3]
L.check("(a_i gamma^0 gamma^i)^2 = (a1^2+a2^2+a3^2) 1", sp.expand(X * X - (a1**2 + a2**2 + a3**2) * I4))
L.check("gamma^0 gamma^i is Hermitian", Matrix.vstack(*[dagger(gamma[0] * gamma[i]) - gamma[0] * gamma[i] for i in (1, 2, 3)]))

# (e) total antisymmetry of {[g^I,g^J], g^K}
ok = True
for I in IDX:
    for J in IDX:
        for K in IDX:
            A = acomm(comm(gamma[I], gamma[J]), gamma[K])
            ok &= (A + acomm(comm(gamma[I], gamma[K]), gamma[J])) == zeros(4)   # antisym in J<->K
            ok &= (A + acomm(comm(gamma[J], gamma[I]), gamma[K])) == zeros(4)   # antisym in I<->J
L.check("{[gamma^I,gamma^J],gamma^K} totally antisymmetric in IJK", ok)
# explicit: {gamma^0 gamma^i, gamma^0} = 0 and {gamma^0 gamma^i, gamma^j} = gamma^0 [gamma^i, gamma^j]  (used in gravitomagnetic step)
L.check("{gamma^0 gamma^i, gamma^0} = 0", Matrix.vstack(*[acomm(gamma[0] * gamma[i], gamma[0]) for i in (1, 2, 3)]))
L.check("{gamma^0 gamma^i, gamma^j} = gamma^0 [gamma^i, gamma^j]",
        Matrix.vstack(*[acomm(gamma[0] * gamma[i], gamma[j]) - gamma[0] * comm(gamma[i], gamma[j]) for i in (1, 2, 3) for j in (1, 2, 3)]))
L.finish()
