"""S40 -- Newtonian potential example (Sec. IV A, lines 808-811): Schwarzschild in Schwarzschild coordinates (ct, r, theta, phi).
  sqrt(-g) = r^2 sin(theta);  for t = x^0/c: N = (g^{00})^{-1/2} = sqrt(1 - r_S/r);  N m c^2 = m c^2 sqrt(1 - r_S/r); singular at r = r_S.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S40", "Schwarzschild: sqrt(-g) = r^2 sin(theta), N = sqrt(1 - r_S/r)")
r, rS = symbols("r r_S", positive=True)
th = symbols("theta", positive=True)
f = 1 - rS / r
g = sp.diag(f, -1 / f, -r**2, -r**2 * sp.sin(th)**2)
L.check("-g = (r^2 sin(theta))^2  (=> sqrt(-g) = r^2 sin(theta) for 0 < theta < pi)", sp.simplify(-g.det() - (r**2 * sp.sin(th))**2))
ginv = g.inv()
N = 1 / sqrt(ginv[0, 0])
L.check("N^2 = 1/g^{00} = 1 - r_S/r  (N > 0 for r > r_S)", sp.simplify(N**2 - (1 - rS / r)))
L.check("N -> 0 at the horizon", sp.limit(N, r, rS))
L.check("(sqrt(-g)/N)^2 = r^4 sin^2(theta)/(1 - r_S/r)  (rescaling factor, diverges at the horizon)", sp.simplify(-g.det() / N**2 - r**4 * sp.sin(th)**2 / (1 - rS / r)))
L.finish()
