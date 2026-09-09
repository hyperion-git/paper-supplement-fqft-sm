"""S13 -- Examples of foliations (Sec. II B 2, lines 514-526).

Constant-foliation-time foliation t = x^0bar/c (symbolic generic g^{mu nu}):
  (a) n_mu = N delta^0bar_mu with N = (g^{0bar 0bar})^{-1/2};  n^mu = N g^{mu 0bar}
  (b) for tau^mu = (1, v^i) with v^i = d x^i/d(ct):  N^mu = tau^mu - N n^mu = (0, v^i - N^2 g^{i 0bar}),  n_mu N^mu = 0
  (c) if g^{i 0bar} = 0 then n^mu = (g^{0bar 0bar})^{1/2} delta^mu_0bar
Co-moving hypersurface in Minkowski spacetime (symbolic four-velocity v_I with v_I v^I = c^2):
  (d) t = v_I x^I / c^2  =>  n_I = v_I / c  and  N = 1
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S13", "Foliation examples: constant foliation time, co-moving Minkowski")
c = symbols("c", positive=True)
G = sp.Matrix(4, 4, lambda i, j: symbols(f"G{min(i,j)}{max(i,j)}", real=True))   # g^{mu nu}, with G00 > 0 assumed
dt = Matrix([1 / c, 0, 0, 0])                                                      # t = x^0/c
N = 1 / sqrt(c**2 * (dt.T * G * dt)[0, 0])
L.check("N = (g^{00})^{-1/2}", sp.simplify(N - 1 / sqrt(G[0, 0])))
n_lo = N * c * dt
L.check("n_mu = N delta^0_mu", n_lo - N * Matrix([1, 0, 0, 0]))
n_up = G * n_lo
L.check("n^mu = N g^{mu 0}", (n_up - N * G[:, 0]).applyfunc(sp.simplify))
v = symbols("v1 v2 v3", real=True)
tau = Matrix([1, *v])
Nshift = tau - N * n_up
L.check("N^mu = (0, v^i - N^2 g^{i0})", (Nshift - Matrix([0, *[v[i - 1] - N**2 * G[i, 0] for i in (1, 2, 3)]])).applyfunc(sp.simplify))
L.check("n_mu N^mu = 0", sp.simplify((n_lo.T * Nshift)[0, 0]))
L.check("g^{i0} = 0  =>  n^mu = (g^{00})^{1/2} delta^mu_0", (n_up.subs({G[0, 1]: 0, G[0, 2]: 0, G[0, 3]: 0}) - sqrt(G[0, 0]) * Matrix([1, 0, 0, 0])).applyfunc(sp.simplify))

# (d) Minkowski, foliation t = v_I x^I / c^2
v0, v1, v2, v3 = symbols("v0 v1 v2 v3", real=True)
vlo = Matrix([v0, v1, v2, v3])                       # v_I
dt_v = vlo / c**2                                    # d_I t
norm = c**2 * (dt_v.T * eta * dt_v)[0, 0]            # c^2 eta^{IJ} d_I t d_J t = v_I v^I / c^2
Nv = 1 / sqrt(norm)
constraint = {v0: sqrt(c**2 + v1**2 + v2**2 + v3**2)}   # v_I v^I = c^2, future directed
L.check("N = 1 for t = v_I x^I/c^2 with v_I v^I = c^2", sp.simplify(Nv.subs(constraint) - 1))
L.check("n_I = v_I / c", ((Nv * c * dt_v).subs(constraint) - (vlo / c).subs(constraint)).applyfunc(sp.simplify))
L.finish()
