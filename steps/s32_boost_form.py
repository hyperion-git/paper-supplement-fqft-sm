"""S32 -- Boost form of the matrix part of K (lines 661-668).

  (a) T_{gamma0}^{-1} := C^+_I gamma^0 gamma^I = exp(theta_i gamma^0 gamma^i / 2) with theta_i = Arcosh(E0) * (-E_i/|E|)
      Parametrize E^(n) = (cosh th, -sinh th u_i), u rational unit vector: then theta_i = th u_i and the claim reads
      C^+_0 = cosh(th/2), C^+_i = sinh(th/2) u_i.  The exponential is evaluated (i) by sympy's matrix exp for u along an axis,
      (ii) in general via the ODE characterization F'(s) = (u.gamma^0 gamma/2) F(s), F(0) = 1, F(s) = cosh(s/2) + sinh(s/2) u.gamma^0 gamma.
  (b) minus solution: (E_i/|E|) gamma^0 gamma^i T_{gamma0}^{-1} equals C^-_I gamma^0 gamma^I  -- up to the global sign discussed in the footnote (line 643).
  (c) T_{gamma0} = exp(-theta_i gamma^0 gamma^i/2) = exp(lambda_IJ [gamma^I,gamma^J]/8) with lambda_{0i} = -theta_i (LLT spinor form of Sec. II A)
  (d) gamma^0 T^dagger gamma^0 = T^{-1}  for T = T_{gamma0}   (needed for psibar = chibar (-g)^{-1/4} sqrt(N) T, line 694)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S32", "Boost form T_{gamma0}^{-1} = exp(theta_i gamma^0 gamma^i/2)")
th = symbols("theta", positive=True)
s = symbols("s", real=True)
# Parametrization: sh = sinh(th/2) > 0, ch = cosh(th/2) = sqrt(1+sh^2); E0 = cosh th = 1 + 2 sh^2, E_i = -sinh th u_i = -2 sh ch u_i.
for u in ((1, 0, 0), (Rational(3, 5), Rational(4, 5), 0), (Rational(2, 7), Rational(3, 7), Rational(6, 7))):
    En, sh, ch = hyperboloid_symbolic(u)
    Kp, Cp = K_matrix(En, +1)
    L.check(f"[u={u}] C^+_0 = cosh(th/2)", sp.simplify(Cp[0] - ch))
    L.check(f"[u={u}] C^+_i = sinh(th/2) u_i  (= -sqrt((E0-1)/2) E_i/|E|)", Matrix([sp.simplify(Cp[i + 1] - sh * u[i]) for i in range(3)]))
    Ugam = sum((u[i] * gamma[0] * gamma[i + 1] for i in range(3)), zeros(4))
    F = sp.cosh(s / 2) * I4 + sp.sinh(s / 2) * Ugam
    L.check(f"[u={u}] F(s) = cosh(s/2) + sinh(s/2) u.g^0g solves F' = (u.g^0g/2) F, F(0)=1  (=> F = exp(s u.g^0g/2))",
            Matrix.vstack((sp.diff(F, s) - Ugam * F / 2).applyfunc(rsimp), F.subs(s, 0) - I4))
    L.check(f"[u={u}] C^+_I gamma^0 gamma^I = cosh(th/2) + sinh(th/2) u.g^0g = exp(theta_i gamma^0 gamma^i/2), theta_i = th u_i", (Kp - (ch * I4 + sh * Ugam)).applyfunc(sp.simplify))
    if u == (1, 0, 0):
        L.check("[u=(1,0,0)] sympy matrix exponential exp(th/2 g^0g^1) = cosh(th/2) + sinh(th/2) g^0g^1", ((th / 2 * Ugam).exp() - (sp.cosh(th / 2) * I4 + sp.sinh(th / 2) * Ugam)).applyfunc(rsimp))
    # (b) minus solution
    Km, Cm = K_matrix(En, -1)
    Emag = sqrt(sum(En[i]**2 for i in (1, 2, 3)))
    Xhat = sum((En[i] / Emag * gamma[0] * gamma[i] for i in (1, 2, 3)), zeros(4))
    prod = (Xhat * Kp).applyfunc(sp.simplify)
    plus_sign = (prod - Km).applyfunc(sp.simplify) == zeros(4)
    minus_sign = (prod + Km).applyfunc(sp.simplify) == zeros(4)
    L.note(f"[u={u}] (E_i/|E|) g^0 g^i T^-1 = +C^-_I g^0 g^I ? {plus_sign};  = -C^-_I g^0 g^I ? {minus_sign}")
    L.check(f"[u={u}] minus solution = (E_i/|E|) gamma^0 gamma^i T^-1 up to global sign", plus_sign or minus_sign)
    # (c) LLT form
    T = Kp.inv().applyfunc(sp.simplify)
    lam = zeros(4)
    for i in range(3):
        lam[0, i + 1] = -th * u[i]; lam[i + 1, 0] = th * u[i]
    Xlam = sum((lam[I, J] * sigma_gen(I, J) for I in IDX for J in IDX), zeros(4))
    L.check(f"[u={u}] T_{{gamma0}} = exp(lambda_IJ[g,g]/8) with lambda_0i = -theta_i: generator matches -theta_i g^0 g^i/2", (Xlam + th / 2 * Ugam).applyfunc(rsimp))
    L.check(f"[u={u}] T_{{gamma0}} = cosh(th/2) - sinh(th/2) u.g^0g", (T - (ch * I4 - sh * Ugam)).applyfunc(sp.simplify))
    L.check(f"[u={u}] gamma^0 T^dagger gamma^0 = T^-1", (gamma[0] * dagger(T) * gamma[0] - Kp).applyfunc(sp.simplify))
L.finish()
