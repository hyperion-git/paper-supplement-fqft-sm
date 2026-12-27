"""S33 -- Vector representation of the frame-fixing boost (lines 673-674).

With T = T_{gamma0} and  T gamma^J T^{-1} = Lambda_I^J gamma^I  (paper), the printed components are
  Lambda_0^0 = E0,  Lambda_ihat^0 = -E_ihat,  Lambda_0^ihat = eta^{ihat jhat} E_jhat,  Lambda_ihat^jhat = delta - E_ihat E_khat eta^{khat jhat}/(E0+1)
(all E = E^(n)).  Checks (exact, rational hyperboloid points and symbolic th):
  (a) extracted Lambda_I^J (trace decomposition) equals the printed components
  (b) Lambda_I^J E^(n)_J = delta^0_I
  (c) N T gamma_t T^{-1} = gamma^0  with gamma_t = E^(n)_I gamma^I / N
  (d) Lambda^K_L := eta^{KI} Lambda_I^J eta_{JL} is a proper orthochronous Lorentz matrix (Lambda^T eta Lambda = eta, det 1, Lambda^0_0 >= 1)
  (e) consistency with Sec. II A: Lambda^K_L = exp(lambda_IJ J^{IJ}/2)^K_L with lambda_0i = -theta_i (the same lambda as in T, S32)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S33", "Boost components Lambda_I^J of the frame fixing")
N = symbols("N", positive=True)
th = symbols("theta", positive=True)

def printed_Lambda(En):
    E0 = En[0]
    Lam = zeros(4)   # Lam[I, J] = Lambda_I^J
    Lam[0, 0] = E0
    for i in (1, 2, 3):
        Lam[i, 0] = -En[i]
        Lam[0, i] = eta[i, i] * En[i]
        for j in (1, 2, 3):
            Lam[i, j] = (1 if i == j else 0) - En[i] * En[j] * eta[j, j] / (E0 + 1)
    return Lam

def extracted_Lambda(T):
    Tinv = T.inv()
    Lam = zeros(4)   # T g^J T^-1 = Lam[I, J] g^I
    for J in IDX:
        A = (T * gamma[J] * Tinv).applyfunc(sp.simplify)
        for I in IDX:
            Lam[I, J] = sp.simplify((A * eta[I, I] * gamma[I]).trace() / 4)
        assert (A - sum((Lam[I, J] * gamma[I] for I in IDX), zeros(4))).applyfunc(sp.simplify) == zeros(4)
    return Lam

cases = [("17/8 point", hyperboloid_point()),
         ("5/4 generic dir", hyperboloid_point(Rational(5, 4), (Rational(2, 7), Rational(3, 7), Rational(6, 7)))),
         ("symbolic sh=sinh(th/2), u=(3/5,4/5,0)", hyperboloid_symbolic()[0])]
sh = hyperboloid_symbolic()[1]
for label, En in cases:
    Tinv, C = K_matrix(En, +1)
    T = Tinv.inv().applyfunc(sp.simplify)
    Lam = extracted_Lambda(T)
    L.check(f"[{label}] extracted Lambda_I^J = printed components", (Lam - printed_Lambda(En)).applyfunc(sp.simplify))
    L.check(f"[{label}] Lambda_I^J E^(n)_J = delta^0_I", (Lam * En - Matrix([1, 0, 0, 0])).applyfunc(sp.simplify))
    gamma_t = sum((En[I] * gamma[I] for I in IDX), zeros(4)) / N
    L.check(f"[{label}] N T gamma_t T^-1 = gamma^0", (N * T * gamma_t * Tinv - gamma[0]).applyfunc(sp.simplify))
    LamUD = eta * Lam * eta          # Lambda^K_L = eta^{KI} Lambda_I^J eta_{JL}
    L.check(f"[{label}] Lambda^T eta Lambda = eta", (LamUD.T * eta * LamUD - eta).applyfunc(sp.simplify))
    L.check(f"[{label}] det Lambda = 1, Lambda^0_0 = E0 >= 1", Matrix([sp.simplify(LamUD.det() - 1), sp.simplify(LamUD[0, 0] - En[0])]))
    L.check(f"[{label}] Lambda_I^J = (Lambda^{{-1}})^J_I", (Lam - LamUD.inv().T).applyfunc(sp.simplify))

# (e) Along the ray E^(n) = (cosh th, -sinh th u) the exponential is the solution of dLambda/dth = X Lambda, Lambda(0) = 1, with the
# constant generator X = (lambda_IJ J^{IJ}/2)/th, lambda_0i = -th u_i.  Lambda is taken from the printed components, confirmed in (a).
for u in ((Rational(3, 5), Rational(4, 5), 0), (Rational(2, 7), Rational(3, 7), Rational(6, 7))):
    LamUD = eta * printed_Lambda(Matrix([sp.cosh(th), *[-sp.sinh(th) * d for d in u]])) * eta

    def generator(sign):
        lam = zeros(4)
        for i in range(3):
            lam[0, i + 1], lam[i + 1, 0] = -sign * u[i], sign * u[i]
        return sum((lam[I, J] * J_vec(I, J) / 2 for I in IDX for J in IDX), zeros(4))

    L.check(f"[u={u}] Lambda = exp(lambda_IJ J^IJ/2) with lambda_0i = -theta_i: Lambda(0) = 1 and dLambda/dth = X Lambda",
            Matrix.vstack(LamUD.subs(th, 0) - I4, sp.diff(LamUD, th) - generator(+1) * LamUD))
    # cosh = 5/4, sinh = 3/4 at th = ln 2: an exact rational point, where a non-zero residual is decisive
    at_ln2 = lambda M: M.subs({sp.cosh(th): Rational(5, 4), sp.sinh(th): Rational(3, 4)})
    L.check(f"[u={u}] control: lambda_0i = +theta_i FAILS", not is_zero(at_ln2(sp.diff(LamUD, th) - generator(-1) * LamUD))
            and is_zero(at_ln2(sp.diff(LamUD, th) - generator(+1) * LamUD)))
L.finish()
