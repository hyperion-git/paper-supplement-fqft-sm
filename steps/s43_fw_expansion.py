"""S43 -- Foldy-Wouthuysen-like block diagonalization, Eq. (NR) (lines 843-856).

Formal noncommutative check.  Lagrangian density (kappa stripped):  Lag = psibar (-m c^2 + c E<->/2 + c O<->/2) psi,
with psibar E<-> psi := psibar E-> psi - psibar E<- psi  and same for O (symmetrized derivative, line 429/845).
Redefinition psi = exp(O->/(2mc)) psi',  psibar = psibar' exp(-O<-/(2mc)).  Right-acting operators (O->, E->) act on everything to
their right, left-acting (O<-, E<-) on everything to their left; both are treated as free noncommutative symbols so that a word
like psibar' O<- O<- O-> O-> psi' is an independent monomial.  Grading: E even, O odd (odd x odd = even).
Claims:
  (a) to O(1/m) the odd O(m^0) term cancels and the even part is  -m c^2 + c E<->/2 + (O<-^2 - 2 O<- O-> + O->^2)/(8m)
  (b) the remaining odd part at O(1/m) is a function of E and O (mixed E-O words), i.e. O' ~ f(E,O)/(m c^2) x (m c^2) ... suppressed by 1/m,
      and a second transformation with O'/(2mc) removes it while changing the even part only at O(1/m^2).
  (c) flat-space plane-wave check of the sign: for O = i hbar gamma^i d_i on psi' = u e^{i k.x}, the quadratic term gives -hbar^2 k^2/(2m) ubar u
      (Schroedinger kinetic energy enters L as -H), and with the extra gamma^0 of a naive O = i hbar gamma^0 gamma^i d_i it would flip sign.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S43", "FW-like expansion: Eq. (NR) to O(1/m)")
m, c, hbar = symbols("m c hbar", positive=True)
lam = symbols("lam")          # bookkeeping 1/m -> lam/m : expand in lam
OR, OL, ER, EL = sp.symbols("O_R O_L E_R E_L", commutative=False)   # O->, O<-, E->, E<-

def series_exp(Xop, order=2):
    return sum((Xop**k / sp.factorial(k) for k in range(order + 1)), sp.Integer(0))

# psi = exp(OR/(2mc)) psi', psibar = psibar' exp(-OL/(2mc)). Sandwich: L = psibar' [exp(-OL/2mc) (-mc^2 + c(ER - EL)/2 + c(OR - OL)/2) exp(OR/2mc)] psi'
# Since OL acts only to the left (on psibar') it must stand to the LEFT of everything; OR to the right. The bracket is an ordered word.
eL = series_exp(-lam * OL / (2 * m * c), 3)
eR = series_exp(lam * OR / (2 * m * c), 3)
core = -m * c**2 + c * (ER - EL) / 2 + c * (OR - OL) / 2
Lag = sp.expand(eL * core * eR)
# collect powers of lam; physical result at lam = 1 through order 1/m.  Terms of order lam^k carry m^{1-k}.
Lag = sp.expand(Lag.subs(lam, 1))
order_m1 = sp.expand(Lag.coeff(m, 1))                    # O(m)
order_m0 = sp.expand(Lag.coeff(m, 0))                    # O(1)
order_minv = sp.expand(Lag.coeff(m, -1))                 # O(1/m)
L.check("O(m^1): -m c^2 (mass term untouched)", sp.expand(order_m1 + c**2))
L.check("O(m^0): the odd term c(O-> - O<-)/2 is cancelled; left with c(E-> - E<-)/2", sp.expand(order_m0 - c * (ER - EL) / 2))
# split O(1/m) into pure-O words (even) and E-O mixed words (odd)
def is_pure_O(term):
    return not term.has(ER) and not term.has(EL)
pureO = sp.Add(*[t for t in sp.Add.make_args(order_minv) if is_pure_O(t)])
mixed = sp.Add(*[t for t in sp.Add.make_args(order_minv) if not is_pure_O(t)])
L.check("O(1/m) even part = (O<-^2 - 2 O<- O-> + O->^2)/(8m)", sp.expand(pureO - (OL**2 - 2 * OL * OR + OR**2) / 8))
L.note(f"O(1/m) odd remainder (coefficient of 1/m; E-O mixed words, i.e. O' ~ f(E,O)/(m c^2) x m c^2): {sp.factor(mixed)}")
L.check("the O(1/m) remainder consists only of E-O mixed (odd) words", all((t.has(ER) or t.has(EL)) and (t.has(OR) or t.has(OL)) for t in sp.Add.make_args(mixed)))
# second transformation: the odd remainder is an operator Q/m (Q built from E and O, order m^0). Removing it with
# psi' = exp(Q_R/(2 m^2 c)) psi'' must not change the even sector at O(1/m):
Q_R, Q_L = sp.symbols("Q_R Q_L", commutative=False)
core2 = -m * c**2 + c * (ER - EL) / 2 + c * (Q_R - Q_L) / (2 * m)
eL2 = series_exp(-Q_L / (2 * m**2 * c), 3); eR2 = series_exp(Q_R / (2 * m**2 * c), 3)
Lag2 = sp.expand(eL2 * core2 * eR2)
L.check("second step: O(1/m) odd term c(Q_R - Q_L)/(2m) is cancelled and nothing else appears at O(1/m)", sp.expand(Lag2.coeff(m, -1)) == 0)
L.check("second step: no new even (pure-Q) term at O(1/m); first Q^2 term at O(1/m^3)",
        all(not (t.has(Q_R) or t.has(Q_L)) or t.has(ER) or t.has(EL) for t in sp.Add.make_args(sp.expand(Lag2.coeff(m, -1)) + sp.expand(Lag2.coeff(m, -2)))))
L.note(f"second step, O(1/m^3) pure-Q part: {sp.factor(sp.Add(*[t for t in sp.Add.make_args(sp.expand(Lag2.coeff(m, -3))) if not (t.has(ER) or t.has(EL))]))}")

# (c) plane-wave sign check (exact)
k1, k2, k3 = symbols("k1 k2 k3", real=True)
kvec = (k1, k2, k3)
u = Matrix([1, 0, 0, 0])                          # positive-energy rest spinor, ubar u = 1
def quad_term(Omat_R, Omat_L):
    # psibar' (O_L^2 - 2 O_L O_R + O_R^2)/(8m) psi' with O_R -> matrix acting on u e^{ikx}: d_i -> i k_i ; O_L acting on ubar e^{-ikx}: d_i -> -i k_i (no extra minus sign, line 847)
    ub = (u.T * gamma[0])
    return sp.expand((ub * (Omat_L * Omat_L - 2 * Omat_L * Omat_R + Omat_R * Omat_R) * u)[0, 0] / (8 * m))
OmatR = i_unit * hbar * sum((gamma[i + 1] * (i_unit * kvec[i]) for i in range(3)), zeros(4))
OmatL = i_unit * hbar * sum((gamma[i + 1] * (-i_unit * kvec[i]) for i in range(3)), zeros(4))
q = quad_term(OmatR, OmatL)
L.check("flat plane wave: quadratic term = -hbar^2 k^2/(2m) (i.e. L ∋ -p^2/2m, Schroedinger kinetic energy)", sp.expand(q + hbar**2 * (k1**2 + k2**2 + k3**2) / (2 * m)))
OmatR2 = gamma[0] * OmatR; OmatL2 = gamma[0] * OmatL     # naive O = i hbar gamma^0 gamma^i d_i (control)
q2 = quad_term(OmatR2, OmatL2)
L.check("control: with a spurious gamma^0 in O (O = i hbar gamma^0 gamma^i d_i) the quadratic term flips sign to +hbar^2 k^2/(2m)", sp.expand(q2 - hbar**2 * (k1**2 + k2**2 + k3**2) / (2 * m)))
L.finish()
