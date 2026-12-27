"""S56b -- Is E_E = int d^3y eps_E conserved on Schwarzschild?  (Appendix A 1)

Claim: "In contrast, E_E itself is not conserved even for a = 0, owing to the spatially varying lapse N", whereas int d^3y H is conserved.

Exact setting.  For a = 0, S56 shows H = N eps_E with eps_E = chi^dag[-(i hbar c/2) alpha^k e^i_k d<->_i + m c^2 beta] chi
(alpha^k = g^0 g^k, beta = g^0), static diagonal frame e^r_1 = F(r), e^theta_2 = 1/r, e^phi_3 = 1/(r sin theta) (Schwarzschild:
F = N = sqrt(1 - r_S/r)), canonical anticommutator {chi_a(y), chi_b^dag(y')} = delta_ab delta^3(y - y') (Eq. (QuantAfterRed)) and inner
product int d^3y chi^dag chi (coordinate measure dr dtheta dphi).
 * int d^3y f eps_E = int d^3y chi^dag h_f chi  (up to a total derivative), with the one-particle operator
       h_f = -i hbar c alpha^k (f e^i_k d_i + (1/2) d_i(f e^i_k)) + f m c^2 beta.
 * For quadratic forms of a CAR field, [dGamma(A), dGamma(B)] = dGamma([A, B]) (plus at most a c-number Schwinger term after
   normal ordering), so  dE_E/dt = (i/hbar)[int H, E_E] = (i/hbar) dGamma([h_N, h_1])  (no explicit t-dependence: stationary).
 * Result tested here:  [h_N, h_1] = hbar^2 c^2 (G d_r + G'/2),  G = F^2 dN/dr,  i.e.
       dE_E/dt = -c^2 int d^3y chi^dag (1/2){G, p_r} chi,   p_r = -i hbar d_r;   Schwarzschild: G = r_S N/(2 r^2) > 0.
   Mode level: chi = f(r) e^{ikr} u (f real, u constant):  dE_E/dt = -c^2 hbar k int d^3y G f^2 u^dag u  != 0 for k != 0.
   Second route: classical Hamilton equations for H_cl = N W, W = sqrt(m^2c^4 + c^2(F^2 p_r^2 + p_th^2/r^2 + p_ph^2/(r^2 sin^2))):
       d(H_cl/N)/dt = {W, H_cl} = -c^2 F^2 N' p_r  (the Weyl symbol of the operator result).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # repository root (common.py)
from common import *   # noqa: F401,F403

L = Ledger("S56b","Schwarzschild: d E_E/dt = (i/hbar)[int N eps_E, E_E] = -c^2 int chi^dag {N^2 N', p_r}/2 chi != 0")
ii = sp.I
r, rS, hbar, c, m = symbols("r r_S hbar c m", positive=True)
th, ph, k = symbols("theta phi k", real=True)
Nf, Ff, ff = sp.Function("N")(r), sp.Function("F")(r), sp.Function("f")(r)
psi = Matrix([sp.Function(f"psi{q}")(r, th, ph) for q in range(4)])
chib = Matrix([[sp.Function(f"chib{q}")(r, th, ph) for q in range(4)]])     # chi^dag, treated as independent
alpha = [None] + [gamma[0] * gamma[q] for q in (1, 2, 3)]
beta = gamma[0]
coords = {1: r, 2: th, 3: ph}


def frame(Fr):
    return {1: Fr, 2: 1 / r, 3: 1 / (r * sp.sin(th))}


def h_op(f, v, e):
    """one-particle operator h_f acting on a spinor-valued function v."""
    out = f * m * c**2 * beta * v
    for q in (1, 2, 3):
        x = coords[q]
        out += -ii * hbar * c * alpha[q] * (f * e[q] * v.diff(x) + sp.diff(f * e[q], x) / 2 * v)
    return out


def zero(M):
    """exact zero test for expressions rational in symbols, undefined functions and their derivatives: cancel to a single
    fraction (polynomial arithmetic, a decision procedure for rational functions; not simplify)."""
    if hasattr(M, "applyfunc"):
        return all(zero(x) for x in M)
    return sp.cancel(sp.together(sp.expand(M))) == 0


def control(L, label, killed):
    """three-way mutation verdict (KILLED / SURVIVED; none of the controls here is blind by construction)."""
    verdict = "KILLED" if killed else "SURVIVED"
    L.check(f"control [{verdict}] {label}", killed)


e = frame(Ff)
# 1. int f eps_E = int chi^dag h_f chi + total derivative
for fl, fx in (("f(r)", ff), ("N(r)", Nf), ("1", sp.Integer(1))):
    feps = sum(((-(ii * hbar * c / 2)) * fx * e[q] * (chib * alpha[q] * psi.diff(coords[q]) - chib.diff(coords[q]) * alpha[q] * psi)[0, 0]
                for q in (1, 2, 3)), sp.Integer(0)) + fx * m * c**2 * (chib * beta * psi)[0, 0]
    dens = (chib * h_op(fx, psi, e))[0, 0]
    divJ = sum(sp.diff((ii * hbar * c / 2) * fx * e[q] * (chib * alpha[q] * psi)[0, 0], coords[q]) for q in (1, 2, 3))
    L.check(f"f = {fl}: f eps_E - chi^dag h_f chi = d_i[(i hbar c/2) f e^i_k chi^dag alpha^k chi]  (exact)", zero(feps - dens - divJ))

# 2. the commutator
Cpsi = h_op(Nf, h_op(1, psi, e), e) - h_op(1, h_op(Nf, psi, e), e)
G = Ff**2 * Nf.diff(r)
L.check("[h_N, h_1] = hbar^2 c^2 (G d_r + G'/2), G = F^2 N'  for arbitrary N(r), F(r)  (exact)",
        zero(Cpsi - hbar**2 * c**2 * (G * psi.diff(r) + G.diff(r) / 2 * psi)))
L.check("... the m c^2 beta cross terms cancel: d/dm [h_N, h_1] = 0", zero(Cpsi.diff(m)))
L.check("(i/hbar)[h_N, h_1] = -c^2 (1/2){G, p_r} with p_r = -i hbar d_r",
        zero((ii / hbar) * Cpsi - (-c**2) * ((G * (-ii * hbar) * psi.diff(r) + (-ii * hbar) * (G * psi).diff(r)) / 2)))
N0 = symbols("N_0", positive=True)
Cconst = h_op(N0, h_op(1, psi, e), e) - h_op(1, h_op(N0, psi, e), e)
L.check("constant lapse N = N_0: [h_N, h_1] = 0, i.e. E_E conserved -> the non-conservation is caused by d_r N", zero(Cconst))
control(L, "commutator formula with G = N' (missing F^2)", not zero(Cpsi - hbar**2 * c**2 * (Nf.diff(r) * psi.diff(r) + Nf.diff(r, 2) / 2 * psi)))
control(L, "commutator formula with the opposite sign", not zero(Cpsi + hbar**2 * c**2 * (G * psi.diff(r) + G.diff(r) / 2 * psi)))

# 3. Schwarzschild
NS = sp.sqrt(1 - rS / r)
GS = (NS**2 * NS.diff(r))
L.check("Schwarzschild (F = N = sqrt(1 - r_S/r)): G = N^2 N' = r_S N/(2 r^2), positive for r > r_S", zero(GS - rS * NS / (2 * r**2)))
eS = frame(NS)
CS = h_op(NS, h_op(1, psi, eS), eS) - h_op(1, h_op(NS, psi, eS), eS)
wS = symbols("w", positive=True)                       # impose sqrt(1 - r_S/r) = w after differentiating: r_S = r (1 - w^2)
resS = (CS - hbar**2 * c**2 * (GS * psi.diff(r) + GS.diff(r) / 2 * psi)).applyfunc(lambda x: x.subs(rS, r * (1 - wS**2)))
L.check("Schwarzschild explicitly (sqrt(1 - r_S/r) = w imposed): [h_N, h_1] = hbar^2 c^2 (G d_r + G'/2), and [h_N, h_1] != 0",
        zero(resS) and not zero(CS.applyfunc(lambda x: x.subs(rS, r * (1 - wS**2)))))

# 4. mode level
u = Matrix(symbols("u0:4"))
ub = Matrix([[symbols(f"ub{q}") for q in range(4)]])
chi_m = ff * sp.exp(ii * k * r) * u
chib_m = ff * sp.exp(-ii * k * r) * ub
Gs = sp.Function("G")(r)
anti = (Gs * (-ii * hbar) * chi_m.diff(r) + (-ii * hbar) * (Gs * chi_m).diff(r)) / 2
dens_m = (chib_m * anti)[0, 0]
uu = (ub * u)[0, 0]
L.check("chi = f(r) e^{ikr} u: chi^dag (1/2){G, p_r} chi = hbar k G f^2 u^dag u - (i hbar/2) d_r(G f^2) u^dag u  (exact)",
        zero(dens_m - (hbar * k * Gs * ff**2 * uu - (ii * hbar / 2) * sp.diff(Gs * ff**2, r) * uu)))
L.note("=> dE_E/dt = -c^2 hbar k int d^3y G f^2 u^dag u: non-zero for any k != 0 (G > 0 outside the horizon); ingoing packets (k < 0) "
       "gain Eulerian energy (blueshift), outgoing ones lose it.  For an eigenmode of h_N the expectation of [h_N, h_1] vanishes, so "
       "the statement is operator-level / for non-stationary states.")

# 5. classical cross-check (second route)
pr, pth, pph = symbols("p_r p_theta p_phi", real=True)
W = sp.sqrt(m**2 * c**4 + c**2 * (Ff**2 * pr**2 + pth**2 / r**2 + pph**2 / (r**2 * sp.sin(th)**2)))
Hcl = Nf * W
q_p = [(r, pr), (th, pth), (ph, pph)]
PB = sum(sp.diff(W, q) * sp.diff(Hcl, p) - sp.diff(W, p) * sp.diff(Hcl, q) for q, p in q_p)
L.check("classical: d(H_cl/N)/dt = {W, N W}_PB = -c^2 F^2 N' p_r (Weyl symbol of the operator result)", zero(PB + c**2 * Ff**2 * Nf.diff(r) * pr))
L.finish()
