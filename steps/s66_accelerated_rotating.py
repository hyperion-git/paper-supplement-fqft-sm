"""S66 -- Accelerated and rotating observer in flat spacetime: geometry, frames, K, exact Hamiltonian density.
Background of the example "Accelerated and rotating observer" of Sec. IV D, S67 contains its non-relativistic limit, Eq. (InertialNR).  Generalizes S63 (a = 0).

Setting: inertial coordinates X^A (X^0 = cT); observer worldline z(t) (proper time t), orthonormal frame F = (u/c, e_1, e_2, e_3)
transported by dF/dt = F M(t):   d(u/c)/dt = (a^k/c) e_k,   de_i/dt = (a_i/c)(u/c) + eps_{jik} Omega^j e_k   (= Omega x e_i);
a^i, Omega^i are TRIAD components (along e_i).  Embedding X = z(t) + y^i e_i(t), world coordinates x^mu = (ct, y^i), foliation
t(x) = x^0/c.  Scaled rational data: a = c^2 alpha, Omega = c omega (alpha, omega rational 1/length; orders in 1/c stay explicit).

Claims:
 (a) g_00 = N^2 - (Omega x y)^2/c^2, g_0i = -(Omega x y)_i/c, g_ij = -delta_ij EXACTLY, N = 1 + a.y/c^2; derived from the embedding
     with generic functions a(t), Omega(t); flat (constant generic a, Omega symbolic in y; time-dependent at rational jets).
 (b) N, N^(y)i = (Omega x y)^i/c, sqrt(-g) = N, h_ij = -delta; Eulerian Cartesian vierbein => K = 1; co-moving vierbein => K = pure boost
     of rapidity artanh(|Omega x y|/(cN)) directed along -(Omega x y); regularity (N = 0, light-cylinder surface |Omega x y| = cN).
 (c) H = N eps_E - Omega.(L+S) = sym chi^dag[(1/2){N, c alpha.p} + beta N m c^2 - Omega.(L+S)]chi, pointwise, off shell, all orders in
     a, Omega; omega table (boost part a_j/c^2 = d_j N drops); time-dependent a(t), Omega(t); gauge field.
Method: S63 machinery (copied, importing a step executes it): exact coefficient matrices (P, Q, R) of the off-shell first-order bilinear
     sum_mu chi^dag P_mu d_mu chi + sum_mu (d_mu chi^dag) Q_mu chi + chi^dag R chi,   x^0 = ct;
symbolic metric / vierbeins in y, exact jets at rational points; rational-function zero tests by numer(together(.)) expanded;
no simplify, no floats, no nsimplify.  Independent oracle: inertial Dirac Lagrangian x |det dX/dx| (= N) with a spinor transformation
fixed only by the Clifford condition S^-1 gamma^A S = F^A_J gamma^J (no Christoffel, no spin-connection code).  Controls three-way.
"""
import os
import sys
import time

T0 = time.time()
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets53 import Ledger3                                               # noqa: E402  (puts the repository root on sys.path)
from common import (gamma, eta, IDX, I4, comm, dagger, VierbeinJet, christoffel, Gamma_spinor, spin_connection_paper,  # noqa: E402
                    K_matrix, sigma_x, sigma_y, sigma_z)
import sympy as sp                                                        # noqa: E402
from sympy import Matrix, Rational, zeros, eye, symbols, sqrt, I as iu    # noqa: E402
from sympy.core.function import AppliedUndef                              # noqa: E402

L = Ledger3("S66", "accelerated + rotating frame: exact metric, flatness, K, H = N eps_E - Omega.(L+S), oracle, time dependence")

hbar, c, m = symbols("hbar c m", positive=True)
q = symbols("q", real=True)
x0, y1, y2, y3 = symbols("x0 y1 y2 y3", real=True)
Y = (y1, y2, y3)
coords = [x0, y1, y2, y3]
SP = (1, 2, 3)
g0m = gamma[0]
beta = g0m
alpha_D = [None] + [g0m * gamma[k] for k in SP]
Sig = [None] + [sp.diag(s_, s_) for s_ in (sigma_x, sigma_y, sigma_z)]
Z4 = zeros(4)
LC = sp.LeviCivita


# ============================================================================= helpers
def Z(x):
    """Exact zero test: scalar / Matrix / list; rational functions via numer(together(.)) expanded."""
    if isinstance(x, (list, tuple)):
        return all(Z(w_) for w_ in x)
    if hasattr(x, "applyfunc"):
        return all(Z(w_) for w_ in x)
    x = sp.sympify(x)
    if x == 0:
        return True
    return sp.expand(sp.numer(sp.together(sp.expand(x)))) == 0


def d(mu, f):
    if hasattr(f, "applyfunc"):
        return f.applyfunc(lambda w_: d(mu, w_))
    return sp.diff(f, coords[mu])


def cross(u, v):
    return Matrix([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])


def frame(col0, legs):
    E = zeros(4)
    E[:, 0] = col0
    for k in range(3):
        E[:, k + 1] = legs[k]
    return E


def vec4(a0, v3):
    return Matrix([a0, *list(v3)])


def metric_of(al, om):
    """Claimed metric (x^0 = ct) and its inverse for scaled data alpha = a/c^2, omega = Omega/c (3-vectors, any expressions)."""
    Yv = Matrix(Y)
    Nf = 1 + (al.T * Yv)[0, 0]
    w = cross(om, Yv)                                             # (Omega x y)/c
    gm = zeros(4)
    gi = zeros(4)
    gm[0, 0] = Nf**2 - (w.T * w)[0, 0]
    gi[0, 0] = 1 / Nf**2
    for i in range(3):
        gm[0, i + 1] = gm[i + 1, 0] = -w[i]
        gm[i + 1, i + 1] = -1
        gi[0, i + 1] = gi[i + 1, 0] = -w[i] / Nf**2
        for j in range(3):
            gi[i + 1, j + 1] = -(1 if i == j else 0) + w[i] * w[j] / Nf**2
    return gm, gi, Nf, w


def riemann_list(gm, gi, pt=None):
    Gm = christoffel(gm, gi, coords)
    out = []
    for r_ in IDX:
        for s_ in IDX:
            for a_ in IDX:
                for b_ in range(a_ + 1, 4):                       # antisymmetric in (a, b): 96 independent slots of 256
                    val = (sp.diff(Gm[r_][b_][s_], coords[a_]) - sp.diff(Gm[r_][a_][s_], coords[b_])
                           + sum(Gm[r_][a_][l_] * Gm[l_][b_][s_] - Gm[r_][b_][l_] * Gm[l_][a_][s_] for l_ in IDX))
                    out.append(val if pt is None else pt(val))
    return out


class Pt:
    """Evaluation point: y values, and (time-dependent case) values for the functions and their x0-derivatives."""

    def __init__(self, label, y, fvals=None):
        self.label = label
        self.vals = {y1: y[0], y2: y[1], y3: y[2]}
        self.fvals = fvals or {}

    def __call__(self, x):
        x = x if hasattr(x, "xreplace") else sp.sympify(x)
        if self.fvals:
            ders = sorted(x.atoms(sp.Derivative), key=lambda dv: -dv.derivative_count)
            x = x.xreplace({dv: self.fvals[dv] for dv in ders})
            x = x.xreplace({fn: self.fvals[fn] for fn in x.atoms(AppliedUndef)})
        return x.xreplace(self.vals)


# ============================================================================= (a) embedding and metric
print("  --- (a) metric from the embedding (generic a(t), Omega(t)), flatness")
alf = Matrix([sp.Function(f"al{k}")(x0) for k in SP])          # a_k(t)/c^2   at t = x0/c
omf = Matrix([sp.Function(f"om{k}")(x0) for k in SP])          # Omega_k(t)/c


def generator(al, om, osign=1, fw=1):
    """M[K, J] of dF/dt = F M in the frame basis (u/c, e1, e2, e3), with a = c^2 al, Omega = c om.
    osign = -1: opposite rotation sense (control); fw = 0: Fermi-Walker term (a_i/c^2) u omitted from de_i/dt (control)."""
    a_ = [c**2 * al[k] for k in range(3)]
    O_ = [c * om[k] for k in range(3)]
    M = zeros(4)
    for k in range(3):
        M[k + 1, 0] = a_[k] / c
        M[0, k + 1] = fw * a_[k] / c
        for i in range(3):
            M[k + 1, i + 1] = osign * sum(LC(j + 1, i + 1, k + 1) * O_[j] for j in range(3))
    return M


def metric_from_embedding(M):
    """X = z + F Y, dz/dt = c F e_0:  dX/dt = F (c e_0 + M Y), dX/dy^i = F e_i, F^T eta F = eta  =>  g = J^T eta J (frame components),
    then x^0 = ct: g_00 = G_tt/c^2, g_0i = G_ti/c."""
    Yf = Matrix([0, *Y])
    Jt = Matrix([c, 0, 0, 0]) + M * Yf
    Jfr = Matrix.hstack(Jt, *[Matrix([0] + [1 if b == i else 0 for b in range(3)]) for i in range(3)])
    G = Jfr.T * eta * Jfr
    gx = G.copy()
    gx[0, 0] = G[0, 0] / c**2
    for i in SP:
        gx[0, i] = gx[i, 0] = G[0, i] / c
    return gx, Jfr


Mf = generator(alf, omf)
L.check("generator in so(1,3): eta M antisymmetric (frame stays orthonormal, F^T eta F = eta), generic a(t), Omega(t)",
        Z(eta * Mf + (eta * Mf).T))
g_emb, Jfr_f = metric_from_embedding(Mf)
g_f, gi_f, N_f, w_f = metric_of(alf, omf)
L.check("embedding => g_00 = (1 + a.y/c^2)^2 - (Omega x y)^2/c^2, g_0i = -(Omega x y)_i/c, g_ij = -delta_ij EXACTLY "
        "(all orders in y, a, Omega; generic functions a(t), Omega(t) -- constancy never used)", Z(g_emb - g_f))
L.check("claimed inverse: g g^-1 = 1 with g^00 = 1/N^2, g^0i = -(Omega x y)^i/(c N^2), g^ij = -delta + (Omega x y)^i (Omega x y)^j/(c^2 N^2)",
        Z(g_f * gi_f - eye(4)))
L.check("det g = -N^2  =>  sqrt(-g) = N (N > 0);  det(dX/dx) = N (frame Jacobian over (ct, y))",
        Z(g_f.det() + N_f**2) and Z(Jfr_f.det() / c - N_f))
L.control("transport with the opposite rotation sense reproduces the claimed g_0i", Z(metric_from_embedding(generator(alf, omf, osign=-1))[0] - g_f))
L.control("Fermi-Walker term (a_i/c^2) u omitted from de_i/dt: generator still in so(1,3)", Z(eta * generator(alf, omf, fw=0) + (eta * generator(alf, omf, fw=0)).T))
L.control("Fermi-Walker term omitted: metric still the claimed one", Z(metric_from_embedding(generator(alf, omf, fw=0))[0] - g_f))

# constant generic data (a not parallel to Omega, no zero components)
al_c = Matrix([Rational(1, 5), Rational(-2, 7), Rational(1, 3)])
om_c = Matrix([Rational(2, 9), Rational(1, 4), Rational(-3, 10)])
L.check(f"generic data: alpha = a/c^2 = {list(al_c)}, omega = Omega/c = {list(om_c)}, alpha x omega != 0 (a not parallel to Omega)",
        not Z(cross(al_c, om_c)))
g_c, gi_c, N_c, w_c = metric_of(al_c, om_c)
t1 = time.time()
R_c = riemann_list(g_c, gi_c)
L.check(f"flatness, constant generic a, Omega: all Riemann components R^rho_(sigma mu nu) = 0, symbolic in y (96 slots x antisymmetry = 256) "
        f"[{time.time() - t1:.0f} s]", Z(R_c))


def mutated(g00):
    gm = g_c.copy()
    gm[0, 0] = g00
    return gm, gm.inv()


PR1 = Pt("R1", (Rational(2, 3), Rational(-1, 2), Rational(3, 4)))
gm_b, gi_b = mutated(N_c - (w_c.T * w_c)[0, 0])
L.control("[R1] lapse without the square, g_00 = N - (Omega x y)^2/c^2: flat", Z(riemann_list(gm_b, gi_b, PR1)))
gm_b, gi_b = mutated(1 + 2 * (al_c.T * Matrix(Y))[0, 0] - (w_c.T * w_c)[0, 0])
L.control("[R1] linearized lapse, g_00 = 1 + 2 a.y/c^2 - (Omega x y)^2/c^2: flat", Z(riemann_list(gm_b, gi_b, PR1)))
gm_b, gi_b = mutated(N_c**2 + (w_c.T * w_c)[0, 0])
L.control("[R1] centrifugal sign flipped, g_00 = N^2 + (Omega x y)^2/c^2: flat", Z(riemann_list(gm_b, gi_b, PR1)))
g_s, gi_s, _, _ = metric_of(al_c, -om_c)
L.control("g_0i sign flipped (= the metric of -Omega): still flat (sign of Omega fixed by the embedding check, not by flatness)",
          Z(riemann_list(g_s, gi_s, PR1)), expect="NOT DISCRIMINATING")
g_s, gi_s, _, _ = metric_of(2 * al_c, om_c)
L.control("N = 1 + 2 a.y/c^2 (= the metric of 2a): still flat", Z(riemann_list(g_s, gi_s, PR1)), expect="NOT DISCRIMINATING")

# time-dependent: symbolic Riemann with functions, frozen at rational jets (values and first/second derivatives independent)
t1 = time.time()
R_f = riemann_list(g_f, gi_f)


def fjet(seed):
    import random
    rng = random.Random(seed)
    vals = {}
    for k in range(3):
        for fn in (alf[k], omf[k]):
            vals[fn] = Rational(rng.choice((-7, -5, -3, -2, 2, 3, 5, 7)), rng.choice((3, 4, 5, 7, 9)))
            vals[sp.Derivative(fn, x0)] = Rational(rng.choice((-7, -5, -3, -2, 2, 3, 5, 7)), rng.choice((3, 4, 5, 7, 9)))
            vals[sp.Derivative(fn, (x0, 2))] = Rational(rng.choice((-7, -5, -3, -2, 2, 3, 5, 7)), rng.choice((3, 4, 5, 7, 9)))
    return vals


TJ = [Pt("TJ1", (Rational(1, 3), Rational(2, 5), Rational(-1, 2)), fjet(11)),
      Pt("TJ2", (Rational(-3, 4), Rational(1, 6), Rational(2, 7)), fjet(12)),
      Pt("TJ3", (Rational(5, 8), Rational(-2, 3), Rational(1, 9)), fjet(13))]
for P in TJ:
    L.check(f"[{P.label}] flatness, time-dependent a(t), Omega(t): all Riemann components = 0 at a rational jet with independent "
            f"a, a', a'', Omega, Omega', Omega''", Z([P(r_) for r_ in R_f]))
print(f"  [time] (a) done at {time.time() - T0:.0f} s")

# ============================================================================= (b) ADM data, Eulerian and co-moving vierbeins, K
print("  --- (b) ADM data, Eulerian Cartesian vierbein (K = 1), co-moving vierbein (pure boost), regularity")


def adm(gm, gi, Nf):
    dct = Matrix([1, 0, 0, 0])
    n_lo = Nf * dct
    n_up = gi * n_lo
    tau = Matrix([1, 0, 0, 0])
    Nsh = tau - Nf * n_up
    return dct, n_lo, n_up, tau, Nsh


for tag, (gm, gi, Nf, w) in (("constant", (g_c, gi_c, N_c, w_c)), ("time-dependent", (g_f, gi_f, N_f, w_f))):
    dct, n_lo, n_up, tau, Nsh = adm(gm, gi, Nf)
    L.check(f"{tag}: lapse (g^mu nu d_mu ct d_nu ct)^(-1/2) = |N|, N = 1 + a.y/c^2 (N > 0 assumed); n_mu = N delta^0_mu, n.n = 1",
            Z((dct.T * gi * dct)[0, 0] - 1 / Nf**2) and Z((n_lo.T * n_up)[0, 0] - 1))
    L.check(f"{tag}: n^mu = (1/N, -(Omega x y)/(c N)); tau = delta_0; N^mu = tau - N n = (0, (Omega x y)/c): N^(y)i = +(Omega x y)^i/c; "
            f"n_mu N^mu = 0; = constant-time formula (0, -N^2 g^(i0))",
            Z(n_up - vec4(1 / Nf, -w / Nf)) and Z(Nsh - vec4(0, w)) and Z((n_lo.T * Nsh)[0, 0])
            and Z(Matrix([0, *[-Nf**2 * gi[i, 0] for i in SP]]) - Nsh))
    h_lo = gm - n_lo * n_lo.T
    h_up = gi - n_up * n_up.T
    L.check(f"{tag}: h^(y)_ij = h^(y)ij = -delta_ij (flat slices: hyperplanes orthogonal to u(t))", Z(h_lo[1:, 1:] + eye(3)) and Z(h_up[1:, 1:] + eye(3)))
    L.control(f"{tag}: shift with the opposite sign", Z(Nsh - vec4(0, -w)))
Npos = symbols("Npos", positive=True)
L.check("rescaling factor of K: (-g)^(-1/4) sqrt(N) = (N^2)^(-1/4) N^(1/2) = 1 identically for N > 0", sp.expand((Npos**2)**Rational(-1, 4) * sqrt(Npos) - 1) == 0)

dct, n_lo_c, n_up_c, tau_c, Nsh_c = adm(g_c, gi_c, N_c)
E_eul = frame(n_up_c, [vec4(0, Matrix([1 if b == k else 0 for b in range(3)])) for k in range(3)])
L.check("Eulerian Cartesian vierbein E_0 = n, E_ihat = d/dy^i: E eta E^T = g^-1 (symbolic)", Z(E_eul * eta * E_eul.T - gi_c))
En_eul = (E_eul.T * n_lo_c)
Km2_eul = N_c * g0m * sum((En_eul[I_] * gamma[I_] for I_ in IDX), Z4) / N_c   # sqrt(-g) gamma^0 gamma_t, gamma_t = E^(n)_I gamma^I / N
L.check("Eulerian: E^(n)_I = n_mu E^mu_I = (1, 0, 0, 0)  =>  K^-2 = sqrt(-g) gamma^0 gamma_t = 1, positive root K = 1 "
        "(rescaling (-g)^(-1/4) sqrt(N) = 1 and boost = 1: identity redefinition, chi = psi)",
        Z(En_eul - Matrix([1, 0, 0, 0])) and Z(Km2_eul - I4))
# co-moving vierbein: pure boost of the Eulerian Cartesian frame along beta = (Omega x y)/(c N)
bvec = w_c / N_c
b2 = (bvec.T * bvec)[0, 0]
gam = 1 / sqrt(1 - b2)
B = eye(4)
B[0, 0] = gam
for i in range(3):
    B[0, i + 1] = B[i + 1, 0] = gam * bvec[i]
    for j in range(3):
        B[i + 1, j + 1] = (1 if i == j else 0) + (gam - 1) * bvec[i] * bvec[j] / b2
E_cm = E_eul * B
# rational point with gamma = 17/8 (rational C^+) and rational |Omega x y|: choose w perp omega with |w| rational, y = (w x om)/|om|^2 + lam om
wv = Matrix([2, 1, 2]) * Rational(255, 64) / 3                   # |w| = 255/64
om_cm = cross(wv, Matrix([1, 0, 0]))                           # perpendicular to w
om_cm = om_cm / 7 + cross(wv, Matrix([0, 1, 0])) / 11
assert Z((om_cm.T * wv)[0, 0])
lam_ = Rational(2, 3)
ycm = cross(wv, om_cm) / (om_cm.T * om_cm)[0, 0] + lam_ * om_cm
assert Z(cross(om_cm, ycm) - wv)
Ncm = Rational(17, 15) * Rational(255, 64)                       # N = |w|/beta, beta = 15/17  -> N = 289/64
d_ = Matrix([Rational(3, 5), Rational(-1, 4), Rational(2, 7)])
al_cm = d_ * (Ncm - 1) / (d_.T * ycm)[0, 0]
assert Z(1 + (al_cm.T * ycm)[0, 0] - Ncm)
g_cm, gi_cm, N_cm, w_cm = metric_of(al_cm, om_cm)
dct, n_lo_cm, n_up_cm, tau_cm, Nsh_cm = adm(g_cm, gi_cm, N_cm)
E_eul_cm = frame(n_up_cm, [vec4(0, Matrix([1 if b == k else 0 for b in range(3)])) for k in range(3)])
bv = w_cm / N_cm
b2v = (bv.T * bv)[0, 0]
gv = 1 / sqrt(1 - b2v)
Bm = eye(4)
Bm[0, 0] = gv
for i in range(3):
    Bm[0, i + 1] = Bm[i + 1, 0] = gv * bv[i]
    for j in range(3):
        Bm[i + 1, j + 1] = (1 if i == j else 0) + (gv - 1) * bv[i] * bv[j] / b2v
E_cmv = E_eul_cm * Bm
PC = Pt(f"PC (y = {list(ycm)}, |Omega x y|/c = 255/64, N = 289/64, beta = 15/17)", tuple(ycm))
L.check(f"[PC] data: alpha = {list(al_cm)}, omega = {list(om_cm)} (generic, alpha x omega != 0); |w| = 255/64, N = 289/64",
        not Z(cross(al_cm, om_cm)) and Z(PC((w_cm.T * w_cm)[0, 0]) - Rational(255, 64)**2) and Z(PC(N_cm) - Ncm))


def jet(Esym, P):
    return VierbeinJet(P(Esym), [P(d(mu, Esym)) for mu in IDX])


def nabla_gamma(V, om):
    Gs = Gamma_spinor(om, +1)
    return [V.dgam[mu][nu] + sum((V.Gam[nu][mu][s] * V.gam[s] for s in IDX), Z4) + comm(Gs[mu], V.gam[nu]) for mu in IDX for nu in IDX]


def invariants(tag, Esym, P, gm, gi, slot_control=False):
    V = jet(Esym, P)
    ok_e = Z(V.e0.T * V.E0 - eye(4))
    ok_g = Z(V.g0 - P(gm)) and all(Z(V.dg[mu] - P(d(mu, gm))) for mu in IDX) and Z(V.E0 * eta * V.E0.T - P(gi))
    ok_a = all(Z(V.om[mu][a_][b_] + V.om[mu][b_][a_]) for mu in IDX for a_ in IDX for b_ in IDX)
    ok_n = Z(nabla_gamma(V, V.om))
    L.check(f"[{P.label.split(' ')[0]}] {tag}: e^T E = 1; jets reproduce (g, dg), g^-1; omega antisymmetric; nabla_mu gamma^nu = 0 (16)",
            ok_e and ok_g and ok_a and ok_n)
    if slot_control:
        L.control(f"[{P.label.split(' ')[0]}] {tag}: nabla gamma = 0 with the alternative slot-I omega",
                  Z(nabla_gamma(V, V.spin_connection(V.E0, V.dE, slot="I"))))
    return V


Vcm = invariants("co-moving vierbein (pure boost of the Eulerian Cartesian frame)", E_cmv, PC, g_cm, gi_cm, slot_control=True)
L.check("[PC] E_cm^mu_0 = tau^mu/|tau|, |tau| = sqrt(g_00) = sqrt(N^2 - (Omega x y)^2/c^2) = N/gamma",
        Z(PC(E_cmv[:, 0]) - PC(tau_cm) / sqrt(PC(g_cm[0, 0]))))
En = (Vcm.E0.T * PC(n_lo_cm)).applyfunc(sp.expand)
L.check(f"[PC] E^(n)_I = (gamma, gamma beta^i) = {list(En)}, gamma = 17/8, beta = (Omega x y)/(c N)",
        Z(En - Matrix([Rational(17, 8), *(Rational(17, 8) * PC(bv))])))
ntau = sum(n_lo_cm[mu] * tau_cm[mu] for mu in IDX)
w2_cm = (w_cm.T * w_cm)[0, 0]
ratzero = lambda z: sp.expand(sp.numer(sp.together(z))) == 0
L.check("any co-moving vierbein, symbolic in y: (E^(n)_0)^2 = (n_mu tau^mu)^2/(g_ab tau^a tau^b) = 1/(1 - |Omega x y|^2/(c N)^2), i.e. "
        "cosh(theta) with rapidity theta = artanh(|Omega x y|/(c N))", ratzero(ntau**2 / (tau_cm.T * g_cm * tau_cm)[0, 0] - 1 / (1 - w2_cm / N_cm**2)))
L.control("the same without the lapse in the denominator: 1/(1 - |Omega x y|^2/c^2)",
          ratzero(ntau**2 / (tau_cm.T * g_cm * tau_cm)[0, 0] - 1 / (1 - w2_cm)))
Kf, Cp = K_matrix(En, +1)
Km2 = PC(N_cm) * g0m * sum((En[I_] * gamma[I_] for I_ in IDX), Z4) / PC(N_cm)        # sqrt(-g) gamma^0 gamma_t, gamma_t = E^(n)_I gamma^I/N
L.check(f"[PC] K = (-g)^(-1/4) sqrt(N) C^+_I gamma^0 gamma^I = C^+_I gamma^0 gamma^I (rescaling 1) solves K K^-2 K = 1, K Hermitian; C^+ = {Cp}",
        Z(Kf * Km2 * Kf - I4) and Z(Kf - dagger(Kf)))
vhat = PC(w_cm) / Rational(255, 64)
eth = Rational(4)                                               # e^|theta| = sqrt((1+beta)/(1-beta)) = 4 for beta = 15/17
Texp = (sqrt(eth) + 1 / sqrt(eth)) / 2 * I4 - (sqrt(eth) - 1 / sqrt(eth)) / 2 * sum((vhat[k] * g0m * gamma[k + 1] for k in range(3)), Z4)
L.check("[PC] T^-1 = exp(theta_ihat gamma^0 gamma^ihat/2) with theta_ihat = -artanh(15/17) (Omega x y)^i/|Omega x y| (|theta| = ln 4): "
        "boost directed along -(Omega x y), = Sec. III direction -E^(n)_ihat/E^(n)",
        Z(Texp - Kf) and Z((eth - 1 / eth) / (eth + 1 / eth) - Rational(15, 17)))
Tflip = (sqrt(eth) + 1 / sqrt(eth)) / 2 * I4 + (sqrt(eth) - 1 / sqrt(eth)) / 2 * sum((vhat[k] * g0m * gamma[k + 1] for k in range(3)), Z4)
L.control("[PC] boost along +(Omega x y) solves the defining equation", Z(Tflip * Km2 * Tflip - I4))


def M_printed(En_):
    E0 = En_[0]
    Lam = zeros(4)
    Lam[0, 0] = E0
    for i in SP:
        Lam[i, 0] = -En_[i]
        Lam[0, i] = eta[i, i] * En_[i]
        for j in SP:
            Lam[i, j] = (1 if i == j else 0) - En_[i] * En_[j] * eta[j, j] / (E0 + 1)
    return Lam.T


chiE = (Vcm.E0 * M_printed(En)).applyfunc(sp.expand)
L.check("[PC] boosted vierbein chiE = E_cm Lambda (Sec. III) = Eulerian Cartesian frame (n, d/dy^1, d/dy^2, d/dy^3): no Wigner rotation for the "
        "pure-boost co-moving legs", Z(chiE - PC(E_eul_cm)))
# K symbolic in y (rational form C0 (1 - E_i gamma^0 gamma^i/(gamma+1))) for the seam with derivatives of K
Esym_n = Matrix([gv, *(gv * bv)])
Ksym = sqrt((gv + 1) / 2) * (I4 - sum((Esym_n[k] * g0m * gamma[k] for k in SP), Z4) / (gv + 1))
L.check("[PC] rational form of K equals K_matrix (Sec. III)", Z(PC(Ksym) - Kf))


class Bil:
    """sum_mu chi^dag P[mu] d_mu chi + sum_mu (d_mu chi^dag) Q[mu] chi + chi^dag R chi   (copied from S63)."""

    def __init__(self, P=None, Q=None, R=None):
        self.P = [P[k] if P is not None else Z4 for k in IDX]
        self.Q = [Q[k] if Q is not None else Z4 for k in IDX]
        self.R = R if R is not None else Z4

    def __add__(self, o):
        return Bil([a + b for a, b in zip(self.P, o.P)], [a + b for a, b in zip(self.Q, o.Q)], self.R + o.R)

    def __sub__(self, o):
        return self + (-1) * o

    def __rmul__(self, s):
        return Bil([s * a for a in self.P], [s * a for a in self.Q], s * self.R)

    def zero(self):
        return Z(self.P) and Z(self.Q) and Z(self.R)

    def transform(self, M0, dM):
        Md = dagger(M0)
        P = [Md * self.P[k] * M0 for k in IDX]
        Q = [Md * self.Q[k] * M0 for k in IDX]
        R = Md * self.R * M0 + sum((Md * self.P[k] * dM[k] + dagger(dM[k]) * self.Q[k] * M0 for k in IDX), Z4)
        return Bil(P, Q, R)


def same(A, B_):
    return (A - B_).zero()


def bil_gamma(X, Gs, A=None):
    R = g0m * sum((X[k] * Gs[k] + Gs[k] * X[k] for k in IDX), Z4)
    if A is not None:
        R = R + sum((2 * iu * q * A[k] / hbar * g0m * X[k] for k in IDX), Z4)
    return Bil([g0m * X[k] for k in IDX], [-g0m * X[k] for k in IDX], R)


def bil_R(Rm):
    return Bil(R=Rm)


SCHR = Bil([iu * hbar * c / 2 * I4, Z4, Z4, Z4], [-iu * hbar * c / 2 * I4, Z4, Z4, Z4])     # (i hbar/2) chi^dag d<->_t chi


def bil_sym(Mk, R0):
    """(1/2)[chi^dag (h chi) + (h chi)^dag chi],  h = sum_k Mk[k] (-i hbar d_k) + R0."""
    return Bil([Z4] + [-iu * hbar / 2 * Mk[k] for k in range(3)], [Z4] + [iu * hbar / 2 * dagger(Mk[k]) for k in range(3)], (R0 + dagger(R0)) / 2)


def bil_one(Mk, R0):
    return Bil([Z4] + [-iu * hbar * Mk[k] for k in range(3)], None, R0)


def bil_div(Wk, divW):
    return Bil([Z4] + list(Wk), [Z4] + list(Wk), divW)


def lag_cov(V, Gs, pref, A=None):
    return pref * (bil_gamma([(iu * hbar * c / 2) * V.gam[mu] for mu in IDX], Gs, A) + bil_R(-m * c**2 * g0m))


def lag_adm(V, Gs, N0, A=None):
    """Eq. (LagAfterADM), tau = delta_0, d_i x = delta_i: chibar[(i hbar c/2)(gamma^0 D<->_0 + N gamma_chi^i D<->_i) - N m c^2] chi."""
    X = [(iu * hbar * c / 2) * g0m] + [(iu * hbar * c / 2) * N0 * V.gam[i] for i in SP]
    return bil_gamma(X, Gs, A) + bil_R(-N0 * m * c**2 * g0m)


def eps_after(V, Gs, A=None):
    """Eq. (EnergyAfterRed): chibar[-(i hbar c/2) chiE^i_k gamma^k Dfrak<->_i + m c^2] chi."""
    X = [Z4] + [-(iu * hbar * c / 2) * sum((V.E0[i, k] * gamma[k] for k in SP), Z4) for i in SP]
    return bil_gamma(X, Gs, A) + bil_R(m * c**2 * g0m)


def wmat(om_, Nn):
    return Matrix(3, 3, lambda i, j: sp.expand(sum(Nn[mu] * om_[mu][i + 1][j + 1] for mu in IDX)))


def spin_term(w):
    return bil_R(-(iu * hbar * c / 8) * sum((w[i - 1, j - 1] * comm(gamma[i], gamma[j]) for i in SP for j in SP), Z4))


def shift_term(Nshp):
    return Bil([(iu * hbar * c / 2) * Nshp[mu] * I4 for mu in IDX], [-(iu * hbar * c / 2) * Nshp[mu] * I4 for mu in IDX])


dK = [PC(d(mu, Ksym)) for mu in IDX]
Veul_cm = invariants("Eulerian Cartesian vierbein", E_eul_cm, PC, g_cm, gi_cm)
L.check("[PC] seam: L(psi = K chi) (Eq. (LagOriginal), co-moving tetrad, sqrt(-g) = N, dK terms included) = Eq. (LagAfterRed) (pref N) with chiE = Eulerian "
        "Cartesian frame and its omega^(chi)",
        same(lag_cov(Vcm, Gamma_spinor(Vcm.om, +1), PC(N_cm)).transform(Kf, dK), lag_cov(Veul_cm, Gamma_spinor(Veul_cm.om, +1), PC(N_cm))))
L.check("[PC] temporal kernel after the redefinition = 1 (Schroedinger form); before: sqrt(-g) gamma^0 gamma_t != 1",
        Z(lag_cov(Veul_cm, Gamma_spinor(Veul_cm.om, +1), PC(N_cm)).P[0] / (iu * hbar * c / 2) - I4)
        and not Z(lag_cov(Vcm, Gamma_spinor(Vcm.om, +1), PC(N_cm)).P[0] / (iu * hbar * c / 2) - I4))
Ksym_flip = sqrt((gv + 1) / 2) * (I4 + sum((Esym_n[k] * g0m * gamma[k] for k in SP), Z4) / (gv + 1))
L.control("[PC] seam with the opposite rapidity",
          same(lag_cov(Vcm, Gamma_spinor(Vcm.om, +1), PC(N_cm)).transform(PC(Ksym_flip), [PC(d(mu, Ksym_flip)) for mu in IDX]),
               lag_cov(Veul_cm, Gamma_spinor(Veul_cm.om, +1), PC(N_cm))))

# regularity
print("  --- (b) regularity")
L.check("g_00 = N^2 - w^2 = (N - |w|)(N + |w|), w = |Omega x y|/c: for N > 0, tau timelike (co-moving vierbein exists) iff |Omega x y| < c N",
        Z(g_c[0, 0] - (N_c - sqrt((w_c.T * w_c)[0, 0])) * (N_c + sqrt((w_c.T * w_c)[0, 0]))))
bb = symbols("b", positive=True)
L.check("co-moving boost: e^(2|theta|) = (1 + beta)/(1 - beta) unbounded as beta = |Omega x y|/(c N) -> 1 (light-cylinder surface |Omega x y| = c N)",
        sp.limit((1 + bb) / (1 - bb), bb, 1, "-") == sp.oo)
yd = Matrix([Rational(1, 2), Rational(-1, 3), Rational(1, 4)])
yH = -Rational(9, 10) / (al_c.T * yd)[0, 0] * yd              # alpha.y = -9/10  =>  N = 1/10
PH = Pt(f"PH (y = {list(yH)}, N = 1/10)", tuple(yH))
L.check(f"[PH] near the horizon N = 1/10 > 0 but |Omega x y|^2/c^2 = {PH((w_c.T * w_c)[0, 0])} > N^2: g_00 < 0, no co-moving vierbein; "
        f"the Eulerian frame is regular there", Z(PH(N_c) - Rational(1, 10)) and bool(PH(g_c[0, 0]) < 0))
y3H = sp.solve(N_c, y3)[0]
L.check("acceleration horizon N = 0 (plane a.y = -c^2): det g = -N^2 = 0 and det(dX/dx) = N = 0 there (the map (ct, y) -> X degenerates), "
        "g^00 = 1/N^2 and n^mu = (1/N, -(Omega x y)/(cN)) diverge; g_00 = -(Omega x y)^2/c^2 <= 0 on the plane, so the "
        "light-cylinder surface |Omega x y| = cN lies strictly inside N > 0 off the axis; K's rescaling stays 1, K = 1 for the Eulerian frame",
        Z(g_c.det().subs(y3, y3H)) and Z(g_c[0, 0].subs(y3, y3H) + (w_c.T * w_c)[0, 0].subs(y3, y3H)))
print(f"  [time] (b) done at {time.time() - T0:.0f} s")

# ============================================================================= (c) Hamiltonian density
print("  --- (c) H: omega table, vierbein route, oracle, time dependence, gauge field")
G_c = christoffel(g_c, gi_c, coords)
om_sym = spin_connection_paper(E_eul, g_c, G_c, coords)
om_sym = [[[sp.cancel(om_sym[mu][a_][b_]) for b_ in IDX] for a_ in IDX] for mu in IDX]
Nn_c = N_c * n_up_c
L.check("omega antisymmetric (symbolic); nabla_mu gamma^nu = 0 for all 16 (symbolic, Eulerian Cartesian frame)",
        all(Z(om_sym[mu][a_][b_] + om_sym[mu][b_][a_]) for mu in IDX for a_ in IDX for b_ in IDX)
        and Z([sum((E_eul[nu, I_] * gamma[I_] for I_ in IDX), Z4).diff(coords[mu])
               + sum((G_c[nu][mu][s] * sum((E_eul[s, I_] * gamma[I_] for I_ in IDX), Z4) for s in IDX), Z4)
               + comm(Gamma_spinor(om_sym, +1)[mu], sum((E_eul[nu, I_] * gamma[I_] for I_ in IDX), Z4)) for mu in IDX for nu in IDX]))
L.control("nabla gamma = 0 with the alternative slot-I omega (symbolic)",
          Z([sum((E_eul[nu, I_] * gamma[I_] for I_ in IDX), Z4).diff(coords[mu])
             + sum((G_c[nu][mu][s] * sum((E_eul[s, I_] * gamma[I_] for I_ in IDX), Z4) for s in IDX), Z4)
             + comm(Gamma_spinor(spin_connection_paper(E_eul, g_c, G_c, coords, slot="I"), +1)[mu], sum((E_eul[nu, I_] * gamma[I_] for I_ in IDX), Z4))
             for mu in IDX for nu in IDX]))
L.check("N n^mu omega^(chi)_{mu ihat jhat} = eps_{ijk} Omega^k/c exactly (independent of y and of a)",
        all(Z(sum(Nn_c[mu] * om_sym[mu][i][j] for mu in IDX) - sum(LC(i, j, k) * om_c[k - 1] for k in SP)) for i in SP for j in SP))
L.check("boost part: N n^mu omega^(chi)_{mu 0 jhat} = a_j/c^2 = d_j N  (Eulerian acceleration);  omega^(chi)_{0 0 j} = a_j/c^2",
        all(Z(sum(Nn_c[mu] * om_sym[mu][0][j] for mu in IDX) - al_c[j - 1]) and Z(om_sym[0][0][j] - al_c[j - 1])
            and Z(sum(Nn_c[mu] * om_sym[mu][0][j] for mu in IDX) - d(j, N_c)) for j in SP))
L.check("omega^(chi)_{k 0 j} = 0 for spatial k (extrinsic curvature of the hyperplanes t = const vanishes) and omega^(chi)_{k ij} = 0: "
        "Gamma^(chi)_k = 0 for k = 1, 2, 3; omega^(chi)_{0 ij} = eps_ijk Omega^k/c",
        all(Z(om_sym[k][0][j]) for k in SP for j in SP) and all(Z(om_sym[k][i][j]) for k in SP for i in SP for j in SP)
        and all(Z(om_sym[0][i][j] - sum(LC(i, j, l) * om_c[l - 1] for l in SP)) for i in SP for j in SP))
G0 = Gamma_spinor(om_sym, +1)[0]
G0_rot = sum((om_sym[0][i][j] * comm(gamma[i], gamma[j]) / 8 for i in SP for j in SP), Z4)
G0_boost = G0 - G0_rot
L.check("Gamma^(chi)_0 = -(i/2) omega.Sigma (even, rotation) + (1/2) alpha_j gamma^0 gamma^j (odd, boost: anticommutes with gamma^0)",
        Z(G0_rot + iu / 2 * sum((om_c[k - 1] * Sig[k] for k in SP), Z4)) and Z(G0_boost - sum((al_c[j - 1] * g0m * gamma[j] for j in SP), Z4) / 2)
        and Z(G0_boost * g0m + g0m * G0_boost))

# claimed Hamiltonian (scaled data): Mk = c N alpha^k - v^k, R0 = beta N m c^2 - Omega.S
def H_claim(Nv, wv_, Omv, A_vec=None, phiN=None, kinN=True, massN=True, ssign=1, sfac=Rational(1, 2), lsign=1, nexp=1):
    Mk = [c * (Nv**nexp if kinN else 1) * alpha_D[k + 1] - lsign * c * wv_[k] * I4 for k in range(3)]
    R0 = beta * (Nv if massN else 1) * m * c**2 - ssign * sfac * hbar * sum((Omv[k] * Sig[k + 1] for k in range(3)), Z4)
    if A_vec is not None:
        R0 = R0 - q * c * Nv * sum((alpha_D[k + 1] * A_vec[k] for k in range(3)), Z4) + q * c * phiN * I4
    return bil_sym(Mk, R0)


def H_parts(V, Nv, Nn, Nsh, A=None):
    Gs = Gamma_spinor(V.om, +1)
    w = wmat(V.om, Nn)
    out = dict(Gs=Gs, w=w, Hdef=SCHR - lag_adm(V, Gs, Nv, A), eps=eps_after(V, Gs, A), shift=shift_term(Nsh), spin=spin_term(w),
               gauge=bil_R(q * c * sum(Nn[mu] * A[mu] for mu in IDX) * I4) if A is not None else Bil(),
               Lcov=lag_cov(V, Gs, Nv, A), Ladm=lag_adm(V, Gs, Nv, A))
    return out


# ---------------- oracle machinery: inertial Dirac Lagrangian x det J, spinor generator from the Clifford condition only
def spinor_generator(M):
    """s with [gamma^A, s] = M^A_J gamma^J, s in span{gamma^I gamma^J, I<J} (traceless): linear solve, no connection code."""
    basis = [gamma[I_] * gamma[J_] for I_ in IDX for J_ in IDX if I_ < J_]
    cs = symbols("s0:6")
    s = sum((cs[k] * basis[k] for k in range(6)), Z4)
    eqs = []
    for A_ in IDX:
        res = comm(gamma[A_], s) - sum((M[A_, J_] * gamma[J_] for J_ in IDX), Z4)
        eqs += [sp.expand(e_) for e_ in res]
    sol = sp.solve(eqs, cs, dict=True)
    assert len(sol) == 1
    return s.xreplace(sol[0])


def oracle(P, al, om, wsign=1):
    """L_x = det(dX/dx) * psi_in-bar[(i hbar c/2) gamma^A d<->_A - m c^2] psi_in, psi_in = S chi; at t0 with F(t0) = 1, z(t0) = 0.
    J[A, mu] = dX^A/dx^mu: column 0 = (N, (Omega x y)/c), columns i = e_i.  S(t0) = 1, d_0 S = s/c (wsign = -1: wrong sense)."""
    Nv = P(1 + (al.T * Matrix(Y))[0, 0])
    wv_ = P(cross(om, Matrix(Y)))
    Jf = eye(4)
    Jf[0, 0] = Nv
    for k in range(3):
        Jf[k + 1, 0] = wv_[k]
    Jinv = Jf.inv()
    PA = [(iu * hbar * c / 2) * g0m * gamma[A_] for A_ in IDX]
    Pmu = [sum((Jinv[mu, A_] * PA[A_] for A_ in IDX), Z4) for mu in IDX]
    Lin = Jf.det() * Bil(Pmu, [-x for x in Pmu], -m * c**2 * g0m)
    s = spinor_generator(P(generator(al, om)))
    dS = [wsign * s / c, Z4, Z4, Z4]
    return Lin.transform(I4, dS), Jf, s


def check_point(P, gm, gi, Nf, w, al, om, Esym, tag, Omv_t, alv_t):
    """vierbein route + s54 relation + claimed H + oracle at point P (Omv_t, alv_t: values of omega, alpha at the point)."""
    V = invariants(f"Eulerian Cartesian vierbein ({tag})", Esym, P, gm, gi)
    _, n_lo, n_up, tau, Nsh = adm(gm, gi, Nf)
    Nv, Nn, Nshp, wv_ = P(Nf), P(Nf * n_up), P(Nsh), P(w)
    hp = H_parts(V, Nv, Nn, Nshp)
    Omv = [c * Omv_t[k] for k in range(3)]
    lab = P.label.split(" ")[0]
    L.check(f"[{lab}] {tag}: E^(n)_I = (1,0,0,0) => K = 1; LagAfterRed (Eq. (LagAfterRed), pref N) = Eq. (LagAfterADM)",
            Z((V.E0.T * P(n_lo)) - Matrix([1, 0, 0, 0])) and same(hp["Lcov"], hp["Ladm"]))
    L.check(f"[{lab}] {tag}: s54 relation (Sec. IV C): (i hbar/2) chi^dag d<->_t chi - L = N eps_E + shift + spin-rotation",
            same(hp["Hdef"], Nv * hp["eps"] + hp["shift"] + hp["spin"]))
    L.check(f"[{lab}] {tag}: N n^mu omega_{{mu ihat jhat}} = eps_ijk Omega^k/c, N n^mu omega_{{mu 0 j}} = a_j/c^2, omega_{{k 0 j}} = omega_{{k ij}} = 0",
            Z(hp["w"] - Matrix(3, 3, lambda i, j: sum(LC(i + 1, j + 1, k + 1) * Omv_t[k] for k in range(3))))
            and all(Z(sum(Nn[mu] * V.om[mu][0][j] for mu in IDX) - alv_t[j - 1]) for j in SP)
            and all(Z(V.om[k][0][j]) and Z(V.om[k][i][j]) for k in SP for i in SP for j in SP))
    Hcl = H_claim(Nv, wv_, Omv)
    L.check(f"[{lab}] {tag}: H = sym chi^dag[(1/2){{N, c alpha.p}} + beta N m c^2 - Omega.(L+S)]chi EXACTLY, pointwise, off shell",
            same(hp["Hdef"], Hcl))
    L.check(f"[{lab}] {tag}: pieces: N eps_E = sym chi^dag[N c alpha.p + beta N m c^2]chi; shift = sym chi^dag[-Omega.L]chi; "
            f"spin term = chi^dag[-Omega.S]chi", same(Nv * hp["eps"], bil_sym([c * Nv * alpha_D[k + 1] for k in range(3)], beta * Nv * m * c**2))
            and same(hp["shift"], bil_sym([-c * wv_[k] * I4 for k in range(3)], Z4))
            and same(hp["spin"], bil_R(-hbar / 2 * sum((Omv[k] * Sig[k + 1] for k in range(3)), Z4))))
    # boost part of omega does not contribute; rotation part does
    om_nb = [[[0 if ((a_ == 0) != (b_ == 0)) else V.om[mu][a_][b_] for b_ in IDX] for a_ in IDX] for mu in IDX]
    om_nr = [[[V.om[mu][a_][b_] if ((a_ == 0) != (b_ == 0)) else 0 for b_ in IDX] for a_ in IDX] for mu in IDX]
    L.check(f"[{lab}] {tag}: boost components omega_{{mu 0 j}} (= a_j/c^2 at mu = 0) set to zero: H unchanged pointwise "
            f"(they enter only via {{gamma^0, [gamma^0, gamma^j]}} = 0)", same(SCHR - lag_adm(V, Gamma_spinor(om_nb, +1), Nv), Hcl)
            and not all(Z(V.om[0][0][j]) for j in SP))
    L.control(f"[{lab}] {tag}: rotation components omega_{{mu ij}} set to zero: H unchanged", same(SCHR - lag_adm(V, Gamma_spinor(om_nr, +1), Nv), Hcl))
    # oracle
    Lor, Jf, s = oracle(P, al, om)
    L.check(f"[{lab}] {tag}: oracle frame: J E_eul = 1 (Eulerian Cartesian legs = observer frame F(t0)); det J = N; S^-1 gamma S = F gamma to first order",
            Z(Jf * V.E0 - eye(4)) and Z(Jf.det() - Nv))
    L.check(f"[{lab}] {tag}: oracle (inertial Dirac x det J, spinor rotation from the Clifford condition): L_oracle = L (vierbein route), "
            f"H_oracle = claimed H (no Christoffel / spin-connection code)", same(Lor, hp["Lcov"]) and same(SCHR - Lor, Hcl))
    L.control(f"[{lab}] {tag}: oracle with the wrong spinor-rotation sense", same(SCHR - oracle(P, al, om, wsign=-1)[0], Hcl))
    L.control(f"[{lab}] {tag}: oracle without the Jacobian determinant det J = N", same(SCHR - (1 / Jf.det()) * Lor, Hcl))
    return V, hp, Hcl, Nv, wv_, Omv


PTS = [Pt("P1 (y = (2/3, -1/2, 3/4))", (Rational(2, 3), Rational(-1, 2), Rational(3, 4))),
       Pt("P2 (y = (-5/4, 7/3, 1/6))", (Rational(-5, 4), Rational(7, 3), Rational(1, 6))),
       Pt("P3 (y = (3, 2, -5/2), outside |Omega x y| = cN)", (3, 2, Rational(-5, 2)))]
for P in PTS:
    assert P(N_c) > 0
L.check(f"[P3] |Omega x y|^2/c^2 = {PTS[2]((w_c.T * w_c)[0, 0])} > N^2 = {PTS[2](N_c)**2}: beyond the light-cylinder surface (Eulerian frame still fine)",
        bool(PTS[2]((w_c.T * w_c)[0, 0]) > PTS[2](N_c)**2))
for P in PTS:
    V, hp, Hcl, Nv, wv_, Omv = check_point(P, g_c, gi_c, N_c, w_c, al_c, om_c, E_eul, "constant a, Omega", list(om_c), list(al_c))
    lab = P.label.split(" ")[0]
    # equivalent forms and controls
    Mk = [c * Nv * alpha_D[k + 1] - c * wv_[k] * I4 for k in range(3)]
    R0 = beta * Nv * m * c**2 - hbar / 2 * sum((Omv[k] * Sig[k + 1] for k in range(3)), Z4)
    gN = [al_c[k] for k in range(3)]                             # grad N = a/c^2
    L.check(f"[{lab}] sym-form of (1/2){{N, c alpha.p}} = N c alpha.p - (i hbar c/2) alpha.grad N equals that of N c alpha.p (anti-Hermitian part drops)",
            same(bil_sym(Mk, R0 - (iu * hbar * c / 2) * sum((alpha_D[k + 1] * gN[k] for k in range(3)), Z4)), Hcl))
    hR = R0 - (iu * hbar * c / 2) * sum((alpha_D[k + 1] * gN[k] for k in range(3)), Z4)
    L.check(f"[{lab}] one-sided chi^dag h chi with the Hermitian h = (1/2){{N,c alpha.p}} + beta N m c^2 - Omega.(L+S) = H - (i hbar/2) d_k[chi^dag (c N alpha^k - v^k) chi]",
            same(bil_one(Mk, hR), Hcl - (iu * hbar / 2) * bil_div(Mk, c * sum((alpha_D[k + 1] * gN[k] for k in range(3)), Z4))))
    L.control(f"[{lab}] one-sided chi^dag h chi = H pointwise", same(bil_one(Mk, hR), hp["Hdef"]))
    L.control(f"[{lab}] kinetic term without N (sym c alpha.p)", same(hp["Hdef"], H_claim(Nv, wv_, Omv, kinN=False)))
    L.control(f"[{lab}] kinetic term with N^2", same(hp["Hdef"], H_claim(Nv, wv_, Omv, nexp=2)))
    L.control(f"[{lab}] rest energy without N (beta m c^2)", same(hp["Hdef"], H_claim(Nv, wv_, Omv, massN=False)))
    L.control(f"[{lab}] Omega.L alone (no spin-rotation term)", same(hp["Hdef"], H_claim(Nv, wv_, Omv, sfac=0)))
    L.control(f"[{lab}] +Omega.S", same(hp["Hdef"], H_claim(Nv, wv_, Omv, ssign=-1)))
    L.control(f"[{lab}] S = hbar Sigma", same(hp["Hdef"], H_claim(Nv, wv_, Omv, sfac=1)))
    L.control(f"[{lab}] +Omega.L", same(hp["Hdef"], H_claim(Nv, wv_, Omv, lsign=-1)))
    L.control(f"[{lab}] shift term with -N^mu", same(hp["Hdef"], Nv * hp["eps"] + shift_term(-P(Nsh_c)) + hp["spin"]))
# a = 0 limit reproduces S63 (P1 of S63: y = (7/5, 24/5, 7/3), Omega = 3c/17 z-hat)
al0, om0 = Matrix([0, 0, 0]), Matrix([0, 0, Rational(3, 17)])
g0_, gi0_, N0_, w0_ = metric_of(al0, om0)
_, _, n_up0, _, _ = adm(g0_, gi0_, N0_)
E0_ = frame(n_up0, [vec4(0, Matrix([1 if b == k else 0 for b in range(3)])) for k in range(3)])
P63 = Pt("P63 (S63 P1: y = (7/5, 24/5, 7/3), Omega = 3c/17 z, a = 0)", (Rational(7, 5), Rational(24, 5), Rational(7, 3)))
V0 = jet(E0_, P63)
_, _, n0u, _, Nsh0 = adm(g0_, gi0_, N0_)
hp0 = H_parts(V0, 1, P63(n0u), P63(Nsh0))
vS63 = Matrix([-Rational(3, 17) * c * Rational(24, 5), Rational(3, 17) * c * Rational(7, 5), 0])
Hcl63 = bil_sym([c * alpha_D[k + 1] - vS63[k] * I4 for k in range(3)], beta * m * c**2 - Rational(3, 17) * c * hbar / 2 * Sig[3])
L.check("[P63] a = 0 limit: H = S63's sym chi^dag[c alpha.p + beta m c^2 - Omega.(L+S)]chi at S63's point P1", same(hp0["Hdef"], Hcl63))
print(f"  [time] (c) constant data done at {time.time() - T0:.0f} s")

# ---------------- time-dependent a(t), Omega(t): vierbein route with generic functions frozen at jets; oracle with instantaneous values
_, n_lo_f, n_up_f, _, Nsh_f = adm(g_f, gi_f, N_f)
E_eul_f = frame(n_up_f, [vec4(0, Matrix([1 if b == k else 0 for b in range(3)])) for k in range(3)])
for P in TJ[:2]:
    alv = [P(alf[k]) for k in range(3)]
    omv = [P(omf[k]) for k in range(3)]
    V = invariants("time-dependent Eulerian Cartesian vierbein", E_eul_f, P, g_f, gi_f)
    L.check(f"[{P.label}] the jet of E carries a', Omega' (d_0 E != 0): the derivatives are genuinely present in the input", not Z(V.dE[0]))
    Nv, Nn, Nshp, wv_ = P(N_f), P(N_f * n_up_f), P(Nsh_f), P(w_f)
    hp = H_parts(V, Nv, Nn, Nshp)
    Omv = [c * omv[k] for k in range(3)]
    L.check(f"[{P.label}] time-dependent: s54 relation; LagAfterRed = LagAfterADM", same(hp["Hdef"], Nv * hp["eps"] + hp["shift"] + hp["spin"])
            and same(hp["Lcov"], hp["Ladm"]))
    L.check(f"[{P.label}] time-dependent: omega table unchanged (no a', Omega' in omega): N n.omega_ij = eps_ijk Omega^k(t)/c, N n.omega_0j = a_j(t)/c^2",
            Z(hp["w"] - Matrix(3, 3, lambda i, j: sum(LC(i + 1, j + 1, k + 1) * omv[k] for k in range(3))))
            and all(Z(sum(Nn[mu] * V.om[mu][0][j] for mu in IDX) - alv[j - 1]) for j in SP))
    Hcl = H_claim(Nv, wv_, Omv)
    L.check(f"[{P.label}] time-dependent: H = sym chi^dag[(1/2){{N(t), c alpha.p}} + beta N(t) m c^2 - Omega(t).(L+S)]chi exactly "
            f"(a', Omega' drop out)", same(hp["Hdef"], Hcl))
    alc_ = Matrix(alv)
    omc_ = Matrix(omv)
    Lor, Jf, s = oracle(P, alc_, omc_)
    L.check(f"[{P.label}] time-dependent: oracle with the instantaneous a(t0), Omega(t0) only: L_oracle = L_vierbein, H_oracle = claimed H",
            same(Lor, hp["Lcov"]) and same(SCHR - Lor, Hcl))
    # control: the route is sensitive to d_0 E in general (so the drop-out of a', Omega' is a property of this background, not blindness)
    Rpert = Matrix(4, 4, lambda i, j: Rational((3 * i + 5 * j) % 7 - 3, 5))
    Vbad = VierbeinJet(V.E0, [V.dE[0] + Rpert] + V.dE[1:])
    L.control(f"[{P.label}] time-dependent: generic perturbation of d_0 E (not of the a(t), Omega(t) form) leaves H unchanged",
              same(SCHR - lag_adm(Vbad, Gamma_spinor(Vbad.om, +1), Nv), Hcl))
print(f"  [time] (c) time-dependent done at {time.time() - T0:.0f} s")

# ---------------- gauge field
Ain = Matrix(symbols("Ain0:4", real=True))                     # inertial A_A at the event (frame F(t0) = 1): A_A = (phi/c, -A_vec)
for P in PTS[:2]:
    V = jet(E_eul, P)
    Nv, Nn, Nshp, wv_ = P(N_c), P(N_c * n_up_c), P(Nsh_c), P(w_c)
    _, Jf, _ = oracle(P, al_c, om_c)
    A_co = (Jf.T * Ain).applyfunc(sp.expand)                    # coordinate components A_mu = dX^A/dx^mu A_A
    hpA = H_parts(V, Nv, Nn, Nshp, A_co)
    lab = P.label.split(" ")[0]
    L.check(f"[{lab}] N n^mu A_mu = A_0 - (Omega x y)^i A_i/c = N A_(A=0) = N phi_u/c (phi_u: scalar potential in the observer's momentary rest frame)",
            Z(sum(Nn[mu] * A_co[mu] for mu in IDX) - Nv * Ain[0]))
    L.check(f"[{lab}] with A: s54 relation incl. q c N n^mu A_mu chi^dag chi", same(hpA["Hdef"], Nv * hpA["eps"] + hpA["shift"] + hpA["spin"] + hpA["gauge"]))
    Omv = [c * om_c[k] for k in range(3)]
    A_vec = [-A_co[k] for k in SP]                              # contravariant spatial components along e_k (= inertial A_vec at F = 1)
    HA = H_claim(Nv, wv_, Omv, A_vec=A_vec, phiN=Nv * Ain[0])
    L.check(f"[{lab}] with A: H = sym chi^dag[(1/2){{N, c alpha.(p - qA)}} + beta N m c^2 + q N phi_u - Omega.(y x p + S)]chi (canonical p in Omega.L)",
            same(hpA["Hdef"], HA))
    L.control(f"[{lab}] with A: potential term q phi_u without the lapse N", same(hpA["Hdef"], H_claim(Nv, wv_, Omv, A_vec=A_vec, phiN=Ain[0])))
    L.control(f"[{lab}] with A: q c A_0 (coordinate) in place of q c N n^mu A_mu", same(hpA["Hdef"], H_claim(Nv, wv_, Omv, A_vec=A_vec, phiN=A_co[0])))
print(f"  [time] total {time.time() - T0:.0f} s")
L.finish()
