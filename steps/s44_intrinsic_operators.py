"""S44 -- Intrinsic hypersurface operators for the non-relativistic limit (Sec. IV D).

Printed definitions in y coordinates (F^i_k := chiE^{i(y)}_khat, s := sqrt(-g)/N = sqrt(-h)):
  O->_chi = i hbar F^i_k gamma^k D^(S)_i,                     O<-_chi = i hbar D<-^(S)_i F^i_k gamma^k,
  D^(S)_i chi          = [d_i - (1/2) d_i ln s + (i/hbar) q A_i + G^(S)_i] chi,
  chibar D<-^(S)_i     = d_i chibar - chibar [(1/2) d_i ln s + (i/hbar) q A_i + G^(S)_i],
  G^(S)_i = (1/8) omega^(chi)_{i jhat khat} [gamma^jhat, gamma^khat]   (spatial components of the spin connection only).

Claims:
  (a) In the symmetrized form chibar O<-> chi the boost part omega_{mu 0 jhat} of the spin connection and the density term cancel: the full
      connection and the intrinsic operators give the same bilinear.  Generic lapse, shift, triad and time dependence.
  (b) chibar (O-> chi) + (chibar O<-) chi = i hbar d_i( chibar F^i_k gamma^k chi ), a pure divergence, so one-sided operators may be moved
      between the two spinors.  Controls: without the density term, and with the boost part kept (K_i^i != 0), (b) fails.
  (c) With P := -gamma^0 O->_chi (odd, Hermitian for the flat inner product by (b)), the leading term of Eq. (NR) for kappa = N,
        N chibar [O<-^2 - 2 O<- O-> + O->^2] chi / (8m) = -chi^dagger gamma^0 (2 P N P + P^2 N + N P^2) chi / (8m) + d_i J^i
      with J^i given explicitly; this uses the printed composition rule (repeated powers are ordinary operator products).  Control: if the
      derivatives do not act on the coefficients of the inner operator, the identity fails.
  (d) The even operator in (c) is the Foldy-Wouthuysen reduction of N gamma^0 m c^2 + (c/2){N, P}, the rest-energy and odd part of
      the redefined Hamiltonian (shift, spin-rotation and gauge terms are even and of order m^0), through order 1/m, and the odd part of order m^0 cancels (abstract operator algebra: only gamma^0 P = -P gamma^0, [gamma^0, N] = 0).
  (e) Flat space in spherical coordinates with the diagonal dreibein: P^2 chi = -hbar^2 (Cartesian Laplacian), after rotating the dreibein to the
      Cartesian one and removing the half density s^(1/2).  Controls: dropping G^(S) or the density term fails.
Method: (a), (b) exact first-order jets at a point (_jets53).  (c) second-order Taylor polynomials with random rational coefficients for the
background and for chi and chibar.  (e) explicit spinor functions, evaluated at a rational point of the unit circle for each angle.
"""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _jets53 as J
from _jets53 import (Ledger3, random_adm_jet, rr, hbar, c, m, q, iu, SPATIAL)
from common import *

L = Ledger3("S44", "Intrinsic hypersurface operators O_chi of the non-relativistic limit")
X = sp.expand
u, v, du, dv = J.u, J.v, J.du, J.dv
chb = v.T * gamma[0]
dchb = [dv[mu].T * gamma[0] for mu in IDX]
scal = lambda M: X(M[0, 0])

# ----------------------------------------------------------------------------- (a), (b): generic ADM jets, x = (ct, y)
for seed, kind in ((1, "generic"), (2, "generic"), (3, "diagonal")):
    tag = f"[{kind} triad, seed {seed}]"
    adm = random_adm_jet(seed, kind=kind)
    V, F0 = adm.V, adm.F0
    rng = random.Random(4400 + seed)
    A = [rr(rng) for _ in IDX]
    # d_i ln s = Gamma^nu_{nu i} - d_i ln N;  s = sqrt(-h) = 1/|det F|
    lnN = [X(sum(V.Gam[nu][nu][l] for nu in IDX)) for l in IDX]                      # d_l ln sqrt(-g)
    dlndetF = [X((F0.inv() * V.dE[l][1:, 1:]).trace()) for l in IDX]                  # d_l ln |det F|
    dNN = [X(-V.dE[l][0, 0] * adm.N0) for l in IDX]                                   # d_l ln N from chiE^0_0 = 1/N
    dls = [X(lnN[l] - dNN[l]) for l in IDX]
    L.check(f"{tag} invariant: nabla_mu gamma_chi^nu = 0", is_zero(J.nabla_gamma_residual(adm)))
    L.check(f"{tag} invariant: sqrt(-g)/N = sqrt(-h) = 1/|det chiE^i_khat| in y coordinates (logarithmic derivatives)", all(X(dls[l] + dlndetF[l]) == 0 for l in IDX))
    om = adm.om
    G_full = Gamma_spinor(om, +1)
    G_sig = [sum((om[l][a][b] * comm(gamma[a], gamma[b]) / 8 for a in SPATIAL for b in SPATIAL), zeros(4)) for l in IDX]
    gi = [sum((F0[i - 1, k - 1] * gamma[k] for k in SPATIAL), zeros(4)) for i in SPATIAL]
    dgi = sum((V.dE[i][i, k] * gamma[k] for i in SPATIAL for k in SPATIAL), zeros(4))        # d_i F^i_k gamma^k

    def right(G, dens=1):
        return iu * hbar * sum((gi[i - 1] * (du[i] - Rational(dens, 2) * dls[i] * u + iu / hbar * q * A[i] * u + G[i] * u) for i in SPATIAL), zeros(4, 1))

    def left(G, dens=1):
        return iu * hbar * sum(((dchb[i] - chb * (Rational(dens, 2) * dls[i] * I4 + iu / hbar * q * A[i] * I4 + G[i])) * gi[i - 1] for i in SPATIAL), zeros(1, 4))

    sym = lambda G, dens: X(scal(chb * right(G, dens)) - scal(left(G, dens) * u))
    full = sym(G_full, 0)
    L.check(f"{tag} (a) chibar O<-> chi with the full spin connection = with the intrinsic operators", X(full - sym(G_sig, 1)) == 0)
    trK = X(sum(F0[i - 1, k - 1] * om[i][0][k] for i in SPATIAL for k in SPATIAL))
    L.check(f"{tag} the boost part contributes to one-sided operators: chiE^i_khat omega_(i 0 khat) = {trK} != 0", trK != 0)
    div = X(iu * hbar * sum((dchb[i] * gi[i - 1] * u + chb * gi[i - 1] * du[i])[0, 0] for i in SPATIAL) + iu * hbar * scal(chb * dgi * u))
    tot = lambda G, dens: X(scal(chb * right(G, dens)) + scal(left(G, dens) * u))
    L.check(f"{tag} (b) chibar(O-> chi) + (chibar O<-)chi = i hbar d_i(chibar F^i_k gamma^k chi)", X(tot(G_sig, 1) - div) == 0)
    L.control(f"{tag} (b) without the density term", X(tot(G_sig, 0) - div) == 0)
    L.control(f"{tag} (b) with the opposite sign of the density term", X(tot(G_sig, -1) - div) == 0)
    L.control(f"{tag} (b) with the boost part of the spin connection kept", X(tot(G_full, 1) - div) == 0)

# ----------------------------------------------------------------------------- (c): NR operator with lapse, generic triad, gauge field
# Background data are polynomials in y with rational coefficients; every quantity is a truncated Taylor polynomial at y = 0, which is exact for
# the value at the point.  Matrix- or spinor-valued polynomials are dictionaries {exponents: coefficient matrix}.
PR, *YR = sp.ring("y1:4", sp.QQ)
rng = random.Random(4477)
rat = lambda z: sp.QQ(sp.Rational(z).p, sp.Rational(z).q)
cut = lambda p, n: PR.from_dict({e_: co for e_, co in p.items() if sum(e_) <= n})


def quad(c0):
    """Generic quadratic polynomial with value c0 at y = 0."""
    return (PR(rat(c0)) + sum((rat(rr(rng) / 5) * YR[i] for i in range(3)), PR(0))
            + sum((rat(rr(rng) / 9) * YR[i] * YR[j] for i in range(3) for j in range(i, 3)), PR(0)))


R3 = range(3)
Fy = [[quad((2 if i == k else 0) + rr(rng) / 4) for k in R3] for i in R3]                          # F^i_k
Ny, Ay = quad(Rational(7, 3)), [quad(rr(rng)) for _ in R3]
mm = lambda A_, B_, n: [[cut(sum((A_[i][k] * B_[k][j] for k in R3), PR(0)), n) for j in R3] for i in R3]
F00 = Matrix(3, 3, lambda i, k: sp.Rational(str(Fy[i][k].coeff(1))))
inv0 = F00.inv()
e0 = [[PR(rat(inv0[k, i])) for i in R3] for k in R3]
dF_ = [[Fy[i][k] - PR(Fy[i][k].coeff(1)) for k in R3] for i in R3]
co = e0                                                                                              # coframe e^k_i = F^-1 to second order
for _ in range(2):                                                                                   # e = e0 - e0 (F - F(0)) e
    corr = mm(mm(e0, dF_, 2), co, 2)
    co = [[e0[k][i] - corr[k][i] for i in R3] for k in R3]
unit3 = mm(Fy, co, 2)
dls = [cut(-sum((co[k][i] * Fy[i][k].diff(YR[a]) for i in R3 for k in R3), PR(0)), 1) for a in R3]    # d_a ln s = -d_a ln|det F|
# spatial spin connection omega_{c|ab} = <E_a, nabla_c E_b> from the Koszul formula with [E_a, E_b] = -c_{ab}^k E_k, <E_a, E_b> = -delta_ab:
# 2 omega_{c|ab} = c_{cb}^a - c_{ba}^c + c_{ac}^b,   c_{ab}^k = F^i_a F^j_b (d_i e^k_j - d_j e^k_i)
cc = [[[cut(sum((Fy[i][a] * Fy[j][b] * (co[k][j].diff(YR[i]) - co[k][i].diff(YR[j])) for i in R3 for j in R3), PR(0)), 1) for k in R3] for b in R3] for a in R3]
half = sp.QQ(1, 2)
om_frame = [[[half * (cc[d][b][a] - cc[b][a][d] + cc[a][d][b]) for b in R3] for a in R3] for d in R3]       # [direction][I][J]
om_co = [[[cut(sum((co[a][i] * om_frame[a][b][k] for a in R3), PR(0)), 1) for k in R3] for b in R3] for i in R3]


def series(terms):
    """sum of (polynomial, constant matrix) pairs as {exponents: matrix}."""
    out = {}
    for p, M in terms:
        for e_, v_ in p.items():
            out[e_] = out.get(e_, zeros(*M.shape)) + sp.Rational(str(v_)) * M
    return {e_: M.applyfunc(X) for e_, M in out.items()}


def mul(A_, B_, n):
    out = {}
    for ea, Ma in A_.items():
        for eb, Mb in B_.items():
            e_ = tuple(x + y for x, y in zip(ea, eb))
            if sum(e_) <= n:
                out[e_] = out.get(e_, zeros(Ma.rows, Mb.cols)) + Ma * Mb
    return {e_: M.applyfunc(X) for e_, M in out.items()}


def add(*parts):
    out = {}
    for f_, A_ in parts:
        for e_, M in A_.items():
            out[e_] = out.get(e_, zeros(*M.shape)) + f_ * M
    return {e_: M.applyfunc(X) for e_, M in out.items()}


def der(A_, i):
    out = {}
    for e_, M in A_.items():
        if e_[i]:
            f_ = list(e_)
            f_[i] -= 1
            out[tuple(f_)] = e_[i] * M
    return out


O3 = (0, 0, 0)
at = lambda A_: A_[O3] if O3 in A_ else zeros(4)
Fg = [series([(Fy[i][k], gamma[k + 1]) for k in R3]) for i in R3]
Gs = [series([(om_co[i][b][k], comm(gamma[b + 1], gamma[k + 1]) / 8) for b in R3 for k in R3]) for i in R3]
L.check("(c) invariant: chiE^i_khat e^khat_j = delta^i_j through second order in y", all(unit3[i][j] == (1 if i == j else 0) for i in R3 for j in R3))
hlo = [[-sum((co[k][i] * co[k][j] for k in R3), PR(0)) for j in R3] for i in R3]                     # h_ij, negative definite
num_ = lambda p: sp.Rational(str(p.coeff(1)))
hinv0 = Matrix(3, 3, lambda i, j: num_(hlo[i][j])).inv()
dh = [[[num_(hlo[i][j].diff(YR[l])) for l in R3] for j in R3] for i in R3]
Chr = [[[sum(hinv0[i, l] * (dh[l][j][k] + dh[l][k][j] - dh[j][k][l]) for l in R3) / 2 for k in R3] for j in R3] for i in R3]
L.check("(c) invariant: nabla_j(chiE^i_khat gamma^khat) = 0 on the slice for the metric h_ij and this G^(S) (9 components)",
        all(is_zero(at(der(Fg[i], j)) + sum((Chr[i][j][l] * at(Fg[l]) for l in R3), zeros(4)) + comm(at(Gs[j]), at(Fg[i]))) for i in R3 for j in R3))


def spinor():
    """Second-order Taylor polynomial with random complex rational coefficients (chi and chibar independent)."""
    return {(i, j, k): Matrix([rr(rng) + iu * rr(rng) for _ in range(4)]) for i in R3 for j in range(3 - i) for k in range(3 - i - j)}


conn = [add((-Rational(1, 2), series([(dls[i], I4)])), (iu / hbar * q, series([(Ay[i], I4)])), (1, Gs[i])) for i in R3]
connL = [add((Rational(1, 2), series([(dls[i], I4)])), (iu / hbar * q, series([(Ay[i], I4)])), (1, Gs[i])) for i in R3]
Ns = series([(Ny, Matrix([[1]]))])


def sc(A_, n):
    """N(y) A(y) truncated at degree n."""
    out = {}
    for ea, Ma in Ns.items():
        for eb, Mb in A_.items():
            e_ = tuple(x + y for x, y in zip(ea, eb))
            if sum(e_) <= n:
                out[e_] = out.get(e_, zeros(*Mb.shape)) + Ma[0, 0] * Mb
    return {e_: M.applyfunc(X) for e_, M in out.items()}


def OR(f, n, Fg_=None, con_=None):
    """O-> f truncated at degree n."""
    Fg_, con_ = Fg_ or Fg, con_ or conn
    return add(*[(iu * hbar, mul(Fg_[i], add((1, der(f, i)), (1, mul(con_[i], f, n))), n)) for i in R3])


def OL(f, n, Fg_=None, con_=None):
    Fg_, con_ = Fg_ or Fg, con_ or connL
    return add(*[(iu * hbar, mul(add((1, der(f, i)), (-1, mul(f, con_[i], n))), Fg_[i], n)) for i in R3])


v0 = lambda A_, B_: X((at(A_) * at(B_))[0, 0])                                                             # product at y = 0
g0 = gamma[0]
N00 = Ns[O3][0, 0]
frz = lambda lst: [{O3: at(x_)} for x_ in lst]
F_f, c_f, cL_f = frz(Fg), frz(conn), frz(connL)
Pop = lambda f, n: {e_: (-g0 * M).applyfunc(X) for e_, M in OR(f, n).items()}
L.check("(c) data: d_i N, d_i ln s, G^(S)_i and d_i chiE^i_khat are all non-zero at the point",
        all(num_(Ny.diff(y)) != 0 and num_(dls[i]) != 0 for i, y in enumerate(YR)) and all(not is_zero(at(G_)) for G_ in Gs) and all(not is_zero(at(der(Fg[i], i))) for i in R3))
for draw in (1, 2):
    ch, wb = spinor(), {e_: M.T for e_, M in spinor().items()}
    Och, Owb = OR(ch, 1), OL(wb, 1)
    NOch, Nch = sc(Och, 1), sc(ch, 2)
    printed = X(N00 * (v0(OL(Owb, 0), ch) - 2 * v0(Owb, Och) + v0(wb, OR(Och, 0))))
    FWop = add((2, Pop(sc(Pop(ch, 1), 1), 0)), (1, Pop(Pop(Nch, 1), 0)), (N00, Pop(Pop(ch, 1), 0)))            # (2 P N P + P^2 N + N P^2) chi
    target = X(-v0(wb, FWop))                                                                              # chi^dagger gamma^0 = chibar
    wF = [mul(wb, Fg[i], 1) for i in R3]
    ONch = OR(Nch, 1)
    divJ = X(sum(at(der(add((-2 * iu * hbar, mul(wF[i], NOch, 1)), (-iu * hbar, mul(wF[i], ONch, 1)), (iu * hbar, mul(mul(Owb, Fg[i], 1), Nch, 1))), i))[0, 0] for i in R3))
    L.check(f"(c) [spinor data {draw}] N chibar[O<-^2 - 2 O<-O-> + O->^2]chi = -chi^dag g^0 (2 P N P + P^2 N + N P^2) chi + d_i J^i,  "
            "J^i = i hbar[-2 chibar g^i N O->chi - chibar g^i O->(N chi) + (chibar O<-) g^i N chi]", X(printed - target - divJ) == 0)
    L.control(f"(c) [spinor data {draw}] divergence term dropped", X(printed - target) == 0)
    frozen = X(N00 * (v0(OL(OL(wb, 1, F_f, cL_f), 0, F_f, cL_f), ch) - 2 * v0(Owb, Och) + v0(wb, OR(OR(ch, 1, F_f, c_f), 0, F_f, c_f))))
    L.control(f"(c) [spinor data {draw}] coefficients of the inner operator not differentiated in the squares (composition rule ignored)", X(frozen - target - divJ) == 0)

# ----------------------------------------------------------------------------- (d): Foldy-Wouthuysen reduction, abstract operators
b_, P_, N_ = symbols("beta P N", commutative=False)


def normal(z):
    """Move every beta to the left: P beta = -beta P, N beta = beta N, beta^2 = 1."""
    out = sp.S(0)
    for t in sp.Add.make_args(X(z)):
        co_, nc = t.args_cnc()
        word, sign, nb = [], 1, 0
        for f in nc:
            for g_ in ([f.base] * f.exp if f.is_Pow else [f]):
                if g_ == b_:
                    sign *= (-1)**sum(1 for w in word if w == P_)
                    nb += 1
                else:
                    word.append(g_)
        out += sp.Mul(*co_) * sign * sp.Mul(*([b_] if nb % 2 else []), *word)
    return X(out)


br = lambda a, b: a * b - b * a
H0, H1 = b_ * N_ * m * c**2, c * (N_ * P_ + P_ * N_) / 2
S = b_ * P_ / (2 * m * c)
L.check("(d) e^S H e^-S, S = gamma^0 P/(2mc): the odd term of order m^0 cancels", normal(H1 + br(S, H0)) == 0)
second = normal(br(S, H1) + br(S, br(S, H0)) / 2)
want = b_ * (2 * P_ * N_ * P_ + P_**2 * N_ + N_ * P_**2) / (8 * m)
L.check("(d) order 1/m: gamma^0 (2 P N P + P^2 N + N P^2)/(8m), the operator found in (c)", normal(second - want) == 0)
L.check("(d) = gamma^0 { P N P/(2m) + [P,[P,N]]/(8m) }", normal(want - b_ * (P_ * N_ * P_ / (2 * m) + br(P_, br(P_, N_)) / (8 * m))) == 0)
L.control("(d) with the generator S -> -S the odd term cancels", normal(H1 - br(S, H0)) == 0)

# ----------------------------------------------------------------------------- (e): flat space in spherical coordinates
r, th, ph = symbols("r theta phi", positive=True)
Q = (r, th, ph)
f = Matrix([sp.Function(f"f{a}")(*Q) for a in range(4)])
Fs = (1, 1 / r, 1 / (r * sp.sin(th)))
ls = sp.log(r**2 * sp.sin(th))
pt = {r: Rational(7, 3)}
trig = [(sp.sin(th / 2), Rational(3, 5)), (sp.cos(th / 2), Rational(4, 5)), (sp.sin(ph / 2), Rational(5, 13)), (sp.cos(ph / 2), Rational(12, 13)),
        (sp.sin(th), Rational(24, 25)), (sp.cos(th), Rational(7, 25)), (sp.tan(th), Rational(24, 7))]
Rot = (sp.cos(ph / 2) * I4 + sp.sin(ph / 2) * gamma[1] * gamma[2]) * (sp.cos(th / 2) * I4 + sp.sin(th / 2) * gamma[3] * gamma[1])
# Cartesian components of the unit vectors e_r, e_theta, e_phi in the dreibein order used here (1 = theta, 2 = phi, 3 = r)
order = {3: 0, 1: 1, 2: 2}                                                        # gamma index -> coordinate
unitv = {3: (sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)), 1: (sp.cos(th) * sp.cos(ph), sp.cos(th) * sp.sin(ph), -sp.sin(th)), 2: (-sp.sin(ph), sp.cos(ph), 0)}
Rinv = gamma[0] * dagger(Rot).subs({sp.conjugate(ph): ph, sp.conjugate(th): th}) * gamma[0]
L.check("(e) S = exp(phi g^1 g^2/2) exp(theta g^3 g^1/2) rotates the spherical dreibein into the Cartesian one: S gamma^k S^-1 = e_k . gamma",
        all((Rot * gamma[k] * Rinv - sum((unitv[k][j] * gamma[j + 1] for j in range(3)), zeros(4))).applyfunc(sp.simplify) == zeros(4) for k in SPATIAL))
# spin connection of the dreibein: G_i = S^-1 d_i S (flat space); the half density is s^(1/2) = r sqrt(sin theta)
Gsph = [(Rinv * Rot.diff(x)).applyfunc(sp.simplify) for x in Q]


def om_spatial():
    """Independent route: omega from Eq. (modSpin) for the static metric diag(1, -h) in the coordinates (ct, r, theta, phi)."""
    x0 = symbols("x0", real=True)
    crd = (x0, *Q)
    gm = sp.diag(1, *[-1 / fs**2 for fs in Fs])
    Ev = zeros(4)
    Ev[0, 0] = 1
    for k in SPATIAL:
        Ev[order[k] + 1, k] = Fs[order[k]]
    return Gamma_spinor(spin_connection_paper(Ev, gm, christoffel(gm, gm.inv(), crd), crd), +1)


Gom = om_spatial()
L.check("(e) G^(S) from Eq. (modSpin) = S^-1 d_i S (pure gauge)", all((Gom[i + 1] - Gsph[i]).applyfunc(sp.simplify) == zeros(4) for i in range(3)))


def Psph(fn, spin=1, dens=1):
    out = zeros(4, 1)
    for k in SPATIAL:
        i = order[k]
        out += Fs[i] * gamma[k] * (fn.diff(Q[i]) - Rational(dens, 2) * sp.diff(ls, Q[i]) * fn + spin * Gsph[i] * fn)
    return -iu * hbar * gamma[0] * out


def num(M):
    M = M.doit()
    reps = {}
    for a in range(4):                                                            # spinor derivatives become independent symbols first
        for d in sorted(M.atoms(sp.Derivative), key=str):
            reps.setdefault(d, sp.Dummy())
        reps.setdefault(f[a], sp.Dummy())
    keymap = {k_: symbols("D_" + "".join(ch_ if ch_.isalnum() else "_" for ch_ in str(k_))) for k_ in reps}
    return M.xreplace(keymap).subs(trig).subs(pt).applyfunc(X)


def lap(fn):
    return sum((sp.exp(-ls) * (sp.exp(ls) * Fs[i]**2 * fn.diff(Q[i])).applyfunc(lambda z: sp.diff(z, Q[i])) for i in range(3)), zeros(4, 1))


hden = r * sp.sqrt(sp.sin(th))
cart = (hden * Rinv * (-hbar**2) * lap(Rot * f / hden)).applyfunc(sp.powsimp)
P2 = Psph(Psph(f))
L.check("(e) P^2 chi = s^(1/2) S^-1 (-hbar^2 Laplacian) S s^(-1/2) chi", is_zero(num(P2 - cart)))
L.control("(e) without the spin connection G^(S)", is_zero(num(Psph(Psph(f, spin=0), spin=0) - cart)))
L.control("(e) without the density term", is_zero(num(Psph(Psph(f, dens=0), dens=0) - cart)))
L.finish()
