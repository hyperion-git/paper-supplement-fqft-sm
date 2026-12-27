"""S58 -- Linearized foliation perturbation drops out of the spacetime-magnetic term (Sec. IV B).

Claim (Sec. IV B): every admissible foliation has n_mu = N d_mu(ct), hence d_i dn_j = d_j dn_i at first order, so dn_j drops out of
  L_sm = chi^dag (i hbar c/4)[g^i,g^j](d_i dn_j - d_i hfrak_{j0}/2) chi     (verified for ARBITRARY dn_i in step S41)
for any linearized foliation perturbation.
Setup: g = eta + eps hfrak (hfrak symmetric, generic functions of x^0..x^3), time function c t(x) = x^0 + eps F(x) with F a generic
function of all four coordinates (eps = common bookkeeping order of metric and foliation perturbation).  N computed from its
definition N = (g^{mu nu} d_mu ct d_nu ct)^{-1/2}.  Orders are extracted by differentiation in eps at eps = 0, never by
substituting powers to zero.  The L_sm pipeline is S41's (symmetric-gauge vierbein, T_{gamma0} to first order,
Gamma^(chi) = T Gamma T^-1 + T d T^-1), re-implemented here (importing s41 would run its sys.exit), plus a second route through
Eq.(modSpin) with the boosted vierbein.
Finite boosts of the hypersurface are the subject of S59.
"""
import sys, os
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # repository root (common.py)
sys.path.insert(0, ROOT)
from common import gamma, eta, IDX, I4, comm, acomm, Ledger, gamma_world, christoffel, spin_connection_paper
import sympy as sp
from sympy import Matrix, Rational, zeros, symbols, I as iu
from sympy.matrices import MatrixBase


def exact(z):
    z = sp.expand(z)
    if z == 0:
        return sp.Integer(0)
    return sp.expand(sp.numer(sp.together(z)))


def iszero(z):
    if isinstance(z, MatrixBase):
        return all(exact(w) == 0 for w in z)
    if isinstance(z, (list, tuple)):
        return all(iszero(w) for w in z)
    return exact(z) == 0


L = Ledger("S58", "Linearized foliation perturbation in the spacetime-magnetic term (Sec. IV B)")
CTRL = {"KILLED": 0, "SURVIVED": 0, "NOT DISCRIMINATING": 0}


def chk(label, z):
    if isinstance(z, (list, tuple)):
        z = Matrix([exact(w) for w in z])
    return L.check(label, z, simp=exact)


def ctrl(label, z):
    L.n += 1
    v = "SURVIVED" if iszero(z) else "KILLED"
    CTRL[v] += 1
    if v == "SURVIVED":
        L.fails += 1
    print(f"  [CTRL {v}] {label}")


eps = symbols("eps")
X = symbols("x0:4", real=True)
hbar, c = symbols("hbar c", positive=True)
hf = Matrix(4, 4, lambda i, j: sp.Function(f"h{min(i, j)}{max(i, j)}")(*X))
F = sp.Function("F")(*X)


def on(z, k):
    """k-th order coefficient in eps (k = 0, 1, 2) by differentiation at eps = 0."""
    if isinstance(z, MatrixBase):
        return z.applyfunc(lambda w: on(w, k))
    return sp.diff(z, eps, k).subs(eps, 0) / sp.factorial(k) if k else sp.sympify(z).subs(eps, 0)


g = eta + eps * hf
ginv = eta - eps * eta * hf * eta + eps**2 * eta * hf * eta * hf * eta      # exact through O(eps^2)
chk("g g^{-1} = 1 through O(eps^2) (truncated inverse is exact to the order used)", Matrix.vstack(on(g * ginv - I4, 1), on(g * ginv - I4, 2)))

# ----------------------------------------------------------------------------- the admissible foliation
ct = X[0] + eps * F
dct = [sp.diff(ct, X[mu]) for mu in IDX]
N = 1 / sp.sqrt(sum(ginv[i, j] * dct[i] * dct[j] for i in IDX for j in IDX))
n_lo = Matrix([N * dct[mu] for mu in IDX])
n_up1 = (eta - eps * eta * hf * eta) * n_lo
chk("n_mu n^mu = 1 through O(eps)", [on((n_lo.T * n_up1)[0, 0] - 1, k) for k in (0, 1)])
chk("O(eps^0): n_mu = delta^0_mu", on(n_lo, 0) - Matrix([1, 0, 0, 0]))
chk("O(eps): n_0 = 1 + hfrak_00/2 (Sec. IV B form, independent of F)", on(n_lo[0], 1) - hf[0, 0] / 2)
dn = [on(n_lo[i], 1) for i in (1, 2, 3)]
chk("O(eps): dn_i = d_i F  (spatial part of the normal is a gradient)", [dn[i - 1] - sp.diff(F, X[i]) for i in (1, 2, 3)])
curl = lambda i, j: sp.diff(n_lo[j], X[i]) - sp.diff(n_lo[i], X[j])
chk("O(eps): d_i n_j - d_j n_i = 0 for all spatial i<j  (Sec. IV B curl-free statement)", [on(curl(i, j), 1) for (i, j) in ((1, 2), (1, 3), (2, 3))])
N1 = on(N, 1)
chk("O(eps^2): curl = d_i N^(1) d_j F - d_j N^(1) d_i F  (exact form)", [on(curl(i, j), 2) - (sp.diff(N1, X[i]) * sp.diff(F, X[j]) - sp.diff(N1, X[j]) * sp.diff(F, X[i])) for (i, j) in ((1, 2), (1, 3), (2, 3))])
ctrl("control: curl vanishes also at O(eps^2)  ('at first order' is load-bearing)", Matrix([on(curl(1, 2), 2)]))

# ----------------------------------------------------------------------------- invariants for the symmetric-gauge vierbein
E = sp.eye(4) - eps * Rational(1, 2) * eta * hf                         # E[mu, I] = delta - (1/2) eta^{mu s} hfrak_{s I}
ginv1 = eta - eps * eta * hf * eta
chk("E eta E^T = g^{mu nu} at O(eps)", on(E * eta * E.T - ginv1, 1))
Gam = christoffel(g, ginv1, X)
om = spin_connection_paper(E, g, Gam, X)
om1 = [[[sp.expand(on(om[m][I][J], 1)) for J in IDX] for I in IDX] for m in IDX]
chk("omega_{mu IJ} antisymmetric at O(eps)", [om1[m][I][J] + om1[m][J][I] for m in IDX for I in IDX for J in IDX])
G1 = [sum((om1[m][I][J] * comm(gamma[I], gamma[J]) / 8 for I in IDX for J in IDX), zeros(4)) for m in IDX]   # O(eps) coefficient
gam = gamma_world(E)


def nabla_gamma1(Gs):
    out = []
    for mm in IDX:
        for nn in IDX:
            expr = sp.diff(gam[nn], X[mm]) + sum((Gam[nn][mm][l] * gam[l] for l in IDX), zeros(4)) + comm(eps * Gs[mm], gam[nn])
            out.append(on(expr, 1))
    return Matrix.vstack(*out)


chk("nabla_mu gamma^nu = 0 at O(eps) for all 16 (mu,nu), Gamma = +omega[g,g]/8", nabla_gamma1(G1))
ctrl("invariant control: Gamma -> -Gamma breaks nabla_mu gamma^nu = 0 at O(eps)", nabla_gamma1([-Gm for Gm in G1]))
chk("{gamma^mu,gamma^nu} = 2 g^{mu nu} at O(eps)", Matrix.vstack(*[on(acomm(gam[a_], gam[b_]) - 2 * ginv1[a_, b_] * I4, 1) for a_ in IDX for b_ in IDX]))


# ----------------------------------------------------------------------------- L_sm at O(eps) for a given normal (S41 pipeline)
def Lsm1(n_lo_in, route2=False, tag=""):
    En = (E.T * n_lo_in).applyfunc(sp.expand)
    chk(f"[{tag}] E^(n)_0 = 1 + O(eps^2)", on(En[0], 1))
    Tinv = I4 + sum((-on(En[i + 1], 1) * eps / 2 * gamma[0] * gamma[i + 1] for i in range(3)), zeros(4))
    T = I4 - sum((-on(En[i + 1], 1) * eps / 2 * gamma[0] * gamma[i + 1] for i in range(3)), zeros(4))
    ngam = sum((n_lo_in[mm] * gam[mm] for mm in IDX), zeros(4))                    # N gamma_t = n_mu gamma^mu
    chk(f"[{tag}] T n_mu gamma^mu T^-1 = gamma^0 at O(eps) (frame fixing)", on(T * ngam * Tinv - gamma[0], 1))
    gam_chi = [T * gam[mm] * Tinv for mm in IDX]
    Gchi = [T * (eps * G1[mm]) * Tinv + T * sp.diff(Tinv, X[mm]) for mm in IDX]
    Nn = N   # lapse prefactor; N = 1 + O(eps) multiplies an O(eps) quantity, so any normalised choice gives the same O(eps) term
    Msm = (iu * hbar * c / 2) * Nn * gamma[0] * sum((acomm(Gchi[mm], gam_chi[mm]) for mm in IDX), zeros(4))
    chk(f"[{tag}] O(eps^0) part of L_sm vanishes", on(Msm, 0))
    M1 = on(Msm, 1).applyfunc(sp.expand)
    if route2:
        # Eq.(modSpin): boosted vierbein chiE = E Lambda (Sec. III components), omega^(chi) from the paper formula, at O(eps)
        Ev = [En[1], En[2], En[3]]; E0n = En[0]
        Mb = zeros(4)
        Mb[0, 0] = E0n
        for j in range(3):
            Mb[0, j + 1] = -Ev[j]
            Mb[j + 1, 0] = eta[j + 1, j + 1] * Ev[j]
            for i in range(3):
                Mb[i + 1, j + 1] = (1 if i == j else 0) - Ev[j] * Ev[i] * eta[i + 1, i + 1] / (E0n + 1)
        chiE = E * Mb
        chiE = on(chiE, 0) + eps * on(chiE, 1)                     # first-order truncation before the connection
        n_up = ginv1 * n_lo_in
        chk(f"[{tag}] route 2: chiE^mu_0 = n^mu and n_mu chiE^mu_ihat = 0 at O(eps)",
            Matrix.vstack(on(chiE[:, 0] - n_up, 1), on(n_lo_in.T * chiE[:, 1:], 1).T))
        om_chi = spin_connection_paper(chiE, g, Gam, X)
        Gchi2 = [sum((on(om_chi[mm][I][J], 1) * comm(gamma[I], gamma[J]) / 8 for I in IDX for J in IDX), zeros(4)) for mm in IDX]
        chk(f"[{tag}] route 2: omega^(chi)[g,g]/8 (Eq. modSpin) = T Gamma T^-1 + T dT^-1 at O(eps)", Matrix.vstack(*[Gchi2[mm] - on(Gchi[mm], 1) for mm in IDX]))
        gam_chi2 = gamma_world(chiE)
        chk(f"[{tag}] route 2: gamma_chi^mu = chiE^mu_J gamma^J = T gamma^mu T^-1 at O(eps)", Matrix.vstack(*[on(gam_chi2[mm] - gam_chi[mm], 1) for mm in IDX]))
    return M1


target = sum((iu * hbar * c / 4 * comm(gamma[i], gamma[j]) * (-sp.diff(hf[j, 0], X[i]) / 2) for i in (1, 2, 3) for j in (1, 2, 3)), zeros(4))
M1_fol = Lsm1(n_lo, route2=True, tag="foliation c t = x^0 + eps F")
chk("L_sm at O(eps) = chi^dag (i hbar c/4)[g^i,g^j](-d_i hfrak_{j0}/2) chi: the foliation perturbation F drops out completely", M1_fol - target)
s41_form = sum((iu * hbar * c / 4 * comm(gamma[i], gamma[j]) * (sp.diff(dn[j - 1], X[i]) - sp.diff(hf[j, 0], X[i]) / 2) for i in (1, 2, 3) for j in (1, 2, 3)), zeros(4))
chk("S41's displayed form (Sec. IV B) with dn_j = d_j F equals the F-free result ([g^i,g^j] d_i d_j F = 0)", s41_form - target)
chk("non-vacuity: the result is a nonzero matrix (depends on hfrak_{j0})", not iszero(target))
# controls: normals that are not hypersurface-orthogonal
dnf = [sp.Function(f"dn{i}")(*X) for i in (1, 2, 3)]
n_free = Matrix([1 + eps * hf[0, 0] / 2, *[eps * dnf[i] for i in range(3)]])
M1_free = Lsm1(n_free, tag="control: free dn_i (S41)")
chk("[free dn_i] reproduces S41: L_sm = (i hbar c/4)[g^i,g^j](d_i dn_j - d_i hfrak_{j0}/2)",
    M1_free - sum((iu * hbar * c / 4 * comm(gamma[i], gamma[j]) * (sp.diff(dnf[j - 1], X[i]) - sp.diff(hf[j, 0], X[i]) / 2) for i in (1, 2, 3) for j in (1, 2, 3)), zeros(4)))
ctrl("control: non-gradient (free) dn_j does NOT drop out", M1_free - target)
w3 = Rational(5, 7)
n_rot = Matrix([1 + eps * hf[0, 0] / 2, -eps * w3 * X[2], eps * w3 * X[1], 0])  # dn = w x r: curl 2 w e_z, not a gradient
M1_rot = Lsm1(n_rot, tag="control: dn = w e_z x r")
ctrl("control: rotational dn_j = (w e_z x r)_j does NOT drop out", M1_rot - target)
chk("... the surviving term is exactly (i hbar c/4)[g^1,g^2] * 2 w", M1_rot - target - iu * hbar * c / 4 * comm(gamma[1], gamma[2]) * 2 * w3)

print(f"  controls: {CTRL}")
L.finish()
