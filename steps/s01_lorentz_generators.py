"""S01 -- Spinor and vector representations of the Lorentz group (Main.tex Sec. II A).

Paper statements:
  T = exp(lambda_IJ [gamma^I,gamma^J]/8),   Lambda = exp(lambda_IJ J^{IJ}/2),   lambda_IJ real antisymmetric,
  gamma^0 T^dagger = T^{-1} gamma^0,
  E'^mu_I = Lambda_J^I E^mu_J   with  (Lambda^{-1})^I_J = Lambda_J^I,
  gamma'^mu D'_mu = T gamma^mu D_mu T^{-1}   (covariance).
The paper does not write J^{IJ} out; we take the standard (J^{IJ})^K_L = eta^{IK} delta^J_L - eta^{JK} delta^I_L.

Blocked here:
  (a) Lorentz algebra of J^{IJ} and of Sigma^{IJ} = [g^I,g^J]/4 agree (same structure constants).
  (b) gamma^0 T^dagger gamma^0 = T^{-1}  (finite boost and finite rotation).
  (c) Lambda^T eta Lambda = eta ;  (Lambda^{-1})^I_J = eta_JK Lambda^K_L eta^{LI}  (i.e. index gymnastics of the paper's Lambda_J^I).
  (d) Intertwining orientation: which of  T gamma^I T^{-1} = Lambda_J^I gamma^J  (paper's requirement, from gamma'^mu = E'^mu_I gamma^I = T gamma^mu T^{-1})
      or                             T gamma^I T^{-1} = Lambda^I_J gamma^J
      holds for the standard J^{IJ}; tested for a boost and for a rotation separately (they differ only by a transpose,
      invisible for boosts, visible for rotations).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

L = Ledger("S01", "Lorentz generators, T and Lambda, intertwining orientation")

# (a) algebra: [J^{IJ}, J^{KL}] structure constants agree between vector and spinor reps
def lorentz_alg_ok(gen):
    ok = True
    for I in IDX:
        for J in IDX:
            for K in IDX:
                for Lm in IDX:
                    lhs = comm(gen(I, J), gen(K, Lm))
                    rhs = (eta[J, K] * gen(I, Lm) - eta[I, K] * gen(J, Lm) - eta[J, Lm] * gen(I, K) + eta[I, Lm] * gen(J, K))
                    ok &= (lhs - rhs) == zeros(4)
    return ok
Sig = lambda I, J: comm(gamma[I], gamma[J]) / 4
L.check("vector generators J^{IJ} close into the Lorentz algebra (standard structure constants)", lorentz_alg_ok(J_vec))
L.check("spinor generators [g^I,g^J]/4 close into the same algebra", lorentz_alg_ok(Sig))

# finite elements in closed form (exact): boost in 01-plane with rapidity a, rotation in 12-plane by angle b
a, b = symbols("a b", real=True)
def T_of(lam):   # T = exp(lambda_IJ [g^I,g^J]/8) via sympy exp of a 4x4 (closed form obtained by hand-verified series below)
    X = sum((lam[I, J] * sigma_gen(I, J) for I in IDX for J in IDX), zeros(4))
    return X.exp()
def Lam_of(lam):
    X = sum((lam[I, J] * J_vec(I, J) / 2 for I in IDX for J in IDX), zeros(4))
    return X.exp()

lam_boost = zeros(4); lam_boost[0, 1] = a; lam_boost[1, 0] = -a
lam_rot = zeros(4); lam_rot[1, 2] = b; lam_rot[2, 1] = -b

T_b, Lam_b = T_of(lam_boost).applyfunc(sp.simplify), Lam_of(lam_boost).applyfunc(sp.simplify)
T_r, Lam_r = T_of(lam_rot).applyfunc(sp.simplify), Lam_of(lam_rot).applyfunc(sp.simplify)
L.note(f"boost: T = cosh(a/2) + sinh(a/2) gamma^0 gamma^1 ?  -> {(T_b - (sp.cosh(a/2)*I4 + sp.sinh(a/2)*gamma[0]*gamma[1])).applyfunc(sp.simplify) == zeros(4)}")
L.note(f"boost: Lambda^0_0 = {sp.simplify(Lam_b[0,0])}, Lambda^0_1 = {sp.simplify(Lam_b[0,1])}")
L.note(f"rotation: Lambda^1_2 = {sp.simplify(Lam_r[1,2])}, Lambda^2_1 = {sp.simplify(Lam_r[2,1])}")

# (b)
for name, T in (("boost", T_b), ("rotation", T_r)):
    L.check(f"gamma^0 T^dagger gamma^0 = T^{{-1}} ({name})", (gamma[0] * dagger(T) * gamma[0] - T.inv()).applyfunc(sp.simplify))

# (c)
for name, Lam in (("boost", Lam_b), ("rotation", Lam_r)):
    L.check(f"Lambda^T eta Lambda = eta ({name})", (Lam.T * eta * Lam - eta).applyfunc(sp.simplify))
    Lam_lowerupper = eta * Lam * eta   # matrix with entries [J, I] -> eta_JK Lambda^K_L eta^{LI} = Lambda_J^I
    L.check(f"Lambda_J^I := eta_JK Lambda^K_L eta^LI equals (Lambda^-1)^I_J ({name})", (Lam_lowerupper.T - Lam.inv()).applyfunc(sp.simplify))

# (d) intertwining orientation.  Define M by  T gamma^I T^{-1} = M[I, J] gamma^J.
def intertwiner(T):
    M = zeros(4)
    for I in IDX:
        A = (T * gamma[I] * T.inv()).applyfunc(rsimp)
        # decompose in gamma^J basis via trace: tr(A gamma_J)/4, gamma_J = eta_JK gamma^K
        for J in IDX:
            M[I, J] = rsimp((A * (eta[J, J] * gamma[J])).trace() / 4)
        # sanity: reconstruction
        assert (A - sum((M[I, J] * gamma[J] for J in IDX), zeros(4))).applyfunc(rsimp) == zeros(4)
    return M
for name, T, Lam in (("boost", T_b, Lam_b), ("rotation", T_r, Lam_r)):
    M = intertwiner(T)
    LamInv = Lam.inv().applyfunc(rsimp)
    # paper requires T g^I T^-1 = Lambda_J^I g^J, i.e. M[I,J] = Lambda_J^I = (Lambda^{-1})^I_J = LamInv[I,J]
    paper_form = (M - LamInv).applyfunc(rsimp) == zeros(4)
    alt_form = (M - Lam).applyfunc(rsimp) == zeros(4)                    # T g^I T^-1 = Lambda^I_J g^J
    L.note(f"{name}: T g^I T^-1 = Lambda_J^I g^J (paper, = (Lambda^-1)^I_J): {paper_form};   T g^I T^-1 = Lambda^I_J g^J: {alt_form}")
    L.check(f"paper's intertwining orientation T g^I T^-1 = Lambda_J^I g^J holds with standard J^IJ ({name})", paper_form)
L.finish()
