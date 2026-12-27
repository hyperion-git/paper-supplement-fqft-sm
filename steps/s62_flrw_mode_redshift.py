"""S62 -- FLRW: energy rate of an instantaneous eigenmode = momentum redshift (Appendix A 2).

Claim.  Spatially flat FLRW, chi variables, one-particle Hamiltonian h(t,k) = (hbar c/a) alpha.k + beta m c^2 (S57, derived there from
Eq. (EnergyFLRW), not typed in).  For a state that at time t is a positive-energy eigenmode with comoving wave vector k, the manuscript's
rate (Appendix A 2, per mode)  dE/dt = -(adot/a) <chi| (hbar c/a) alpha.k |chi>  equals  -(adot/a) (p c)^2/E  per unit norm,
p = hbar|k|/a, E = sqrt(p^2 c^2 + m^2 c^4), which is dE/dt of E(t) at fixed k, i.e. dp/dt = -(adot/a) p.

Method.  S57 is executed in-process (its stdout captured, its exit code asserted) and its objects h(t,k) [hk], d_t h [dh],
alpha, beta, the plane-wave kinetic density [kin_pw] are taken from its namespace -- no re-typed copy of h.
Representation-free core: spectral projectors P_+- = (1 +- h/E)/2 with E^2 reduced modulo E^2 = (hbar c|k|/a)^2 + m^2 c^4, so every
statement holds for every state (both spins) in an eigenspace.  Second route: explicit eigenvectors at exact rational data with
rational E (Pythagorean triples), non-unit hbar, c, a.  Scope: the on-shell evolution i hbar d_t chi = h chi (S57) is used to
show that the equality holds at the instant only; for m != 0 the state leaves the eigenspace and the second derivatives differ.
Exact zero tests (expand / polynomial remainder), controls three-way.
"""
import contextlib
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _jets53 import Ledger3                                            # noqa: E402  (also puts the repository root on sys.path)
import sympy as sp                                                     # noqa: E402
from sympy import Matrix, Rational, eye, zeros, I as iu               # noqa: E402

L3 = Ledger3("S62", "FLRW: -(adot/a)<alpha.k term> = -(adot/a)(pc)^2/E = dE/dt|_k for an instantaneous eigenmode (Appendix A 2)")

# ============================================================================ S57 executed in-process
S57 = os.path.join(HERE, "s57_flrw.py")
ns = {"__file__": S57, "__name__": "s57_flrw_in_s62"}
buf = io.StringIO()
exit57 = "no SystemExit"
with contextlib.redirect_stdout(buf):
    try:
        exec(compile(open(S57).read(), S57, "exec"), ns)
    except SystemExit as e:
        exit57 = e.code
out57 = buf.getvalue()
m57 = re.search(r"^--- S57: (\d+) checks, (.*)$", out57, re.M)
n57_fail = sum(1 for line in out57.splitlines() if "[FAIL]" in line or "[CTRL SURVIVED]" in line)
L3.check(f"S57 executed in-process: exit code {exit57}, summary '{m57.group(0)[4:] if m57 else None}', {n57_fail} FAIL lines",
         exit57 == 0 and m57 is not None and m57.group(2) == "OK" and n57_fail == 0)
hk, dh57, alpha, beta = ns["hk"], ns["dh"], ns["alpha"], ns["beta"]
kv, a, ad, t = ns["kv"], ns["a"], ns["ad"], ns["t"]
hbar, c, m = ns["hbar"], ns["c"], ns["m"]
kin_pw, ww, uu = ns["kin_pw"], ns["ww"], ns["uu"]
I4 = eye(4)


def iszero(M):
    if hasattr(M, "applyfunc"):
        return all(sp.expand(sp.numer(sp.together(sp.expand(x)))) == 0 for x in M)
    return sp.expand(sp.numer(sp.together(sp.expand(M)))) == 0


# ============================================================================ invariants and identification of h
ksq = sum(k_**2 for k_ in kv)
pc2 = hbar**2 * c**2 * ksq / a**2                                      # (p c)^2
Esq = pc2 + m**2 * c**4
L3.check("Dirac algebra of S57's alpha^k = g^0 g^k, beta = g^0: {alpha^i, alpha^j} = 2 delta, {alpha^i, beta} = 0, beta^2 = 1",
         all(iszero(alpha[i] * alpha[j] + alpha[j] * alpha[i] - 2 * (1 if i == j else 0) * I4) for i in (1, 2, 3) for j in (1, 2, 3))
         and all(iszero(alpha[i] * beta + beta * alpha[i]) for i in (1, 2, 3)) and iszero(beta * beta - I4))
Kin = (hk - m * c**2 * beta).applyfunc(sp.expand)                      # kinetic part, taken from S57's h
L3.check("S57's h(t,k): Hermitian, h - beta m c^2 = (hbar c/a) alpha.k, h^2 = [(hbar c|k|/a)^2 + m^2 c^4] 1",
         iszero(hk - hk.H) and iszero(Kin - hbar * c / a * sum((kv[j] * alpha[j + 1] for j in range(3)), zeros(4)))
         and iszero(hk * hk - Esq * I4))
dh = hk.diff(t)
L3.check("d_t h at fixed comoving k = -(adot/a)(h - beta m c^2) (and = S57's dh)", iszero(dh + ad / a * Kin) and iszero(dh - dh57))
L3.check("manuscript integrand (S57 kin_pw: plane-wave value of chibar[-i hbar c gamma^k d<->_k/(2a)] chi) = <chi|(hbar c/a) alpha.k|chi>",
         iszero((ww * Kin * uu)[0, 0] - kin_pw))
p = hbar * sp.sqrt(ksq) / a
Et = sp.sqrt(Esq)
L3.check("dp/dt = -(adot/a) p at fixed k, p = hbar|k|/a", iszero(sp.diff(p, t) + ad / a * p))
L3.check("dE/dt of E(t) = sqrt(p^2 c^2 + m^2 c^4) at fixed k: E dE/dt = -(adot/a)(pc)^2", iszero(sp.diff(Et, t) * Et + ad / a * pc2))

# ============================================================================ representation-free: spectral projectors
E = sp.Symbol("E", positive=True)
REL = sp.Poly(E**2 - Esq, E)


def red(M, rel=REL):
    """Exact zero test modulo E^2 = (pc)^2 + (mc^2)^2: numerator as a polynomial in E, remainder by the monic relation."""
    items = list(M) if hasattr(M, "applyfunc") else [M]
    for x in items:
        num = sp.expand(sp.numer(sp.together(sp.expand(x))))
        if num == 0:
            continue
        if sp.expand(sp.Poly(num, E).rem(rel).as_expr()) != 0:
            return False
    return True


P = {s: (I4 + s * hk / E) / 2 for s in (+1, -1)}
dEdt = -(ad / a) * pc2 / E                                             # = d/dt sqrt(Esq), by the check above
L3.check("P_+- = (1 +- h/E)/2: P^2 = P, h P_+- = +-E P_+-, P_+ P_- = 0, P_+ + P_- = 1",
         all(red(P[s] * P[s] - P[s]) and red(hk * P[s] - s * E * P[s]) for s in (1, -1)) and red(P[1] * P[-1]) and red(P[1] + P[-1] - I4))
for s, name in ((1, "positive"), (-1, "negative")):
    L3.check(f"{name}-energy eigenspace: P (hbar c/a alpha.k) P = {'+' if s > 0 else '-'}((pc)^2/E) P (every state, both spins)",
             red(P[s] * Kin * P[s] - s * pc2 / E * P[s]))
    L3.check(f"{name}-energy eigenspace: P (d_t h) P = -(adot/a) P (alpha.k term) P = {'+' if s > 0 else '-'}(dE/dt) P, dE/dt = -(adot/a)(pc)^2/E",
             red(P[s] * dh * P[s] - s * dEdt * P[s]) and red(P[s] * dh * P[s] + ad / a * P[s] * Kin * P[s]))
L3.control("whole energy redshifting: P_+ (d_t h) P_+ = -(adot/a) E P_+  (m != 0)", red(P[1] * dh * P[1] + ad / a * E * P[1]))
L3.control("negative-energy state with the positive-energy rate: P_- (d_t h) P_- = +(dE/dt) P_-", red(P[-1] * dh * P[-1] - dEdt * P[-1]))
L3.control("superposition of +E and -E at the same k has no interference in <alpha.k term>: P_- (alpha.k term) P_+ = 0 (m != 0)",
           red(P[-1] * Kin * P[1]))
L3.control("eigenmode preserved by the evolution: P_- (d_t h) P_+ = 0 (m != 0)", red(P[-1] * dh * P[1]))
# massless: h(t) = const matrix / a(t), so [h(t), h(t')] = 0 and the eigenspaces do not move
L3.check("m = 0: a(t) h(t,k) is t-independent, so P_+- are constant and an eigenmode stays an eigenmode for all t",
         iszero((hk.xreplace({m: 0}) * a).diff(t)))
REL0 = sp.Poly(E**2 - pc2, E)                                          # E = pc for m = 0
red0 = lambda M: red(M.xreplace({m: 0}), REL0)
L3.check("m = 0: P_- (d_t h) P_+ = 0 and P_- (alpha.k term) P_+ = 0", red0(P[-1] * dh * P[1]) and red0(P[-1] * Kin * P[1]))
L3.control("m = 0: whole energy redshifting (pc)^2/E = E, the control cannot discriminate", red0(P[1] * dh * P[1] + ad / a * E * P[1]),
           expect="NOT DISCRIMINATING")

# ============================================================================ explicit eigenvectors at exact rational data
add_ = sp.Symbol("addot")
d2h = hk.diff(t, 2)
dEt, d2Et = sp.diff(Et, t), sp.diff(Et, t, 2)
CASES = [
    # label, hbar, c, a, adot, addot, |k| direction, |k|, m        ->  pc, mc^2, E
    ("contracting, m != 0", Rational(3, 2), Rational(5, 4), Rational(7, 3), Rational(-5, 4), Rational(3, 11),
     (Rational(2, 3), Rational(-1, 3), Rational(2, 3)), Rational(224, 75), Rational(144, 125)),          # pc = 12/5, mc^2 = 9/5, E = 3
    ("expanding, m != 0", Rational(2, 3), Rational(3), Rational(5, 2), Rational(5, 7), Rational(-2, 3),
     (Rational(3, 7), Rational(6, 7), Rational(2, 7)), Rational(75, 16), Rational(2, 9)),                  # pc = 15/4, mc^2 = 2, E = 17/4
    ("massless", Rational(3, 2), Rational(5, 4), Rational(7, 3), Rational(-5, 4), Rational(3, 11),
     (Rational(2, 3), Rational(-1, 3), Rational(2, 3)), Rational(224, 75), Rational(0)),                   # pc = E = 12/5
]
for label, hb, cc, a0, ad0, add0, nhat, kmag, mm in CASES:
    assert sum(x**2 for x in nhat) == 1
    vals = {hbar: hb, c: cc, m: mm, **{kv[j]: kmag * nhat[j] for j in range(3)}}
    dsub = {sp.Derivative(a, (t, 2)): add0, sp.Derivative(a, t): ad0}
    sub = lambda z: (z.xreplace(dsub).xreplace({a: a0}).xreplace(vals)).applyfunc(sp.expand) if hasattr(z, "applyfunc") \
        else sp.expand(sp.sympify(z).xreplace(dsub).xreplace({a: a0}).xreplace(vals))
    hj, dhj, d2hj, Kj = sub(hk), sub(dh), sub(d2h), sub(Kin)
    pcv, mc2 = hb * cc * kmag / a0, mm * cc**2
    Ev = sp.sqrt(pcv**2 + mc2**2)
    tg = f"[{label}: pc = {pcv}, mc^2 = {mc2}, E = {Ev}, a = {a0}, adot = {ad0}]"
    L3.check(f"{tg} E rational, h^2 = E^2, dE/dt from E(t) = -(adot/a)(pc)^2/E = {sub(dEt)}",
             Ev.is_Rational and iszero(hj * hj - Ev**2 * I4) and sp.expand(sub(dEt) + ad0 / a0 * pcv**2 / Ev) == 0)
    dEv, d2Ev = sub(dEt), sub(d2Et)
    Pj = {s: (I4 + s * hj / Ev) / 2 for s in (1, -1)}
    states = {s: [Pj[s][:, k] for k in range(4) if any(x != 0 for x in Pj[s][:, k])] for s in (1, -1)}
    for s in (1, -1):
        ok_rate, ok_kin, ok_whole, ok_wrong, ok_d2, ok_d2c = True, True, True, True, True, True
        for u_ in states[s]:
            nrm = sp.expand((u_.H * u_)[0, 0])
            rate = sp.expand((u_.H * dhj * u_)[0, 0]) / nrm
            kin = sp.expand((u_.H * Kj * u_)[0, 0]) / nrm
            ok_rate &= sp.expand(rate - s * dEv) == 0 and sp.expand(rate + ad0 / a0 * kin) == 0
            ok_kin &= sp.expand(kin - s * pcv**2 / Ev) == 0
            ok_whole &= sp.expand(rate + ad0 / a0 * s * Ev) == 0
            ok_wrong &= sp.expand(rate - dEv) == 0
            # on-shell second derivative at the instant: d^2<h>/dt^2 = <d_t^2 h> + (i/hbar)<[h, d_t h]>
            d2 = sp.expand((u_.H * d2hj * u_)[0, 0] + (iu / hb) * (u_.H * (hj * dhj - dhj * hj) * u_)[0, 0]) / nrm
            defect = -(ad0 / a0)**2 * pcv**2 * mc2**2 / Ev**3
            ok_d2 &= sp.expand(d2 - s * d2Ev - s * defect) == 0
            ok_d2c &= sp.expand(d2 - s * d2Ev) == 0
        sg = "+" if s > 0 else "-"
        L3.check(f"{tg} {sg}E eigenvectors ({len(states[s])}): rate <d_t h>/<1> = -(adot/a)<alpha.k term>/<1> = {sg}dE/dt", ok_rate)
        L3.check(f"{tg} {sg}E eigenvectors: <alpha.k term>/<1> = {sg}(pc)^2/E", ok_kin)
        L3.check(f"{tg} {sg}E eigenvectors: d^2<h>/dt^2 (on shell, at the instant) = {sg}[d^2E/dt^2 - (adot/a)^2 (pc)^2 (mc^2)^2/E^3]", ok_d2)
        if s == 1:
            L3.control(f"{tg} whole energy redshifting, rate = -(adot/a) E", ok_whole, expect="NOT DISCRIMINATING" if mm == 0 else "KILLED")
            L3.control(f"{tg} eigenmode follows E(t) to second order: d^2<h>/dt^2 = d^2E/dt^2", ok_d2c,
                       expect="NOT DISCRIMINATING" if mm == 0 else "KILLED")
        else:
            L3.control(f"{tg} -E eigenvectors with the positive-energy rate +dE/dt", ok_wrong)
    if mm != 0:
        up, um = states[1][0], states[-1][0]
        sup = up + 2 * um / 3
        kin_sup = sp.expand((sup.H * Kj * sup)[0, 0]) / sp.expand((sup.H * sup)[0, 0])
        L3.control(f"{tg} superposition u_+ + (2/3) u_- obeys <alpha.k term>/<1> = (pc)^2/E", sp.expand(kin_sup - pcv**2 / Ev) == 0)

L3.finish()
