# Verification ledger for `Main.tex`

Step-by-step exact-sympy verification of the calculation chain of *Fermion quantum field theory on curved and
non-inertial backgrounds in standard-Minkowski form*. Each step is one short script in `steps/`, prints a
`[PASS]`/`[FAIL]` line per identity, and fixes the intermediate results the later steps rely on. The conventions
used by every script are collected in `CONVENTIONS.md`; the line numbers quoted below refer to the `Main.tex`
source at submission.

```
python run_all.py
```

Arithmetic is exact throughout (sympy `Rational`, symbolic radicals, exact first-order jets of a generic vierbein
at a point); there is no floating point anywhere.

## Summary

| | |
|---|---|
| Steps | 23 (`S00`–`S43`), following the order of the manuscript |
| Checks | 307, all passing |
| Coverage | Sec. II (setup, LLTs, ADM decomposition), Sec. III (field redefinition), Sec. IV (applications) |
| Asserted controls (identities that *must* fail) | S02, S12, S36, S37, S43 |
| Convention remarks (no change to any result) | R1 (S21), R2 (S32), R3 (S01), and the spin-connection slot order |

Every displayed result of the manuscript that the ledger touches — the ADM decomposition, the redefinition matrix
`K`, the frame-fixing boost, the boosted vierbein `^χE`, the Born-rule inner product, the equal-time
anticommutator, the rest-energy term, the ADM form after the redefinition, the gravito-magnetic coefficient, the
even/odd split and Eq. (NR) — is reproduced exactly.

Several steps do not only confirm an identity but also assert that a deliberately altered version of it *fails*
(the "asserted controls" above): a wrong sign of `Γ_μ` or the alternative spin-connection slot order (S02, S36,
S37), the ADM Clifford relation without the shift term `N^iN^j/N²` (S12), and an extra `γ^0` in the odd operator,
which flips the sign of the non-relativistic kinetic term (S43). These controls show that the corresponding
checks are discriminating rather than trivially satisfied.

## Section II — setup, LLTs, ADM decomposition

| Step | Manuscript claim (line) | Method | Result |
|---|---|---|---|
| S00 | Clifford algebra `{γ^I,γ^J}=2η^{IJ}`, mostly minus (405, 414); Hermiticity; even/odd blocks (840) | Dirac representation, exact | PASS (11) |
| S01 | `T=exp(λ[γ,γ]/8)`, `Λ=exp(λJ/2)`, `γ^0T†=T⁻¹γ^0`, `(Λ⁻¹)^I_J=Λ_J^I`, orientation `Tγ^IT⁻¹=Λ_J^Iγ^J` implied by `E'=Λ_J^I E` and `γ'^μ=Tγ^μT⁻¹` (450–452) | finite boost and rotation in closed form, standard `J^{IJ}` | PASS (10). The printed vierbein law is consistent with `γ'^μ = Tγ^μT⁻¹` for the standard generators. |
| S02 | `E^μ_I e_μ^J=δ` (406); `{γ^μ,γ^ν}=2g^{μν}` (414); `ω` antisymmetric; vierbein postulate (444); `∇_μγ^μ=0` (567); alternative slot-I `ω` = `−`(manuscript slot-J `ω`) | exact jets of a generic vierbein, two seeds | PASS (24) with the manuscript `ω`; asserted controls: `−ω` and the opposite postulate sign fail |
| S10 | `n_μ=N∂_μct`, `N=1/√(c²g^{μν}∂t∂t)`, `n·n=1`, projector `h`, `h^{σρ}∂_σct=0`, `γ_t=nγ/N=γ^μ∂_μct`, `γ_t²=1/N²` (482–546) | fully symbolic `g^{μν}`, `∂_μt` | PASS (7) |
| S11 | dual bases, completeness, `τ=Nn+N^μ`, `n^μ∂_μy^i=−N^i/N`, `h^{μν}` and `h_{μν}` projections, `h^{ij}h_{jk}=δ`, `g^{(y)ΩΞ}` (539–558) | exact rational data, two seeds | PASS (24) |
| S12 | `γ^μD_μ=γ_tD_t+γ^{(y)i}D_i` (551); ADM Clifford incl. shift term `2(h^{ij}+N^iN^j/N²)` (557) | exact, nonzero shift | PASS (12); asserted control: the naive form without `N^iN^j` fails |
| S13 | constant-foliation-time: `N=(g^{00})^{-1/2}`, `n^μ=Ng^{μ0}`, `N^μ=(0,v^i−N²g^{i0})` (514–521); co-moving Minkowski `n_I=v_I/c`, `N=1` (525) | symbolic | PASS (8) |
| S14 | `√(-g^{(y)})=N√(-h)`, `dΣ=dσ√(-g)/N=d³y√(-h)`, ADM block form of `g^{(y)}_{ΩΞ}` (581–590) | exact | PASS (16) |
| S20 | adjoint structure `γ^0Γ_μ†γ^0=−Γ_μ`; `∂_μ√-g=√-g Γ^ν_{νμ}`; formal sum of Dirac and adjoint equation (565–567) | exact jets + symbolic spinors | PASS (3); uses `∇_μγ^μ=0` from S02 |
| S21 | `π_ψ=iħ√-g ψ̄γ_t/2` (604); Dirac bracket `N²γ_t/(iħ√-g)` from the printed constraints (610); anticommutator `N nγ/√-g=N²γ_t/√-g`, y-form `Nγ_t/√-h`, positivity (617–621) | exact; linear-constraint Dirac-bracket engine | PASS (8). Remark R1 on the bracket convention. |

## Section III — field redefinition

| Step | Manuscript claim (line) | Method | Result |
|---|---|---|---|
| S30 | `K⁻²=√-g γ^0γ_t`, `det K⁻²=(-g)²/N⁴`, Hermitian, positive definite for `E^{(n)}_0>0` (638–641) | rational hyperboloid points + symbolic | PASS (18) |
| S31 | `K=(-g)^{-1/4}√N C^±_Iγ^0γ^I`, `C^±` (645–652); `C^±·C^±=±1`; `K⁻²` reproduced; uniqueness in the Clifford span (4 solutions = `±K^+`, `±K^-`); `√-g Kγ^0γ_tK=1`; `√-g Kγ^0K=±Nγ^0` (rest-energy sign of the minus branch, 669); continuous limit (730) | exact, `sp.solve` | PASS (23) |
| S32 | `C^+_Iγ^0γ^I=exp(θ_iγ^0γ^i/2)`, `θ_i/Arcosh E_0=−E_i/|E|` (661–665); minus solution `(E_i/|E|)γ^0γ^iT⁻¹` (668); `T_{γ0}=exp(λ[γ,γ]/8)` with `λ_{0i}=−θ_i`; `γ^0T†γ^0=T⁻¹` | symbolic `s=sinh(θ/2)`, ODE characterization of exp, three directions | PASS (25). Remark R2 on the global sign of the minus branch. |
| S33 | explicit `Λ_I^J` components (673); `Λ_I^JE^{(n)}_J=δ^0_I`; `NTγ_tT⁻¹=γ^0`; Lorentz, `det=1`; `Λ=exp(λJ/2)` with the same `λ` as `T` | exact + symbolic | PASS (18) |
| S34 | `^χE^μ_J=E^μ_IΛ_J^I`, `γ_χ^μ=Tγ^μT⁻¹=^χE^μ_Jγ^J`, `^χE^μ_0=n^μ`, explicit `^χE^μ_î` (703), Schwinger gauge `n·^χE_0=1`, `n·^χE_î=0`, `{γ_χ,γ_χ}=2g`, `nγ_χ=γ^0` | exact, generic vierbein, two points | PASS (16) |
| S35 | `ψ̄=χ̄(-g)^{-1/4}√N T` (694); `√-g ψ̄γ_tψ=χ̄γ^0χ`; `√-g ψ̄ψ=Nχ̄χ`; `{χ,χ̄}=γ^0` (770); rescaling drops out of the symmetrized derivative; `ψ=T⁻¹χ` gives `Γ^{(χ)}=TΓT⁻¹+T∂T⁻¹`; diffeo weight `|det|^{-1/2}` (658) | exact + symbolic algebra | PASS (14), incl. the y-coordinate kernel with `K_y` built from `N√-h` |
| S36 | LLT covariance `γ'^μD'_μ(Tψ)=Tγ^μD_μψ` with `Γ'` from `ω'` of `E'` (450–452) | exact jets; finite boost, finite rotation, infinitesimal generic `λ_{IJ}(x)` | PASS (9) with the manuscript `ω`; asserted control: the alternative slot-I `ω` fails in all three cases |
| S37 | Eq. (modSpin): `ω^{(χ)}[γ,γ]/8` from `^χE` equals the substitution result `TΓT⁻¹+T∂T⁻¹` (722–727) | exact jets of `E^{(n)}(x)` on the hyperboloid | PASS (12) with the manuscript `ω`; asserted control: the alternative slot-I `ω` fails |
| S38 | `L=χ̄[iħc/2(γ^0𝔇_t+Nγ_χ^{(y)i}𝔇_i)−Nmc²]χ`, ADM Clifford after redefinition (742–747) | exact, nonzero shift, lapse `N = 3/2` and `2/5` | PASS (10) |

## Section IV — applications

| Step | Manuscript claim (line) | Method | Result |
|---|---|---|---|
| S40 | Schwarzschild `√-g=r²sinθ`, `N=√(1−r_S/r)`, singular at the horizon (808–812) | symbolic | PASS (4) |
| S41 | `L_sm=χ†(iħc/4)[γ^i,γ^j](∂_iδn_j−∂_i𝔥_{j0}/2)χ` (826) from `iħcNχ̄{Γ^{(χ)},γ_χ}χ/2` with `Γ^{(χ)}=TΓT⁻¹+T∂T⁻¹` | first order in `ε`, symbolic functions `𝔥_{μν}(x)`, `δn_i(x)` | PASS (12): exact, no extra terms, independent of the sign of `Γ_μ` (the `ω` term drops out in symmetric gauge) |
| S42 | even/odd operators before (866–871) and after (881–885) redefinition; flat-space form (860); `O_χ` has no time derivative because `n·^χE_î=0` | exact | PASS (15) |
| S43 | Eq. (NR): odd `O(m^0)` term cancels, even `O(1/m)` part `(O←²−2O←O→+O→²)/(8m)`; remainder is `E`-`O` mixed; second step changes the even sector only at `O(1/m²)`; plane-wave sign gives `−ħ²k²/2m` | noncommutative formal algebra + exact plane wave | PASS (8); asserted control: an extra `γ^0` in `O` flips the kinetic sign to `+ħ²k²/2m` |

## Convention notes

These are remarks on conventions, not corrections; no result of the manuscript changes.

* **Spin connection, slot order (S02, S36, S37).** The manuscript uses
  `ω_{μIJ} = g_{νλ}E^λ_I(∂_μE^ν_J + Γ^ν_{μσ}E^σ_J)`, with the derivative on the second local slot, together with
  `Γ_μ = +ω_{μIJ}[γ^I,γ^J]/8` and the vierbein postulate `∂_μE^ν_I + Γ^ν_{μρ}E^ρ_I + ω_{μI}{}^JE^ν_J = 0`. The
  ledger follows that convention (`OMEGA_SLOT = "J"` in `common.py`). Because `ω` is antisymmetric, putting the
  derivative on the first slot instead amounts to `ω → −ω`, and the pair (`ω`, `Γ_μ`) would then be inconsistent:
  the ledger keeps this alternative as an asserted control which must **fail**, in S02 (`∇_μγ^μ = 0`), S36 (local
  Lorentz covariance of the Dirac operator for a finite boost, a finite rotation and a generic infinitesimal LLT)
  and S37 (Eq. (modSpin)). Setting `OMEGA_SLOT = "I"` turns those steps red by design, which is what demonstrates
  that these checks are sensitive to the convention. Nothing downstream depends on the choice: S41 shows that the
  `ω` contribution to the gravito-magnetic term drops out at linear order in symmetric gauge, so the coefficient
  of line 826 is independent of the sign of `Γ_μ`.
* **R1 (S21) — Poisson-bracket convention.** The printed constraint pair `π_ψ − iħ√-g ψ̄γ_t/2 ≈ 0`,
  `π_ψ̄ + iħ√-g γ_tψ/2 ≈ 0` with `{ψ_a,π_b}_P = δ_ab` reproduces `{ψ,ψ̄}_D = N²γ_t/(iħ√-g)` exactly when the Poisson
  bracket is antisymmetric (c-number-like derivatives). With a graded-symmetric odd bracket the two constraints
  would carry the same sign; the quantized kernel `N²γ_t/√-g` is the same either way.
* **R2 (S32) — global sign of the minus branch.** `(E_î/E)γ^0γ^î T_{γ0}⁻¹` equals `−C^-_Iγ^0γ^I`, i.e. the minus
  solution up to the global sign that the manuscript declares physically irrelevant.
* **R3 (S01) — vector generators.** The generators `J^{IJ}` are not written out in the manuscript. With the
  standard choice `(J^{IJ})^K_L = η^{IK}δ^J_L − η^{JK}δ^I_L`, the printed law `E'^μ_I = Λ_J^I E^μ_J` is exactly the
  one implied by `γ'^μ = Tγ^μT⁻¹` (with the opposite sign of `J` one would need `Λ^I_J`).
