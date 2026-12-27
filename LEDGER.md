# Verification ledger

Step-by-step exact-sympy verification of the calculation chain of *Fermion quantum field theory on curved and
non-inertial backgrounds in standard-Minkowski form*, in its revised version. Each step is one script in `steps/`,
prints a `[PASS]`/`[FAIL]` line per identity, and fixes the intermediate results the later steps rely on. The
conventions used by every script are collected in `CONVENTIONS.md`.

How the manuscript is quoted: bare numbers in parentheses, which occur in the steps `S00`–`S43` of the first
release, are line numbers of the `Main.tex` source at submission. The steps added for the revised version quote
sections and equation names, for example Eq. (EnergyAfterRed) for the label `eq:EnergyAfterRed` of the source.
The letters (a), (b), … in the scripts label claims within a group of related steps, so a single step need not start at
(a) or use every letter.

```
python run_all.py -j 4
```

Arithmetic is exact throughout (sympy `Rational`, symbolic radicals, exact first-order jets of a generic vierbein
at a point); there is no floating point anywhere.

## Summary

| | |
|---|---|
| Steps | 50: 23 of the first release (`S00`–`S43`) and 27 added for the revised manuscript |
| Checks | 3450, all passing |
| Coverage | Sec. II (setup, LLTs, ADM decomposition), Sec. III (field redefinition), Sec. IV (applications), Appendix A (Kerr and FLRW) |
| Asserted controls (identities that *must* fail) | S01, S02, S12, S21, S22, S32, S33, S35, S36, S37, S39, S43, S44, S45 and most steps from S50 on |
| Convention remarks | R1 (S21, S22), R2 (S32), R3 (S01, S39), and the spin-connection slot order |

Every displayed result of the manuscript that the ledger touches — the ADM decomposition, the redefinition matrix
`K`, the frame-fixing boost, the boosted vierbein `^χE`, the Born-rule inner product, the equal-time
anticommutator, the rest-energy term, the ADM form after the redefinition, the spacetime-magnetic coefficient, the
Eulerian energy density and its relation to the Hamiltonian density, the even/odd split and Eq. (NR), the
accelerated and rotating observer, and the Kerr and FLRW examples — is reproduced exactly. What no script covers is
listed under *What is not checked by a script*.

Many steps do not only confirm an identity but also assert that a deliberately altered version of it *fails*
(the "asserted controls" above). Examples: a wrong sign of `Γ_μ` or the alternative spin-connection slot order (S02,
S36, S37), the ADM Clifford relation without the shift term `N^iN^j/N²` (S12), an extra `γ^0` in the odd operator,
which flips the sign of the non-relativistic kinetic term (S43), and the energy relation without its divergence term
(S68). These controls show that the corresponding checks are discriminating rather than trivially satisfied. A step
prints `KILLED` for a control that fails as required, and `NOT DISCRIMINATING` for an alteration to which the
identity is insensitive for a stated reason.

## Section II — setup, LLTs, ADM decomposition

| Step | Manuscript claim (line) | Method | Result |
|---|---|---|---|
| S00 | Clifford algebra `{γ^I,γ^J}=2η^{IJ}`, mostly minus (405, 414); Hermiticity; even/odd blocks (840) | Dirac representation, exact | PASS (11) |
| S01 | `T=exp(λ[γ,γ]/8)`, `Λ=exp(λJ/2)`, `γ^0T†=T⁻¹γ^0`, `(Λ⁻¹)^I_J=Λ_J^I`, orientation `Tγ^IT⁻¹=Λ_J^Iγ^J`, vierbein laws `E'^μ_I=Λ_I^J E^μ_J`, `e'_μ^I=Λ^I_J e_μ^J` implied by `γ'^μ=Tγ^μT⁻¹` (450–452) | finite boost and rotation in closed form, standard `J^{IJ}`, generic vierbein | PASS (15); asserted control: the other index order `Λ_J^I E^μ_J` fails for a rotation. Remark R3. |
| S02 | `E^μ_I e_μ^J=δ` (406); `{γ^μ,γ^ν}=2g^{μν}` (414); `ω` antisymmetric; vierbein postulate (444); `∇_μγ^μ=0` (567); alternative slot-I `ω` = `−`(manuscript slot-J `ω`) | exact jets of a generic vierbein, two seeds | PASS (24) with the manuscript `ω`; asserted controls: `−ω` and the opposite postulate sign fail |
| S10 | `n_μ=N∂_μct`, `N=1/√(c²g^{μν}∂t∂t)`, `n·n=1`, projector `h`, `h^{σρ}∂_σct=0`, `γ_t=nγ/N=γ^μ∂_μct`, `γ_t²=1/N²` (482–546) | fully symbolic `g^{μν}`, `∂_μt`; the two identities for `γ_t` with a generic rational vierbein | PASS (7) |
| S11 | dual bases, completeness, `τ=Nn+N^μ`, `n^μ∂_μy^i=−N^i/N`, `h^{μν}` and `h_{μν}` projections, `h^{ij}h_{jk}=δ`, `g^{(y)ΩΞ}` (539–558) | exact rational data, two seeds | PASS (24) |
| S12 | `γ^μD_μ=γ_tD_t+γ^{(y)i}D_i` (551); ADM Clifford incl. shift term `2(h^{ij}+N^iN^j/N²)` (557) | exact, nonzero shift | PASS (12); asserted control: the naive form without `N^iN^j` fails |
| S13 | constant-foliation-time: `N=(g^{00})^{-1/2}`, `n^μ=Ng^{μ0}`, `N^μ=(0,v^i−N²g^{i0})` (514–521); co-moving Minkowski `n_I=v_I/c`, `N=1` (525) | symbolic | PASS (8) |
| S14 | `√(-g^{(y)})=N√(-h)`, `dΣ=dσ√(-g)/N=d³y√(-h)`, ADM block form of `g^{(y)}_{ΩΞ}` (581–590) | exact | PASS (16) |
| S20 | adjoint structure `γ^0Γ_μ†γ^0=−Γ_μ`; `∂_μ√-g=√-g Γ^ν_{νμ}`; formal sum of Dirac and adjoint equation (565–567) | exact jets + symbolic spinors | PASS (3); uses `∇_μγ^μ=0` from S02 |
| S21 | `π_ψ=iħ√-g ψ̄γ_t/2` (604); Dirac bracket `N²γ_t/(iħ√-g)` from the printed constraints (610); anticommutator `N nγ/√-g=N²γ_t/√-g`, y-form `Nγ_t/√-h`, positivity (617–621) | exact; momenta by differentiating the kinetic term with respect to `∂_tψ`, `∂_tψ̄` for a generic vierbein and foliation; linear-constraint Dirac-bracket engine, antisymmetric Poisson bracket | PASS (12). Remark R1 on the bracket convention. |
| S22 | Sec. II C: symmetric graded Poisson bracket `{ψ_a,π_{ψ,b}}_P=δ_ab`, `{ψ̄_a,π_{ψ̄,b}}_P=−δ_ab` with the printed second-class constraints gives the printed Dirac bracket and, by `iħ{·,·}_D→{·,·}`, the anticommutator `N²γ_t/√-g` (positivity: S21); inner product written with the canonical momenta; redefined field `{χ_a,χ̄_b}_D=γ^0_ab/(iħ)` | exact; graded Dirac bracket of linear constraints | PASS (21); asserted controls: `+δ` for both pairs, or a flipped sign in the second constraint, leaves no Dirac bracket |

## Section III — field redefinition

| Step | Manuscript claim (line) | Method | Result |
|---|---|---|---|
| S30 | `K⁻²=√-g γ^0γ_t`, `det K⁻²=(-g)²/N⁴`, Hermitian, positive definite for `E^{(n)}_0>0` (638–641) | rational hyperboloid points + symbolic | PASS (18) |
| S31 | `K=(-g)^{-1/4}√N C^±_Iγ^0γ^I`, `C^±` (645–652); `C^±·C^±=±1`; `K⁻²` reproduced; uniqueness in the Clifford span (4 solutions = `±K^+`, `±K^-`); `√-g Kγ^0γ_tK=1`; `√-g Kγ^0K=±Nγ^0` (rest-energy sign of the minus branch, 669); continuous limit (730) | exact, `sp.solve` | PASS (23) |
| S32 | `C^+_Iγ^0γ^I=exp(θ_iγ^0γ^i/2)`, `θ_i/Arcosh E_0=−E_i/|E|` (661–665); minus solution `C^-_Iγ^0γ^I=−(E_i/|E|)γ^0γ^iT⁻¹` (668); `T_{γ0}=exp(λ[γ,γ]/8)` with `λ_{0i}=−θ_i`; `γ^0T†γ^0=T⁻¹` | symbolic `s=sinh(θ/2)`, ODE characterization of exp, three directions | PASS (28); asserted control: the minus solution without its sign fails. Remark R2. |
| S33 | explicit `Λ_I^J` components (673); `Λ_I^JE^{(n)}_J=δ^0_I`; `NTγ_tT⁻¹=γ^0`; Lorentz, `det=1`; `Λ=exp(λJ/2)` with the same `λ` as `T` | exact + symbolic; ODE characterization of exp in the rapidity, two directions | PASS (22); asserted control: the opposite sign of `λ` fails. The check of `Λ=exp(λJ/2)` was listed in the first release but not executed there. |
| S34 | `^χE^μ_J=E^μ_IΛ_J^I`, `γ_χ^μ=Tγ^μT⁻¹=^χE^μ_Jγ^J`, `^χE^μ_0=n^μ`, explicit `^χE^μ_î` (703), Schwinger gauge `n·^χE_0=1`, `n·^χE_î=0`, `{γ_χ,γ_χ}=2g`, `nγ_χ=γ^0` | exact, generic vierbein, two points | PASS (16) |
| S35 | `ψ̄=χ̄(-g)^{-1/4}√N T` (694); `√-g ψ̄γ_tψ=χ̄γ^0χ`; `√-g ψ̄ψ=Nχ̄χ`; `{χ,χ̄}=γ^0` (770); rescaling drops out of the symmetrized derivative; `ψ=T⁻¹χ` gives `Γ^{(χ)}=TΓT⁻¹+T∂T⁻¹`; diffeo weight `|det|^{-1/2}` (658) | exact + symbolic algebra; `K⁻¹` computed anew after a generic coordinate transformation of vierbein and foliation | PASS (17), incl. the y-coordinate kernel with `K_y` built from `N√-h`; asserted controls: the opposite sign of `T∂T⁻¹`, and scalar or full-density weight, fail |
| S36 | LLT covariance `γ'^μD'_μ(Tψ)=Tγ^μD_μψ` with `Γ'` from `ω'` of `E'` (450–452) | exact jets; finite boost, finite rotation, infinitesimal generic `λ_{IJ}(x)` | PASS (9) with the manuscript `ω`; asserted control: the alternative slot-I `ω` fails in all three cases |
| S37 | Eq. (modSpin): `ω^{(χ)}[γ,γ]/8` from `^χE` equals the substitution result `TΓT⁻¹+T∂T⁻¹` (722–727) | exact jets of `E^{(n)}(x)` on the hyperboloid | PASS (12) with the manuscript `ω`; asserted control: the alternative slot-I `ω` fails |
| S38 | `L=χ̄[iħc/2(γ^0𝔇_t+Nγ_χ^{(y)i}𝔇_i)−Nmc²]χ`, ADM Clifford after redefinition (742–747) | exact, nonzero shift, lapse `N = 3/2` and `2/5` | PASS (10) |
| S39 | Sec. III A: for a local Lorentz transformation `ψ'=Tψ` at fixed foliation, `χ'=T'_{γ0}T T_{γ0}⁻¹χ` is a local spatial rotation that commutes with `γ^0`, keeps the Schwinger time gauge and leaves the redefined Lagrangian invariant | exact jets; pure boost, pure rotation and boost with rotation, all position dependent; `Γ^{(χ')}` computed from `^{χ'}E` alone | PASS (51); asserted controls: transposed `Λ`, connection without its inhomogeneous term, and unchanged connection fail |

## Section IV A, B — Newtonian and spacetime-magnetic potentials

| Step | Manuscript claim (line, section or equation) | Method | Result |
|---|---|---|---|
| S40 | Schwarzschild `√-g=r²sinθ`, `N=√(1−r_S/r)`, singular at the horizon (808–812) | symbolic | PASS (4) |
| S41 | `L_sm=χ†(iħc/4)[γ^i,γ^j](∂_iδn_j−∂_i𝔥_{j0}/2)χ` (826) from `iħcNχ̄{Γ^{(χ)},γ_χ}χ/2` with `Γ^{(χ)}=TΓT⁻¹+T∂T⁻¹` | first order in `ε`, symbolic functions `𝔥_{μν}(x)`, `δn_i(x)` | PASS (12): exact, no extra terms, independent of the sign of `Γ_μ` (the `ω` term drops out in symmetric gauge) |
| S45 | Sec. IV B: `n^0≅1−𝔥_00/2`, `n^i≅−η^{ik}(𝔥_{k0}−δn_k)`, `^χE^0_î≅−δn_î`, `^χE^j_î≅E^j_î` | first order in `ε`, symbolic `𝔥`, `δn` | PASS (12) |
| S58 | Sec. IV B: `∂_iδn_j=∂_jδn_i` for every admissible foliation at first order, hence `δn_j` drops out of `L_sm` | generic functions `𝔥_{μν}(x)`, time function `ct=x^0+εF(x)`; two routes to `Γ^{(χ)}` | PASS (32) |
| S59 | Sec. IV B: for a finite boost of the hypersurface, which mixes `𝔥_00`, `𝔥_ij` and `𝔥_j0`, the spin-connection term is modified or even vanishes | one finite rational boost, first order in `ε`; compared with the comoving constant-time description | PASS (28): the two descriptions differ by exactly the term of a local spatial (Thomas–Wigner) rotation; the term vanishes when `𝔥_{j0}=0` in the comoving coordinates |

## Section IV C — Eulerian energy density

| Step | Manuscript claim (section or equation) | Method | Result |
|---|---|---|---|
| S50 | `ε_E=(√-g/N)n_μn_νT^{μν}` before the redefinition; the normal derivatives cancel; measures | generic vierbein and foliation, off shell, any `A_μ` and `Γ_μ` | PASS (99) |
| S51 | Eq. (EnergyAfterRed) | two routes: `T^{μν}` on `ψ(χ)` with all derivatives of `K`, and the density of S50 on `ψ(χ)` | PASS (62) |
| S52 | sign and normalization of the symmetric `T^{μν}` | flat Dirac Hamiltonian density, plane wave, vierbein variation of the action at the flat background, its sign calibrated on a scalar field | PASS (40) |
| S53 | `Γ^{(χ)}` enters `ε_E` only through `{γ^k̂,Γ^{(χ)}_μ}`; the mixed components `ω^{(χ)}_{μ0ĵ}` drop out; the rest is proportional to `γ^1γ^2γ^3` and vanishes for a diagonal dreibein | two independent constructions of the frame; counterexamples with non-diagonal dreibeins | PASS (166) |
| S54 | relation of `H` and `ε_E`: `H=Nε_E+(iħc/2)N^μχ†∂↔_μχ−(iħc/8)Nn^μω^{(χ)}_{μîĵ}χ†[γ^î,γ^ĵ]χ+qcNn^μA_μχ†χ` | generic coordinates and foliation, off shell; `H` from the Schrödinger form and canonically | PASS (88) |
| S60 | `L=0` and `H=(iħ/2)χ†∂↔_tχ` on shell; current conservation | literal Euler–Lagrange operators on second-order jets | PASS (129) |
| S68 | the printed on-shell relation between `H` and `(√-g/N)n_μτ_νT^{μν}` with its spatial divergence, for a dreibein that does not rotate in time; its shift-projected part, which holds up to the same divergence | printed formulas in `y` coordinates, field equations solved for `∂_tχ` | PASS (32); asserted controls: rotating dreibein, omitted or reversed divergence, and off-shell spinors fail |
| S65, S65b, S65c | the off-shell identity behind S68, with the rotation-rate and field-equation terms | generic adapted coordinates (S65); generic world coordinates (S65b); rotating frame in flat spacetime and Kerr (S65c) | PASS (260, 96, 663) |

## Section IV D — non-relativistic limit

| Step | Manuscript claim (line, section or equation) | Method | Result |
|---|---|---|---|
| S42 | even/odd operators before (866–871) and after (881–885) redefinition; flat-space form (860); `O_χ` has no time derivative because `n·^χE_î=0` | exact | PASS (15) |
| S43 | Eq. (NR): odd `O(m^0)` term cancels, even `O(1/m)` part `(O←²−2O←O→+O→²)/(8m)`; remainder is `E`-`O` mixed; a second step, for a generic odd remainder `Q/m`, changes the even sector only at `O(1/m³)`; plane-wave sign gives `−ħ²k²/2m` | noncommutative formal algebra + exact plane wave | PASS (9); asserted control: an extra `γ^0` in `O` flips the kinetic sign to `+ħ²k²/2m` |
| S44 | intrinsic hypersurface operators `O→_χ`, `O←_χ` built with `𝔇^{(Σ)}_i`: the boost part of the spin connection and the density weight cancel in the symmetrized Lagrangian but matter in the one-sided operators; repeated arrows are ordinary operator compositions | generic ADM jets; Eq. (NR) compared with the Foldy–Wouthuysen reduction of `γ^0Nmc²+(c/2){N,P}`, equal up to an explicit divergence; flat space in spherical coordinates | PASS (42); asserted controls: omitted or reversed density term, boost part kept, and inner coefficients left undifferentiated fail (that the last one changes the Hamiltonian by more than a divergence is shown in S64 for a cylindrical dreibein) |
| S63, S64 | observer rotating rigidly in flat spacetime (special case `a=0` of S66, S67): metric, `K`, `H`, non-relativistic limit | `Ω` along one axis; metric and the Cartesian non-relativistic limit symbolic in `y`, `Ω`; `K`, `H` and the cylindrical dreibein at exact rational points; independent route through the inertial Dirac Lagrangian | PASS (324, 50) |
| S66 | accelerated and rotating observer: metric, lapse and shift, frame-fixing boost and where it breaks down, exact `H` | metric from the embedding with generic functions `a(t)`, `Ω(t)`; rapidity symbolic in `y`; frames and `H` at exact rational points, also for time-dependent `a`, `Ω`; independent route through the inertial Dirac Lagrangian | PASS (149) |
| S67 | Eq. (InertialNR) from Eq. (NR), exact in `a` and `Ω`; `χ_FW` keeps the flat equal-time anticommutator | Eq. (NR) for generic functions `a(t)`, `Ω(t)`; for constant `a`, `Ω` compared with the transformed Hamiltonian and, to first order in `a`, with the textbook Foldy–Wouthuysen formula | PASS (57) |

## Appendix A — Eulerian energy density in specific spacetimes

| Step | Manuscript claim (section or equation) | Method | Result |
|---|---|---|---|
| S55 | Kerr (Appendix A 1): `√-g`, `N`, `N^φ`, Carter vierbein, `K` with `tanh ϑ_3=−a√Δ sinθ/(r²+a²)`, dreibein of the zero-angular-momentum observers, limit `a→0`, behaviour at `Δ=0` | symbolic identities and rational points, also inside the ergoregion | PASS (158) |
| S56 | Eq. (EnergyKerr); shift and spin-rotation terms of `H` | two routes, from the density of S50 before the redefinition and from Eq. (EnergyAfterRed), at seven exact points; `Nn^μω^{(χ)}_{μîĵ}` also as a symbolic identity | PASS (167) |
| S56b | `E_E` is not conserved even for `a=0` | commutator of the one-particle operators, classical cross-check | PASS (13) |
| S61 | Eq. (EnergyKerrMode) for stationary axial modes | at seven exact points; off shell with arbitrary mode functions, on shell from the original Dirac equation in Carter's frame | PASS (220) |
| S69 | half-integer axial quantum number: `−iħ∂_φ` is the total angular momentum in the spherical dreibein | explicit spinor rotation from the flat spherical to the Cartesian dreibein; the transfer to Kerr is argued, not computed | PASS (12) |
| S57 | FLRW (Appendix A 2): `K=a_sc^{-3/2}`, `H=ε_E`, Eq. (EnergyFLRW), cancellation of the Hubble terms, energy balance | generic `a_sc(t)`; off-shell identities, field equations only where stated | PASS (101) |
| S62 | energy rate of a momentum mode equals the redshift of its momentum | spectral projectors, exact eigenvectors | PASS (51) |

## What is not checked by a script

* Statements about quantum states, two-point functions and renormalization (Secs. II C, IV C and Appendix A 2), and
  boundary terms, which the manuscript assumes to vanish.
* The combined transformation of the vierbein under manifold Lorentz transformations (Sec. II A), which is the
  composition of the two separately checked laws for local Lorentz transformations and diffeomorphisms.
* The clause in Sec. IV B that, for finite boosts of the hypersurface, the complete physical effect is redistributed
  among the remaining terms. S59 treats the spin-connection term only.
* The conservation of `∫d³y H` for Kerr (Appendix A 1). It follows from the stationarity of the metric and of the boosted
  vierbein, which S65c checks.
* The remark in Appendix A 1 that a horizon-penetrating foliation avoids the singularity at `Δ=0`.
* The remark in Sec. IV D that the time derivative needs an analogous intrinsic definition. The manuscript gives no
  formula for it, and Eq. (NR) contains the even operator only in its symmetrized form.
* The Hamiltonian-picture comparisons in S67 for time-dependent `a(t)`, `Ω(t)`; they use constant data. Eq. (InertialNR)
  itself is checked for generic functions `a(t)`, `Ω(t)`.

## Convention notes

The first note explains a convention that both versions of the manuscript share. R1–R3 record where the revised
manuscript states a convention more precisely than the version at submission, or corrects it, and which step checks
this. No later equation of the manuscript changes because of them.

* **Spin connection, slot order (S02, S36, S37).** The manuscript uses
  `ω_{μIJ} = g_{νλ}E^λ_I(∂_μE^ν_J + Γ^ν_{μσ}E^σ_J)`, with the derivative on the second local slot, together with
  `Γ_μ = +ω_{μIJ}[γ^I,γ^J]/8` and the vierbein postulate `∂_μE^ν_I + Γ^ν_{μρ}E^ρ_I + ω_{μI}{}^JE^ν_J = 0`. The
  ledger follows that convention (`OMEGA_SLOT = "J"` in `common.py`). Because `ω` is antisymmetric, putting the
  derivative on the first slot instead amounts to `ω → −ω`, and the pair (`ω`, `Γ_μ`) would then be inconsistent:
  the ledger keeps this alternative as an asserted control which must **fail**, in S02 (`∇_μγ^μ = 0`), S36 (local
  Lorentz covariance of the Dirac operator for a finite boost, a finite rotation and a generic infinitesimal LLT)
  and S37 (Eq. (modSpin)). Setting `OMEGA_SLOT = "I"` turns those steps red by design, which is what demonstrates
  that these checks are sensitive to the convention. The same holds for the later steps that assert `∇_μγ^ν = 0` for
  their frames. The spacetime-magnetic coefficient does not depend on the choice: S41 shows that the `ω` contribution
  drops out at linear order in symmetric gauge. The spin-rotation term of `H`, the operators `𝔇^{(Σ)}_i` and the term
  `−Ω·S` of Eq. (InertialNR) do depend on it.
* **R1 (S21, S22) — Poisson-bracket convention.** The second-class constraints are `π_ψ − iħ√-g ψ̄γ_t/2 ≈ 0` and
  `π_ψ̄ + iħ√-g γ_tψ/2 ≈ 0`. The revised manuscript uses the symmetric graded bracket of anticommuting fields. With
  `{ψ_a,π_{ψ,b}}_P = δ_ab` it then needs `{ψ̄_a,π_{ψ̄,b}}_P = −δ_ab`, the result of the opposite Grassmann-derivative
  convention for `π_ψ̄`. S22 shows that this gives `{ψ,ψ̄}_D = N²γ_t/(iħ√-g)`, and that `+δ_ab` for both pairs leaves
  no Dirac bracket at all. S21 obtains the same result from an antisymmetric bracket (derivatives of
  commuting variables), the reading used for the version at submission.
* **R2 (S32) — global sign of the minus branch.** The minus solution is `C^-_Iγ^0γ^I = −(E_î/E)γ^0γ^î T_{γ0}⁻¹`, as
  printed in the revised manuscript. The version at submission omitted the minus sign, which is a global sign without
  physical consequence.
* **R3 (S01, S39) — index order of the vierbein law.** The generators `J^{IJ}` are not written out in the manuscript.
  With the standard choice `(J^{IJ})^K_L = η^{IK}δ^J_L − η^{JK}δ^I_L`, `γ'^μ = Tγ^μT⁻¹` requires
  `E'^μ_I = Λ_I^J E^μ_J`, as printed in the revised manuscript. The version at submission printed `Λ_J^I E^μ_J`, the
  transposed matrix. For a pure boost, such as `T_{γ0}`, the two agree, because the matrix `Λ_I^J` is symmetric; for a
  rotation they differ, and S01 and S39 assert that the transposed law fails. An earlier release of this ledger described
  the submitted index order as consistent, which was wrong. No other step relied on it: the scripts
  construct `E'^μ_I` from `Tγ^μT⁻¹`, or from the printed components of the pure boost, for which both orders agree.
