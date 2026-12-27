# Manuscript conventions extracted from `Main.tex`

Single source of truth for the verification ledger. Every script uses exactly these definitions;
a convention found missing in the manuscript is recorded here as *(implicit)* with the choice made.
Numbers in the column "Line" refer to the `Main.tex` source at submission. Conventions that are new or
corrected in the revised manuscript quote the section or the equation name instead, for example
Eq. (EnergyAfterRed) for the label `eq:EnergyAfterRed`.

## Indices and signature
| Item | Convention | Line |
|---|---|---|
| Minkowski metric | mostly-minus, `eta_IJ = diag(+,-,-,-)` | 405 |
| World indices | Greek `mu, nu, ...`, run over 4 entries; `0bar` = zeroth world index, `i` = last three | 407, 515 |
| Local Lorentz indices | capital Latin `I, J, ...` = 0..3; `i-hat` = 1,2,3 local spatial | 409, 650 |
| Spinor indices | small Latin `a, b` only in brackets/anticommutators | 607 |
| ADM indices | capital Greek `Omega, Xi in {t, i}`, `y^t = ct` | 558 |
| Units | `c`, `hbar`, `m`, `q` explicit | 420 |

## Vierbein and gamma matrices
| Item | Convention | Line |
|---|---|---|
| Metric from dual vierbein | `g_{mu nu} = e_mu^I e_nu^J eta_IJ` | 404 |
| Vierbein `E^mu_I`, dual `e_mu^I` | mutually inverse: `E^mu_I e_mu^J = delta_I^J`, `E^mu_I e_nu^I = delta^mu_nu` | 406 |
| World gammas | `gamma^mu = E^mu_I gamma^I`, `{gamma^mu,gamma^nu} = 2 g^{mu nu}`, `{gamma^I,gamma^J} = 2 eta^{IJ}` | 412, 414 |
| Representation of `gamma^I` | *(implicit)* Dirac representation (`gamma^0` diagonal = "even", `gamma^i` off-diagonal = "odd") | 840 |
| Dirac adjoint | `psibar = psi^dagger gamma^0` | 423 |
| **Storage in scripts** | `E[mu, I]`, `e[mu, I]` (row = world index), so `e^T E = 1` and `E = (e^{-1})^T` | — |

## Lagrangian and covariant derivative
| Item | Convention | Line |
|---|---|---|
| Lagrangian | `L = sqrt(-g) psibar [ (i hbar c/2) gamma^mu D<->_mu - m c^2 ] psi` | 420 |
| Symmetrized derivative | `psibar gamma^mu D<->_mu psi = psibar gamma^mu (D_mu psi) - (D_mu psibar) gamma^mu psi` | 429 |
| `D_mu psi` | `(d_mu + (i/hbar) q A_mu + Gamma_mu) psi` ;  `D_mu psibar = d_mu psibar - psibar((i/hbar) q A_mu + Gamma_mu)` | 436-437 |
| Spin connection | `Gamma_mu = + omega_{mu IJ} [gamma^I, gamma^J] / 8` | 444 |
| `omega` | `omega_{mu IJ} = g_{nu lambda} E^lambda_I ( d_mu E^nu_J + Gamma^nu_{mu sigma} E^sigma_J )`  (derivative acts on the **second** local slot `J`; the alternative order, derivative on `I`, is `omega -> -omega` and is kept as the asserted control, see `LEDGER.md`) | 444 |
| Vierbein postulate | `d_mu E^nu_I + Gamma^nu_{mu rho} E^rho_I + omega_{mu I}^J E^nu_J = 0` | 444 |
| Christoffel | *(implicit)* Levi-Civita of `g` | 444 |

## Local Lorentz transformations (Sec. II A)
| Item | Convention | Line |
|---|---|---|
| Spinors | `psi' = T psi`, `psibar' = psibar T^{-1}`, `gamma^0 T^dagger = T^{-1} gamma^0` | 450 |
| Covariance claim | `gamma'^mu D'_mu = T gamma^mu D_mu T^{-1}` | 450 |
| `T` | `T = exp( lambda_IJ(x) [gamma^I,gamma^J]/8 )`, `lambda_IJ` real antisymmetric | 451 |
| Vierbein law | `E'^mu_I = Lambda_I^J E^mu_J`, `e'_mu^I = Lambda^I_J e_mu^J`, with `(Lambda^{-1})^I_J = Lambda_J^I`  (index order as corrected in the revised version, see R3 in `LEDGER.md`) | Sec. II A |
| `Lambda` | `Lambda = exp( lambda_IJ J^{IJ}/2 )`, "vector generators" `J^{IJ}` **not written out** | 452 |
| `J^{IJ}` | *(implicit)* standard `(J^{IJ})^K_L = eta^{IK} delta^J_L - eta^{JK} delta^I_L`; verified in S01 to give the paper's orientation `T gamma^I T^{-1} = Lambda_J^I gamma^J` | — |
| Index gymnastics | `Lambda_J^I := eta_JK Lambda^K_L eta^{LI}` (S01 confirms `= (Lambda^{-1})^I_J`) | — |
| Diffeomorphisms | `E~^mu_I = (d_nu x~^mu) E^nu_I`, `sqrt(-g~) = |det d x~/d x|^{-1} sqrt(-g)`, spinor components are scalars | 457-460 |

## ADM decomposition (Sec. II B, II C)
| Item | Convention | Line |
|---|---|---|
| Split | `g_{mu nu} = h_{mu nu} + n_mu n_nu`, `n_mu n^mu = +1`, `n` future-directed | 469 |
| Normal | `n_mu = N d_mu(c t(x))`, `N = 1/sqrt(c^2 g^{mu nu} d_mu t d_nu t)`, `N > 0` | 482, 485 |
| Evolution vector | `tau^mu = d x^mu / d(ct) = N n^mu + N^mu`, `n_mu N^mu = 0` | 487 |
| Spatial coordinates | `y^i(x)`; basis `{tau^mu, d_i x^mu}`, dual `{d_mu ct, d_mu y^i}` | 488, 539 |
| Completeness | `delta^mu_nu = tau^mu d_nu ct + (d_i x^mu) d_nu y^i = tau^mu n_nu/N + (d_i x^mu) d_nu y^i` | 540, 549 |
| Projections | `h^(y)ij = h^{sigma rho} d_sigma y^i d_rho y^j`; `h^(y)_ij = h_{sigma rho} d_i x^sigma d_j x^rho`; `N^(y)i = N^mu d_mu y^i` | 541-543 |
| Temporal gamma | `gamma_t = n_mu gamma^mu / N = gamma^mu d_mu(ct)` | 546 |
| ADM Lagrangian | `L = sqrt(-g) psibar[(i hbar c/2)(gamma_t D_t^(tau) + gamma^(y)i D_i^(y)) - m c^2] psi`, `D_t^(tau) = tau^nu D_nu`, `gamma^(y)i = gamma^mu d_mu y^i`, `D_i^(y) = (d_i x^nu) D_nu` | 551-556 |
| ADM Clifford | `{gamma_t,gamma_t} = 2/N^2`, `{gamma_t,gamma^(y)i} = -2 N^(y)i/N^2`, `{gamma^(y)i,gamma^(y)j} = 2(h^(y)ij + N^(y)i N^(y)j/N^2)` | 557 |
| Const.-foliation-time | `t = x^0bar/c`: `n_mu = N delta^0bar_mu`, `N = (g^{0bar 0bar})^{-1/2}`, `tau^mu = (1, d x^i/d(ct))`, `N^mu = (0, d x^i/d(ct) - N^2 g^{i 0bar})` | 514-517 |
| Co-moving Minkowski | `t = v_I x^I/c^2`, `v_I v^I = c^2`  =>  `n_I = v_I/c`, `N = 1` | 525-526 |
| Measures | `d Sigma_mu = d Sigma n_mu`; `int_Sigma d sigma G = int d^4x delta(ct(x)-ct) G`; `d Sigma = d sigma sqrt(-g)/N = d^3y sqrt(-h)`; `sqrt(-g^(y)) = N sqrt(-h)` | 577, 581-582, 590 |
| Inner product | `(psi1,psi2) = int d sigma sqrt(-g) psibar1 gamma_t psi2 = int d^3y sqrt(-h) psibar1 n_mu gamma^mu psi2` | 585-589 |
| Canonical momentum | `pi_psi = dL/d(d_t psi) = i hbar sqrt(-g) psibar gamma_t /2` (x coords); `i hbar sqrt(-h) psibar n_mu gamma^mu/2` (y coords) | 603-604 |
| Poisson bracket | symmetric graded bracket: `{psi_a(x), pi_psi,b(x')}_P = delta_ab delta_sigma(x,x')`, `{psibar_a(x), pi_psibar,b(x')}_P = -delta_ab delta_sigma(x,x')`, all other fundamental brackets zero | Sec. II C 3 |
| Second-class constraints | `pi_psi - i hbar sqrt(-g) psibar gamma_t/2 = 0`, `pi_psibar + i hbar sqrt(-g) gamma_t psi/2 = 0` | 610 |
| Dirac bracket | `{psi_a, psibar_b}_D = N^2 gamma_t,ab delta_sigma /(i hbar sqrt(-g))`; quantization `i hbar {,}_D -> {,}` | 610-611 |
| Anticommutator | `{psi_a(x), psibar_b(x')} = (N/sqrt(-g)) n_mu gamma^mu_ab delta_sigma = (N^2/sqrt(-g)) gamma_t,ab delta_sigma`; y coords: `N gamma_t delta^3/sqrt(-h)` | 617-621 |

## Field redefinition (Sec. III)
| Item | Convention | Line |
|---|---|---|
| Redefinition | `psi = K chi`, `psi^dagger = chi^dagger K`, `K` Hermitian, defined by `sqrt(-g) psibar gamma_t psi = chibar gamma^0 chi`, `chibar = chi^dagger gamma^0` | 634-635 |
| Defining equation | `sqrt(-g) gamma^0 gamma_t = K^{-2}`; `det K^{-2} = (-g)^2/N^4` | 638-639 |
| Positivity | for future-directed `n` and `E^(n)_0 > 0`: `K^{-2}` Hermitian positive definite | 640 |
| Solution | `K = (-g)^{-1/4} sqrt(N) C^pm_I gamma^0 gamma^I`, `C^pm_0 = sqrt((E^(n)_0 pm 1)/2)`, `C^pm_ihat = -sqrt((E^(n)_0 -/+ 1)/2) E^(n)_ihat / E^(n)`, `C^pm_I C^pm_J eta^IJ = pm 1` | 645-652 |
| Projected vierbein | `E^(n)_I = n_mu E^mu_I`, `E^(n) = sqrt(-eta^{ihat jhat} E^(n)_ihat E^(n)_jhat) >= 0` | 649 |
| Boost form | `T_{gamma0}^{-1} = C^+_I gamma^0 gamma^I = exp( theta_ihat gamma^0 gamma^ihat / 2 )`, `theta_ihat / arccosh(E^(n)_0) = -E^(n)_ihat / E^(n)` | 661-665 |
| Minus branch | `C^-_I gamma^0 gamma^I = -(E^(n)_ihat/E^(n)) gamma^0 gamma^ihat T_{gamma0}^{-1}`  (sign as in the revised version, see R2 in `LEDGER.md`); flips sign of rest-energy term | Sec. III |
| Frame fixing | `N T gamma_t T^{-1} = gamma^0`; `T gamma^J T^{-1} = Lambda_I^J gamma^I`; `Lambda_I^J E^(n)_J = delta^0_I`; `Lambda_0^J E^mu_J = n^mu` | 673-674 |
| Boost components | `Lambda_0^0 = E0`, `Lambda_ihat^0 = -E_ihat`, `Lambda_0^ihat = eta^{ihat jhat} E_jhat`, `Lambda_ihat^jhat = delta - E_ihat E_khat eta^{khat jhat}/(E0+1)` (all `E^(n)`) | 673 |
| Total redefinition | `psi = (-g)^{-1/4} sqrt(N) T_{gamma0}^{-1} chi`, `psibar = chibar (-g)^{-1/4} sqrt(N) T_{gamma0}` | 693-694 |
| Redefined Lagrangian | `L = N chibar[(i hbar c/2) gamma_chi^mu Dfrak<->_mu - m c^2] chi`, `gamma_chi^mu = T gamma^mu T^{-1} = chiE^mu_J gamma^J`, `chiE^mu_J = E^mu_I Lambda_J^I` | 700-703 |
| Boosted vierbein | `chiE^mu_0 = n^mu`, `chiE^mu_ihat = E^nu_ihat h^{mu rho} h_{rho alpha}[delta^alpha_nu - n_nu E^alpha_0/(1+E^(n)_0)]` | 703 |
| Boosted spin connection | `Gamma^(chi)_mu = omega^(chi)_{mu IJ}[gamma^I,gamma^J]/8`, `omega^(chi)` = same (slot-J) formula with `chiE` | 722-727 |
| Redefined ADM Lagrangian | `L = chibar[(i hbar c/2)(gamma^0 Dfrak_t^(tau) + N gamma_chi^(y)i Dfrak_i^(y)) - N m c^2] chi` | 742-747 |
| Redefined inner product / momentum / anticommutator | `(psi1,psi2) = int d^3y chibar1 gamma^0 chi2`; `pi_chi = i hbar chibar gamma^0/2`; `{chi_a, chibar_b} = gamma^0_ab delta_sigma` | 754-771 |
| Diffeo weight of `chi` | `chi~ = |det d x~/d x|^{-1/2} chi` | 658 |

## Applications (Sec. IV)
| Item | Convention | Line |
|---|---|---|
| Schwarzschild | `sqrt(-g) = r^2 sin(theta)`, `N = sqrt(1 - r_S/r)` for `t = x^0bar/c` | 808-811 |
| Linearization | `g_{mu nu} = eta + hfrak_{mu nu}`; `n_mu ~= delta^0_mu(1 + hfrak_00/2) + delta^i_mu delta n_i`; `E^mu_I ~= delta^mu_I - delta^nu_I delta^mu_J delta^sigma_K hfrak_{nu sigma} eta^{JK}/2` (symmetric gauge) | 818-823 |
| Spacetime-magnetic term | `L_sm = i hbar c N chibar {Gamma^(chi)_mu, gamma_chi^mu} chi /2 = chi^dagger (i hbar c/4)[gamma^i,gamma^j](d_i delta n_j - d_i hfrak_{j0}/2) chi` | 817, 826 |
| Even/odd split | `L = kappa psibar(-m c^2 + c E<->/2 + c O<->/2) psi`; FW-like `psi = exp(O->/(2mc)) psi_FW`, `psibar = psibar_FW exp(-O<-/(2mc))`; single arrows: no minus sign | 836-848 |
| Repeated arrows | within one application, also in `(psibar_FW O<-)(O-> psi_FW)`, the derivatives act on the spinor only; the powers `O->^2`, `O<-^2` are ordinary operator compositions, the outer derivative also acts on the coefficients of the inner operator | Sec. IV D |
| NR Lagrangian | `L^NR ~= kappa psibar_FW(-m c^2 + c E<->/2 + (O<-^2 - 2 O<- O-> + O->^2)/(8m)) psi_FW` | 852, Eq. (NR) |
| Flat space | `E<-> = i hbar gamma^0 D<->_0bar` (derivative with respect to `x^0bar = ct`), `O<-> = i hbar delta^i_ihat gamma^ihat D<->_i`, `kappa = 1` | Sec. IV D |
| Before redefinition | `E<-> = i hbar (E^(n)_0/N D_t^(tau) + E^i(y)_0 D_i^(y)) gamma^0`, `O<-> = i hbar (E^(n)_ihat/N D_t^(tau) + E^i(y)_ihat D_i^(y)) gamma^ihat`, `kappa = sqrt(-g)`, `E^i(y)_I = E^mu_I d_mu y^i` | 866-871 |
| After redefinition | `E<->_chi = i hbar (Dfrak_t/N + chiE^i(y)_0 Dfrak_i) gamma^0`, `O<->_chi = i hbar chiE^i(y)_ihat Dfrak_i gamma^ihat`, `kappa = N` | 881-885, Eq. (NR_chi) |
| One-sided operators | `O->_chi = i hbar chiE^i(y)_ihat gamma^ihat Dfrak^(S)_i`, `O<-_chi = i hbar Dfrak^(S)<-_i chiE^i(y)_ihat gamma^ihat` with `Dfrak^(S)_i chi = [d_i - (1/2) d_i ln(sqrt(-g)/N) + (i/hbar) q A_i + Gamma^(S)_i] chi` and `chibar Dfrak^(S)<-_i = d_i chibar - chibar[(1/2) d_i ln(sqrt(-g)/N) + (i/hbar) q A_i + Gamma^(S)_i]`; `S` stands for the hypersurface `Sigma` | Sec. IV D |
| `Gamma^(S)_i` | spatial spin-connection components only: `(d_i x^mu) omega^(chi)_{mu jhat khat}[gamma^jhat,gamma^khat]/8` | Sec. IV D |

## Energy density and Hamiltonian density (Sec. IV C)
| Item | Convention | Where |
|---|---|---|
| Energy-momentum tensor | `T^{mu nu} = (i hbar c/4) psibar(gamma^mu D<->^nu + gamma^nu D<->^mu) psi - g^{mu nu} L/sqrt(-g)`, `D<->^mu = g^{mu nu} D<->_nu` | Sec. IV C |
| Eulerian energy density | `rho_E = n_mu n_nu T^{mu nu}`, `eps_E = (sqrt(-g)/N) rho_E`, `E_E = int d Sigma rho_E = int d sigma eps_E` | Sec. IV C |
| After the redefinition | `eps_E = chibar[-(i hbar c/2) chiE^i(y)_ihat gamma^ihat Dfrak<->_i + m c^2] chi` | Eq. (EnergyAfterRed) |
| Hamiltonian density | defined by the Schroedinger form `L = (i hbar/2) chi^dagger d<->_t chi - H`, `d_t chi = c tau^nu d_nu chi` | Sec. III A |
| Relation | `H = N eps_E + (i hbar c/2) N^mu chi^dagger d<->_mu chi - (i hbar c/8) N n^mu omega^(chi)_{mu ihat jhat} chi^dagger[gamma^ihat,gamma^jhat] chi + q c N n^mu A_mu chi^dagger chi` | Sec. IV C |
| Off shell / on shell | off shell: spinors and their first derivatives are independent; on shell: the Dirac equation and its adjoint are used | — |

## Accelerated and rotating observer (Sec. IV D)
| Item | Convention | Where |
|---|---|---|
| Coordinates | proper reference frame `(ct, y)` of the central observer; `a(t)`, `Omega_rot(t)` are resolved along its spatial axes | Sec. IV D |
| Metric | `g_00 = N^2 - (Omega_rot x y)^2/c^2`, `g_0i = -(Omega_rot x y)_i/c`, `g_ij = -delta_ij`, `N = 1 + a.y/c^2`, `N^(y)i = (Omega_rot x y)^i/c` | Sec. IV D |
| Spin operator | `S_k = (i hbar/8) eps_kij [gamma^i, gamma^j] = (hbar/2) diag(sigma_k, sigma_k)`, `eps_123 = +1` | Sec. IV D |

## Kerr and FLRW examples (Appendix A)
| Item | Convention | Where |
|---|---|---|
| Kerr | Boyer-Lindquist `(ct, r, theta, phi)`, `t = x^0bar/c`, `a` of dimension length, `a > 0` rotates towards `+phi` | Appendix A 1 |
| Kerr functions | `Delta = r^2 - r_S r + a^2`, `varrho^2 = r^2 + a^2 cos^2(theta)`, `A = (r^2 + a^2)^2 - a^2 Delta sin^2(theta)` | Appendix A 1 |
| Kerr foliation | `sqrt(-g) = varrho^2 sin(theta)`, `N = sqrt(Delta varrho^2/A)`, `N^phi = -r_S a r/A`, `Omega_E = -c N^phi` | Appendix A 1 |
| Initial vierbein | Carter's canonical vierbein | Appendix A 1 |
| FLRW | `g = diag(1, -a_sc^2, -a_sc^2, -a_sc^2)`, `a_sc = a_sc(t)`, `t = x^0bar/c`, diagonal vierbein; `K = a_sc^{-3/2}` | Appendix A 2 |
