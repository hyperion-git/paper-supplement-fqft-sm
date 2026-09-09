# Exact symbolic verification ledger

[![verify](https://github.com/hyperion-git/paper-supplement-fqft-sm/actions/workflows/verify.yml/badge.svg)](https://github.com/hyperion-git/paper-supplement-fqft-sm/actions/workflows/verify.yml)

Supplemental code for *Fermion quantum field theory on curved and non-inertial backgrounds in
standard-Minkowski form*.

This package re-derives the equations of the manuscript with a computer algebra system and checks
them one by one. Every step is a short, self-contained script that prints one `[PASS]`/`[FAIL]` line
per identity and exits non-zero if any identity fails. The arithmetic is exact throughout — sympy
`Rational`s, symbolic radicals and exact first-order jets of a generic vierbein at a point — so a
`[PASS]` is a symbolic identity, not a numerical coincidence.

## Contents

| File | Content |
|---|---|
| `CONVENTIONS.md` | every convention of the manuscript used by the scripts, with the line of the manuscript source it comes from (read first) |
| `LEDGER.md` | the ledger proper: one row per step, what it verifies, how, and the result; convention remarks |
| `common.py` | gamma matrices, Lorentz generators, vierbein/metric/Christoffel/spin-connection helpers, exact first-order jets of a generic vierbein, hyperboloid points for `E^(n)_I`, the `K` matrix, and the `Ledger` reporter |
| `steps/sNN_*.py` | one script per step, in the order of the manuscript |
| `run_all.py` | runs every step and prints a summary table |
| `requirements.txt` | pinned dependency (sympy) |

## Requirements

Python 3 (the results reported below were produced with Python 3.13) and sympy (see `requirements.txt`):

```
pip install -r requirements.txt
```

## How to run

```
python run_all.py                    # all 23 steps, several minutes
python steps/s36_llt_covariance.py   # a single step
```

`run_all.py` prints one row per step with the number of checks and the status (`OK`, or `n FAILED`);
each step also prints its individual `[PASS]`/`[FAIL]` lines when run on its own. The reference run
is 23 steps / 307 checks, all passing.

## Design rules

* **No floating point anywhere.** All test data are exact rationals or symbols; zero tests are exact
  simplifications, never numerical comparisons.
* **Every index-heavy script asserts an invariant first** — something that must hold for any correct
  implementation (`eᵀE = 𝟙`, antisymmetry of `ω_{μIJ}`, metric compatibility, `{γ^μ,γ^ν} = 2g^{μν}`) —
  so that a bug in the test harness fails loudly before it can be mistaken for a defect of the
  manuscript.
* **Truncations use a bookkeeping parameter.** First-order expansions are obtained by differentiating
  with respect to a bookkeeping parameter `ε` at `ε = 0`, never by substituting powers of a small
  quantity to zero (which, for symbols declared positive, silently annihilates linear terms too).
* **Vierbein storage.** Vierbeins are stored as matrices indexed `E[μ, I]` (row = world index), so
  that the defining relation `E^μ_I e_μ^J = δ_I^J` reads `eᵀ E = 𝟙` and the inverse vierbein is
  `E = (e⁻¹)ᵀ` — a transpose that is easy to lose, and that no array shape would catch.
* **Controls that must fail.** Several steps assert not only that the manuscript's identity holds but
  also that a deliberately altered version of it fails, which shows the check is discriminating.

## Convention note on the spin connection

The manuscript uses

```
ω_{μIJ} = g_{νλ} E^λ_I ( ∂_μ E^ν_J + Γ^ν_{μσ} E^σ_J )        (derivative on the second local slot J)
Γ_μ     = + ω_{μIJ} [γ^I, γ^J] / 8
```

and the scripts follow it (`OMEGA_SLOT = "J"` in `common.py`). The alternative slot order, with the
derivative on the first local slot `I`, gives `ω → −ω` and is kept as an **asserted control**:
steps S02, S36 and S37 assert that it *fails* `∇_μγ^μ = 0`, local Lorentz covariance of the Dirac
operator, and Eq. (modSpin) respectively. Setting `OMEGA_SLOT = "I"` therefore turns those steps red
by design; it is the demonstration that these checks are sensitive to the convention rather than
trivially satisfied.

License: released under the Creative Commons Attribution-NonCommercial 4.0 International
license (CC BY-NC 4.0; SPDX: CC-BY-NC-4.0). See `LICENSE` for the full legal code, or
https://creativecommons.org/licenses/by-nc/4.0/.

## Citation

If you use this package, please cite both the paper and this repository.

**Paper.** F. Di Pumpo, T. Asano, A. Friedrich, G. Paz and E. Giese, *Fermion quantum field theory
on curved and non-inertial backgrounds in standard-Minkowski form*, submitted to Physical Review D
(2026).

**This repository.** <https://github.com/hyperion-git/paper-supplement-fqft-sm>. A Zenodo archive
with a DOI will follow publication; the DOI should be preferred once it exists. Machine-readable
metadata for both is in `CITATION.cff`.
