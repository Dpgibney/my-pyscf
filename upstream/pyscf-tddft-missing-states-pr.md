Title: Fix missing low-lying states in TDA and TDDFT

---

**Summary**
TDA and TDDFT now start from `nstates + 4` orbital energy gaps instead of `nstates`.

**Motivation and context**
Fixes #3755. Depends on #3758, because the larger guess must not be truncated by the TDA solver.

Trial vectors stay in the irreps of the initial guess. If the lowest `nstates` gaps do not cover the irrep of a low excited state, that state is missed, and the solver still reports convergence. For formamide (HF/6-31G), `nstates=1` returns 9.11 eV, while the lowest singlet is at 6.18 eV.

The new attribute `extra_guess` (default 4) is the number of gaps added to the initial guess. It is used by the molecular and k-point TDA/TDDFT classes. `extra_guess = 0` restores the previous guess size. `get_init_guess` is unchanged.

**Tests and benchmarks**
New tests, both of which fail on master:
- `tdscf/test/test_tdrhf.py::test_extra_guess`: formamide with 1 state and formaldehyde with 3 states, TDA and TDHF, compared with the full A and B matrices.
- `pbc/tdscf/test/test_krhf.py::test_extra_guess`: diamond with a 2x2x1 mesh and 1 state, KTDA and KTDHF, compared with the full matrices.

Changed tests:
- `pbc/tdscf/test/test_uks.py::DiamondPBE0::test_tdhf` compared with the second and third roots because the lowest one was missed. It now compares with the lowest two.
- `test_tda_singlet` in `test_krks.py` (DiamondPBE0) and `test_tdrhf_grad.py`, and `test_tda_singlet_mgga` in `test_tdrks_grad.py`, use a tighter `conv_tol`. Their results changed by about 1e-6 or less, within the default convergence error.

I compared TDA with diagonalization of the full A matrix for 12 small molecules (STO-3G and 6-31G, HF and B3LYP, 1 to 8 states, 384 runs):

| gaps in the guess | runs that miss a state | A.x products |
|---|---|---|
| `nstates` (master) | 68 | 40100 |
| `max(nstates, 5)` | 27 | 42249 |
| `nstates + 4` (this PR) | 2 | 41431 |
| `2 * nstates` | 13 | 40371 |
| `4 * nstates` | 2 | 42713 |

`nstates + 4` misses as few states as `4 * nstates`, at a lower cost. Compared with master, the total cost rises by about 3%. For `nstates=1` alone it nearly doubles (1709 to 3300 products).

**Notes**
- This reduces the chance of missing a state but does not rule it out.
- AI assistance: Claude Code was used to find the bug, write the code and tests, run the benchmarks, and draft this description. I reviewed [and edited] the changes.

**Checklist**
- [ ] I have read the CONTRIBUTING.md
- [ ] Changes and PR description checked against the PR review template
- [ ] CI and lint pass for the changed code; unrelated failures can be ignored
