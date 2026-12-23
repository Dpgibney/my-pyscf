# Seminumerical exchange and RI-J for the Hessian's terms at fixed orbitals (`sgx_deriv`), 2026-12-22

NOTES.md, "Seminumerical exchange and RI-J for the Hessian's terms at fixed orbitals". Laptop, 8 threads, one job at a
time, the 2.0 GHz cap. PySCF `perf` at cdb8ee504 (tag `perf-2026-12-22`) with the option as its working tree
(committed as 13c4d6872, 8c3fb633f and 92d1a78e0, tag `perf-2026-12-22b`). The production settings are the audit's
(`../cpu-audit/`): wB97M-V/def2-TZVPD, grids (99,590), VV10 grids (50,194), `small_rho_cutoff` 1e-7, SMD water, the
two-level SCF, `max_memory` 12000; Hessians with `grid_response`, response grids 2/1, `sgx_response` with the RI-J
response in `aug_etb`. The radical is `../prune/meophenoxyl_opt.xyz` (UKS, 16 atoms, 402 functions). Scripts:
`bench/diag/sgx_deriv/`.

The `guard: peak RSS about N MB` lines of these logs are in MiB (the kernel's kB over 1024), 4.9% below the number
to hold against `max_memory`: NOTES.md, "The Hessian's memory against `max_memory`, by its steps".

The exchange kernel changed once during the day: its first form left the products with the orbitals to Python, the
kept one contracts in the C driver (the same outputs to 5e-15, less time and memory). The end-to-end logs are the
first form's except the two `*_kept_kernel.log`; the Hessians of the two forms agree to 6e-11.

| file | what |
|---|---|
| `radical_hessians.log` | `hess_sgx_deriv.py --variants exact,sgx2,sgx2j`: the radical's Hessian at the production settings with the fixed-orbital J/K terms exact, with the exchange terms on grid level 2, and with RI-J for the Coulomb terms too, from one SCF in one process |
| `caffeine_hessians.log` | the same for caffeine (RKS, 24 atoms, 614 functions), `--variants exact,sgx2j` |
| `radical_hessian_kept_kernel.log`, `caffeine_hessian_kept_kernel.log` | the radical and caffeine again with the kept kernel (`--variants sgx2j`, against the stored exact Hessians of the two runs above) |
| `saddle_points.log` | the same for the two saddle points of `../prune/` (CH3 + CH4, CH3O + CH3OH; UKS), `--variants exact,sgx2,sgx2j,sgx3j`; then CH3 + CH4 by the grid level of the exchange terms, 1 to 5, with exact Coulomb terms |
| `radical_hessian_level3.log` | the radical with the exchange terms on grid level 3 and RI-J (`--variants sgx3j`), against the stored exact Hessian of `radical_hessians.log`'s run (`--ref`) |
| `radical_parts.log` | `audit_profile.py --sgx-deriv 2 --deriv-auxbasis aug_etb`: the radical's Hessian with the option by its parts (compare `../cpu-audit/radical_after.log`); the kernel's first form |
| `radical_hessians_k_only_no_fit.log` | the first run of the radical with the exchange terms, before the overlap fitting of dK/dR (0.198 cm^-1) |
| `small_hessians.txt` | `small_hessians.py`: formamide (wB97X), a methoxy radical (wB97M-V) and the water dimer (wB97X) at def2-TZVPD, no solvent: grid levels 1 to 3, exact and RI-J Coulomb terms |
| `aux_scan.txt` | `aux_scan.py`: the RI-J terms alone (PBE) by fitting basis, three molecules |
| `radical_k_terms.txt` | `k_terms.py`: the exchange terms of the radical against the exact ones, the kernel as it is |
| `radical_k_terms_fit_variants.txt` | the same by the form of the overlap fitting (the kernel during the work, with a switch it no longer has) |
| `radical_screening.txt` | the exchange kernel of the radical without screening, with SGX's default and with the pair screening of `sgx_tol_pair` |
| `radical_pair_threshold.txt` | a threshold of its own for the pairs of the second derivatives with both derivatives on the analytic pair: no gain, removed |
| `radical_ek_levels.txt` | `ek_levels.py`: the two parts of the second-derivative exchange term on grid levels 0 to 3 |
| `radical_kernel_parts.txt` | `kernel_parts.py`: the exchange kernel's time by part and by the points per block, both forms of the kernel |
| `radical_rij_terms.txt` | `rij_terms.py`: the RI-J Coulomb terms of the radical, their time and their errors against the exact ones |
| `big57_terms_time.txt` | `terms_time.py`: the exchange and the RI-J terms of the 57-atom doublet (def2-TZVP, 1198 functions, UKS; the orbitals of the audit of 2026-11-24) timed, the kernel before and after its contractions moved into the driver |
| `tests.txt` | PySCF's suites on the tree with the option, and the three new test files |

PySCF's outputs and the Hessians of these runs are in `scratch/sgxhess/` (not tracked).
