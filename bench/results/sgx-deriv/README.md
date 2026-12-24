# Seminumerical exchange and RI-J for the Hessian's terms at fixed orbitals (`sgx_deriv`), 2026-12-22

NOTES.md, "Seminumerical exchange and RI-J for the Hessian's terms at fixed orbitals". Laptop, 8 threads, one job at a
time, the 2.0 GHz cap. PySCF `perf` at cdb8ee504 (tag `perf-2026-12-22`) with the option as its working tree
(committed as 13c4d6872, 8c3fb633f and 92d1a78e0, tag `perf-2026-12-22b`). The production settings are the audit's
(`../cpu-audit/`): wB97M-V/def2-TZVPD, grids (99,590), VV10 grids (50,194), `small_rho_cutoff` 1e-7, SMD water, the
two-level SCF, `max_memory` 12000; Hessians with `grid_response`, response grids 2/1, `sgx_response` with the RI-J
response in `aug_etb`. The radical is `../prune/meophenoxyl_opt.xyz` (UKS, 16 atoms, 402 functions). Scripts:
`bench/diag/sgx_deriv/`.

The files from `examples_ab.txt` on belong to NOTES.md, "The examples take the Hessian's J/K terms at fixed orbitals
from `sgx_deriv`; the fitting basis of its Coulomb terms": PySCF `perf` at d144d0292 and then d82e35b13 (tag
`perf-2026-12-22c`), in which `'aug_etb'` for the option's Coulomb terms is `df.hessian.rij.aug_etb_deriv`. Every
other file here is with `df.aug_etb`.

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
| `examples_ab.txt` | the examples before and after they set `hobj.sgx_deriv` (NOTES.md, "The examples take the Hessian's J/K terms at fixed orbitals from `sgx_deriv`"): `examples/wb97mv_ts.py` through `ts_example_variants.sh` (eight variants on HCN <-> HNC and H + H2) as committed before, with the option and `df.aug_etb`, with the option off, and with the option and the fork's fitting basis; `examples/wb97mv_hessian.py`; CH3 + CH4 and the 16-atom radical through the examples (`edit_example.py`) |
| `aux_fit_scan.txt`, `h3_ts.xyz` | `aux_fit_scan.py`: what the fit of the option's Coulomb terms alone costs, by fitting basis, on H + H2 at its saddle point (def2-TZVP, def2-TZVPD) and on water dimer, formamide and PClH2 |
| `radical_rij_terms_fit.txt` | `rij_terms.py --aux aug_etb`, `aug_etb_deriv_light`, `aug_etb_deriv`: the radical's RI-J terms by fitting basis, their time and their errors against the exact ones |
| `hessians_aug_etb_deriv.txt` | the Hessians with the option and the fork's fitting basis (`'aug_etb'` = `df.hessian.rij.aug_etb_deriv`) against those with the exact terms: the two saddle points, the radical, caffeine, and HCN <-> HNC at the example's saddle points |
| `ch3_ch4_smd_cds.txt`, `ch3_ch4_rijcosx_end_old.xyz`, `ch3_ch4_rijcosx_end_new.xyz` | SMD's non-electrostatic (CDS) term at the hydrogen between the two carbons of CH3 + CH4: the frequencies at the end point of the example's search in SMD and without a solvent, with the exact terms and with the option; `cds_bridging_h.py`, the term's second derivatives for that hydrogen at the saddle point and at two end points of searches, and by the hydrogen's offset from the C...C line |
| `tests_aug_etb_deriv.txt` | PySCF's eight suites on the tree of `perf-2026-12-22c`, with the two new tests |
| `deriv_error_checks.txt` | `deriv_error.py` (2026-12-24) against whole exact Hessians of the same orbitals: H + H2, the CH3 + CH4 saddle point (levels 2 and 3, the latter from the stored terms) and the radical. The option's error by its parts, and what the first-order form leaves (1e-9 to 3e-8 Eh/Bohr^2 where the error is 1e-7 to 1e-5) |
| `deriv_error_big57.txt` | the option's error in the 57-atom doublet's Hessian of 2026-12-23, from the exact J and K terms and that run's first-order orbitals: 0.099 cm^-1 at most (rms 0.019), 0.017 in the real modes below 100 cm^-1; the exchange grid's error, the Coulomb fit a tenth; the sum rule restored by the exact exchange terms alone. With the clock and battery logs of the run (the laptop was suspended three times during it) |

PySCF's outputs and the Hessians of these runs are in `scratch/sgxhess/` (not tracked).
