# The CPU pathway at wB97M-V/def2-TZVPD in SMD water: the audit and three of its items, 2026-12-21

NOTES.md, "The CPU pathway at wB97M-V/def2-TZVPD in SMD water by its parts". Laptop, 8 threads, one job at a time,
the 2.0 GHz cap; the examples' settings (grids (99,590), VV10 grids (50,194), `small_rho_cutoff` 1e-7, SMD water, the
two-level SCF, `max_memory` 12000; Hessians with `grid_response`, response grids 2/1, `sgx_response` with the RI-J
response in `aug_etb`). Caffeine (RKS) and the methoxyphenoxyl radical (UKS, `../prune/meophenoxyl_opt.xyz`). "Before"
is PySCF `perf` at 5106cbbe9 (tag `perf-2026-12-15`), "after" that tree with the three changes (its working tree
when these were written; committed as 15a6dea6b, 0a51ff180 and cdb8ee504, tag `perf-2026-12-22`). Scripts:
`bench/diag/cpu_audit/`.

| file | what |
|---|---|
| `caffeine_before.log`, `caffeine_after.log` | `audit_profile.py CAFFEINE --sgx-response --response-auxbasis aug_etb` under `perf record` (49 Hz): SCF, gradient and Hessian by their parts (calls, wall inclusive and exclusive, share, CPU/wall), the lowest frequencies, the peak resident memory |
| `radical_before.log`, `radical_after.log` | the same for the radical (`--spin 1`, 99 Hz) |
| `caffeine_rijcosx_before.log`, `caffeine_rijcosx_after.log` | `--model rijcosx --steps scf,grad`: the single point and gradient of the RIJCOSX model |
| `radical_store_released.log` | the audit: the radical's Hessian with the SCF's semi-direct integral store released before it (`--release-store`): 916 s against 914 s |
| `refs_before.txt`, `refs_after.txt` | `refs.py`: the grid-response term of the XC second derivatives (`xc_gr`) and the VV10 second derivatives (`nlc_d2`) from saved orbitals, before (`--save`) and after (`--check`: the same orbitals, the times and the largest differences) |
| `two_level_ab.txt` | `two_level_ab.py`: the two-level SCF with the reuse of the cheap model's builds and the seeded DIIS off, on, off again in one process: caffeine and the radical, the exact and the RIJCOSX model |
| `hess_single_ab.txt` | `hess_ab.py`: Hessians with the VV10 pair sums in double and in single precision from one SCF in one process: the two saddle points of `../prune/` and the radical |
| `vv10_single_checks.txt` | `tight_cphf.py` (the CPHF at residual tolerances down to 1e-12 in both precisions) and `kernel_range.py` (the size of the kernel elements that are rounded) |
| `tests.txt` | PySCF's dft, scf, df, grad, hessian, tdscf, sgx and solvent suites on the final tree: 1158 passed, the 5 known failures (4 XCFun tests, not built; the SMD gradient's reference) |
| `audit_cphf_preconditioner.txt` | the audit, ruled out: a CPHF preconditioner with the Coulomb coupling (`cphf_precond.py`, caffeine/def2-SVP) |
| `audit_gridresp_blocks.txt` | the audit, ruled out: the block size of the grid-response term (`gridresp_blocks.py`, the radical) |
| `audit_vv10_single_isolated.txt` | the audit: the VV10 kernel sums in single precision in numpy, and sgemm against dgemm (`vv10_fp32.py`) |
| `audit_scf_variants.txt` | the audit: the prototype of the two-level change and the variants not taken (`scf_variants.py`, caffeine) |
| `cutoffs_jk_tol_radical.txt` | the cutoff assessment of 2026-12-22 (NOTES.md, the section on `sgx_deriv`): `jk_tol_scan.py`, the radical: the two exact second-derivative passes at thresholds 1e-13 (the default) to 1e-10 |
| `cutoffs_xc_locality_rad.txt`, `_caf.txt`, `_big.txt` | the cutoff assessment: `xc_locality.py` for the radical, caffeine and the 57-atom case of November (def2-TZVP) |
| `memory_radical_option_before.txt`, `memory_radical_exact_before.txt`, `memory_radical_option_released_before.txt`, `memory_caffeine_option_released_before.txt`, `memory_caffeine_scf_grad.txt` | the memory question of 2026-12-22 (NOTES.md, "The Hessian's memory against `max_memory`, by its steps"), PySCF at tag `perf-2026-12-22b`: the resident memory of a run by its parts (`mem_by_part.py` on the trace of `mem_sampler.py`) against `max_memory` 12000: the radical's Hessian with `sgx_deriv` and without it, the same and caffeine's with the SCF's semi-direct ERIs released by hand, and caffeine's SCF and gradient |
| `memory_radical_option_after.txt`, `memory_radical_exact_after.txt`, `memory_caffeine_option_after.txt` | the same after the two changes (the test that releases the SCF's semi-direct ERIs for a Hessian, and the block of the response's seminumerical K that was kept through the next one): the working tree of that day |
| `memory_kmany_peak.txt` | `kmany_peak.py`: one call of the response's seminumerical K for caffeine's 72 perturbations before and after the second change: 13,129 and 9,009 MB given 8,700, the same K |
| `memory_tests.txt` | PySCF's eight suites on the tree with the two changes, and the two new tests |
| `memory_radical_option_fit.txt`, `memory_caffeine_option_fit.txt` | the Hessians with `sgx_deriv` again, with the fitting basis of `perf-2026-12-22c` for its Coulomb terms (`df.hessian.rij.aug_etb_deriv`, 1.75 times the functions): the same peaks, the RI-J steps 13.2 s for 7.4 s and 44.3 s for 24.9 s |

The perf data, PySCF's outputs and the Hessians of these runs are in `scratch/audit/` (not tracked), the memory
traces in `scratch/memtrace/`. The `guard: peak RSS about N MB` lines of the logs here are in MiB (the kernel's kB
over 1024), 4.9% below the number to hold against `max_memory`; the `memory_*.txt` files are in MB of 1e6 bytes.
