# The Hessian after `sgx_deriv`: XC terms at fixed orbitals in one pass, the XC Fock derivative, a two-level CPHF, 2026-12-23

NOTES.md, "The Hessian after `sgx_deriv`: its XC terms at fixed orbitals in one pass, the kernel part of the XC Fock
derivative from the orbitals, and a two-level CPHF". Laptop, 8 threads, one job at a time, the 2.0 GHz cap. "Old" is
PySCF `perf` at d82e35b13 (tag `perf-2026-12-22c`); everything else is that tree with the changes of the section as
its working tree (since committed as 5fb6a9ebc, a1a495d28 and c0f5ed6df, tag `perf-2026-12-23`, the same files). The settings are the examples' (`../cpu-audit/`):
wB97M-V/def2-TZVPD, grids (99,590), VV10 grids (50,194), `small_rho_cutoff` 1e-7, SMD water, the two-level SCF,
`max_memory` 12000; Hessians with `grid_response`, response grids 2/1, `sgx_response` with the RI-J response in
`aug_etb`, `sgx_deriv` on level 2 with `aug_etb`. Caffeine is RKS with 24 atoms and 614 functions, the radical
`../prune/meophenoxyl_opt.xyz` (UKS, 16 atoms, 402 functions). Memory in MB of 1e6 bytes. Scripts:
`bench/diag/hess_xc/`, `bench/diag/hess_cphf/`, `bench/diag/cpu_audit/`.

| file | what |
|---|---|
| `xc_steps_caffeine_old.txt`, `xc_steps_radical_old.txt` | `xc_terms.py --save --parts` on the old tree: the XC second derivatives at fixed orbitals (`d2`), their grid response (`gr`) and the XC Fock derivative (`h1`) from the saved orbitals, by their parts; the arrays stored |
| `xc_steps_caffeine_new.txt`, `xc_steps_radical_new.txt` | `--check --parts` after each of the two XC changes: the one pass (`d2`, `gr`, and both together as `d2gr`) and the Fock derivative with its kernel potentials from the orbital response, with the largest difference to the stored arrays |
| `xc_steps_small_checks.txt` | `--check` on thirteen small cases (LDA to wB97M-V, RKS and UKS, one molecule and molecules far apart), with the default blocks of points and with small ones |
| `xc_steps_big57.txt` | the 57-atom doublet of the audit of 2026-11-24 (def2-TZVP, 1198 functions, UKS, its stored orbitals): the one pass with the grid response timed, the old three-pass `d2` (`--old`), and the new `d2` against it |
| `response_levels_caffeine.txt`, `response_levels_radical.txt` | `vv10_levels.py`: the VV10 response of the converged first-order orbitals on the grids of levels 1, 0 and the SCF's (the radical: the XC kernel's on levels 2 and 1 too), time and difference in the CPHF solver's measure |
| `cphf_radical_plain.txt`, `cphf_radical_two_level.txt`, `cphf_caffeine_two_level.txt` | `audit_profile.py --steps cphf`: the CPHF equations of the stored Hessians solved alone, plain and two-level, by part; the first-order orbitals and their Hessian terms against the stored solution, without and with the second-order term |
| `cphf_radical_tol6.txt` | the same at a tolerance of 1e-6: plain, two-level, and two-level without the floor on the cheap model's tolerance |
| `e2e_caffeine_xc.txt`, `e2e_radical_xc.txt` | `mem_trace.sh`: SCF and Hessian with the two XC changes (the plain CPHF solver), time and memory by step |
| `e2e_caffeine_final.txt`, `e2e_radical_final.txt` | the same with the two-level CPHF too: the state of the tree described in NOTES.md |
| `examples.txt` | `examples/wb97mv_ts.py` (eight variants on HCN <-> HNC and on H + H2, through `ts_example_variants.sh`) and `examples/wb97mv_hessian.py` with the changed tree against their runs with the old one (`compare_runs.py`) |
| `tests.txt` | PySCF's hessian, df, dft, scf, grad, tdscf, sgx, solvent and eph suites on the final tree |

PySCF's outputs, the Hessians and the stored arrays of these runs are in `scratch/hess_xc/` and `scratch/hess_cphf/`
(not tracked).
