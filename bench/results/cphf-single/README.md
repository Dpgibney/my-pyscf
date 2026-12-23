# The CPHF's XC response with matrix products in single precision; the seminumerical K assessed, 2026-12-23

NOTES.md, "The CPHF's XC response with matrix products in single precision; the seminumerical K assessed". Laptop,
8 threads, one job at a time. PySCF `perf` at c0f5ed6df (tag `perf-2026-12-23`) with the single-precision kernel,
its Python parts and tests as its working tree, which tag `perf-2026-12-23b` (3acb2a14b) then committed file for
file. The settings are the examples' (`../cpu-audit/`):
wB97M-V/def2-TZVPD, grids (99,590), VV10 grids (50,194), `small_rho_cutoff` 1e-7, SMD water, the two-level SCF,
`max_memory` 12000; Hessians with `grid_response`, response grids 2/1, `sgx_response` with the RI-J response in
`aug_etb`, `sgx_deriv` on level 2 with `aug_etb`, the two-level CPHF. Caffeine is RKS with 24 atoms and 614
functions, the radical `../prune/meophenoxyl_opt.xyz` (UKS, 16 atoms, 402 functions). Errors of a response are in
the measure of the CPHF solver, the norm of the virtual-occupied block over the orbital energy differences, in
which it stops at 1e-4. Memory in MB of 1e6 bytes. Scripts: `bench/diag/hess_cphf/`, `bench/diag/cpu_audit/`.

**Two clocks.** Until 10:38 on 2026-12-23 the cores ran at the 2.0 GHz cap of the earlier sections; between 10:38
and 10:41 the cap lifted (not by anything run here), and from then on they ran at 3.0 to 3.3 GHz, at 100 C and
thermally limited, with times that repeat to about 3% where they repeated to 0.5% before. Every comparison below
is between runs of one clock; the column says which.

| file | clock | what |
|---|---|---|
| `perf_radical_responses.txt` | 2.0 GHz | `perf` of the radical's XC response (88% in OpenBLAS) and of its seminumerical K (56% in `libcvhf`, 17% OpenBLAS, 15% `libcint`), by library and function |
| `radical_xc_response.txt`, `caffeine_xc_response.txt` | 2.0 GHz | the XC response of the Hessian's perturbations on its stored first-order orbitals: double precision (15.91 and 36.06 s), and single precision with the AO rows of `numint.single_precision_rows(A)` in double precision: all rows, A = 4, 8, 16, 32, none; time and error against double precision. A = 16: 8.78 and 19.53 s, 7.3e-8 and 6.0e-8 |
| `basis_scan.txt` | 2.0 GHz | `xc_single_basis.py`: the error for random first-order orbitals in water, the water dimer and benzene from def2-TZVP to aug-cc-pVTZ with one more diffuse shell: every row rounded, the rows of A = 16 in double, the vectors that `numint.single_precision_sets` admits, and at the edge of what it admits (2e-6 of the response) |
| `radical_cphf.txt`, `caffeine_cphf.txt` | 2.0 GHz | the CPHF alone from the stored orbitals (`audit_profile.py --steps cphf`): double precision (197.7 and 469.1 s; XC response 90.5 and 183.0 s), single precision for every trial vector with A = 8, 16 and no row in double, and as the code has it (`_g`: A = 16 and the vectors that pass: 159.3 and 386.8 s; XC response 51.8 and 100.4 s), with the ratio of AO to orbital coefficients of every trial vector (the TRIAL lines) |
| `sgx_k_rounding.txt` | 2.0 GHz | the seminumerical K of the radical's 48 perturbations: its split, what rounding its contracted integrals to single precision would do at the least (5.2e-8 for every row; 7.8e-9 with the rows of A = 16 kept), and its G step on 1, 4 and 8 threads (56.4, 15.2, 8.4 s) |
| `e2e_radical_double.txt`, `e2e_radical_single.txt`, `e2e_radical_single_2.txt` | 3.1 GHz | the radical's whole Hessian (SCF, then the Hessian, traced by step with its memory): 304.5 s in double precision, 274.6 and 266.6 s in single (the second run after the double-precision ones); XC response 64.3 against 36.7 and 32.6 s; peaks 12137, 12122 and 12102 MB |
| `e2e_caffeine_double.txt`, `e2e_caffeine_single.txt` | 3.1 GHz | caffeine's: 716.9 s in double precision, 655.3 s in single; XC response 129.3 against 71.4 s; peaks 12375 and 12370 MB |
| `big57_xc_response.txt` | 3.1 GHz | the XC response of 24 random first-order orbitals of the 57-atom doublet of 2026-11-24 (def2-TZVP, 1198 functions): 98.4 and 99.2 s in double precision around 50.4 s in single (13 of 1198 rows in double, all vectors admitted; error 1.7e-6 of the response). The first pair in the file straddles the change of the clock and is no comparison |
| `hessians_and_frequencies.txt` | | the Hessians of the end-to-end runs against each other (single against double: 1.1e-9 and 1.7e-9 Eh/Bohr^2, 2.3e-6 and 2.7e-6 cm^-1; today's double against the stored one of the tag: 1.4e-10 and 7.5e-11) and the Hessian terms of the CPHF-alone runs against double precision |
| `examples.txt` | 3.1 GHz | `examples/wb97mv_ts.py` in its eight variants on HCN <-> HNC and H + H2 and `examples/wb97mv_hessian.py` with the working tree against their runs with `perf-2026-12-23`: the same steps, energies and printed frequencies in all sixteen searches, G within 1e-10 Eh |
| `tests.txt` | 3.1 GHz | the nine suites on the working tree: 1194 passed, the five known failures |
| `clock_log.txt` | | the cores' clock every 10 s from 10:53:50 (after the change was noticed) to the end of the runs |
