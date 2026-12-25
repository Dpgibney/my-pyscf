# The CPHF's blocks of points and of perturbations under `max_memory`, 2026-12-24

NOTES.md, "The CPHF's blocks of points and of perturbations follow `max_memory`". Laptop, 8 threads, one job at a time.
"The tag" is PySCF `perf-2026-12-24` (8a1bf8e7e), "the changed tree" the fork's working tree on it, which is
`perf-2026-12-24b` (ac6b0f4a6) since. The settings are the
examples': wB97M-V in SMD water, grids (99,590), VV10 grids (50,194), `small_rho_cutoff` 1e-7, the two-level SCF;
Hessians with `grid_response`, response grids 2/1, `sgx_response` with the RI-J response in `aug_etb`, `sgx_deriv` on
level 2 with `aug_etb`, the two-level CPHF. Caffeine is RKS with 24 atoms and 614 functions (def2-TZVPD), the radical
`../prune/meophenoxyl_opt.xyz` UKS with 16 atoms and 402 (def2-TZVPD), the 57-atom doublet UKS with 1198 (def2-TZVP;
`../big57-hessian/`). Memory in MB of 1e6 bytes, the unit of `max_memory`. Scripts: `bench/diag/hess_cphf/`,
`bench/diag/cpu_audit/`.

| file | what |
|---|---|
| `hessians.txt` | whole Hessians of the radical and of caffeine at `max_memory` 12000, the tag against the changed tree: peaks 12,120 -> 11,716 and 12,375 -> 11,919 MB, 16 -> 0 and 79 -> 0 s above the limit, 273.8 -> 273.6 and 646.1 -> 645.0 s, the Hessians within 1.0e-9 Eh/Bohr^2 (in turn, the 8th fastest core at 2.93 GHz on average) |
| `big57_cphf.txt` | the 57-atom doublet's CPHF alone at `max_memory` 14000 with the memory of the whole Hessian imitated: 2 blocks of 29 + 28 atoms, peak 13,809 MB, never above the limit (15,594 MB and 3645 s before); beside it the CPHF of the whole Hessian of 2026-12-23 by its parts; the solution against the stored one |
| `rule_57_atoms.txt` | the blocks of atoms that the rule takes for that molecule from 4000 to 24,000 MB, and its count by part for six sizes of a block |
| `k_and_cphf_under_limits.txt` | the seminumerical K of caffeine's 72 perturbations called directly under limits of 8700, 3000 and 1500 MB (9009 -> 4496, 3346 -> 2876, 1749 -> 1443 MB, the same matrices), and the radical's CPHF alone under 6000 MB (5972) |
| `k_block_sizes.txt` | K's time and memory by the size of its blocks of points, at three sizes from the factors of the densities and on caffeine from density matrices: from the factors a block of 8 batches is within 5% of the fastest at all three, one batch is 8 to 21% slower and at 57 atoms 16 batches are 18% slower; what a block holds beside F and G |
| `trial_vectors.txt` | trial vectors per perturbation by the tolerance and by how many perturbations are solved together, on the water dimer, acetate and the phenoxyl radical: what the count takes (1 - log10(tol)), and why a block has 8 atoms at least |
| `tests.txt` | the nine suites on the changed tree: 1209 passed, the five known failures |
