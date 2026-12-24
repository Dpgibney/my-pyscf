# The SCF and the gradient of a search step by their parts; candidates tried outside the tree, 2026-12-23

NOTES.md, "The SCF and the gradient of a search step by their parts; what could make them faster". Laptop, 8
threads, the `balanced` profile (every busy core at 2.0 GHz; each record has its clock line), one job at a time.
PySCF `perf` at 3acb2a14b (tag `perf-2026-12-23b`), unchanged: the variants of the SCF run in a copy of
`scf.two_level.kernel` inside `bench/diag/scf_step/step_variants.py`, the other scripts time or compare parts.
Settings: the examples' (wB97M-V, grids (99,590), VV10 grids (50,194), `small_rho_cutoff` 1e-7, SMD water, the
two-level SCF, `conv_tol` 1e-9), the search's model with `RIJCOSX(auxbasis=aug_etb)` unless a file says exact.
Caffeine is RKS with 24 atoms and 614 functions (def2-TZVPD), the radical `../prune/meophenoxyl_opt.xyz` (UKS, 16
atoms, 402 functions), the 57-atom doublet `bench/diag/wb97mv/uks_ts_audit/fmnh_hnco.xyz` (UKS, def2-TZVP, 1198
functions, 12,810 surface points). A step is the SCF at a geometry displaced by normal deviates (0.02 Bohr with
seed 0, 0.005 Bohr with seed 1) from the converged orbitals of the undisplaced one. "Builds" are Fock builds of
the model + of the cheap model after its SCF + the cycles of that SCF. Memory in MB of 1e6 bytes.

| file | what |
|---|---|
| `big57_rijcosx_step.txt` | the 57-atom step as the tree runs it (`audit_profile.py --steps scf,grad --model rijcosx` under `perf`): SCF 1151.7 s (2 + 8 + 11 builds), gradient 280.4 s, by part and by symbol; peak 14,716 MB against `max_memory` 14000 |
| `big57_rijcosx_step_a.txt` | the same step with the prototype kernel: J and K reused at the references, no energy on SGX level 2, the cheap model's solvent term through the RI-J fit, the micro cycles stopped at `conv_tol` and 0.6 `conv_tol_grad`: SCF 845.3 s (2 + 5 + 11), the same energy on level 1 to 4e-10 Eh; the tree's gradient 279.0 s; the memory trace (peak 15,100 MB, in the gradient's seminumerical K) |
| `big57_rijcosx_step_b.txt` | that and the cheap SCF stopped by its orbital gradient: SCF 820.1 s (2 + 6 + 9) |
| `caffeine_d02_variants_a.txt`, `radical_d02_variants_a.txt` | the tree's scheme (157.8 and 84.4 s) against a first reference at the start density (`ref`, with `reuse`, with the Löwdin start) and, on caffeine, no two-level scheme (210.3 s); with gradients |
| `caffeine_d02_variants_b.txt`, `radical_d02_variants_b.txt` | `reuse` (144.1 s on caffeine), the Löwdin start with DIIS from the first Fock matrix, the cheap K on level 0 throughout, no level-0 phase, DIIS emptied at the grid change |
| `radical_d02_variants_c.txt`, `radical_d005_variants_c.txt` | the micro cycles stopped at `conv_tol` in the energy (`loose`): 72.4 and 66.3 s |
| `caffeine_d02_variants_d.txt`, `radical_d02_variants_d.txt` | the fitted solvent term (`fs`), the micro cycles' two thresholds (`g06+loose`), the cheap SCF to 1e-5 (`cf4`) |
| `caffeine_d02_variants_e.txt`, `radical_d02_variants_e.txt` | the cheap SCF's gradient stop (`cg`) and the combinations (132.6 and 70.9 s with `reuse+fs+g06+loose`); the radical with gradients (2.2e-6 Eh/Bohr from the tight thresholds') and `reuse` alone (79.4 s) |
| `caffeine_d005_variants.txt`, `radical_d005_variants.txt` | the smaller displacement: the tree's scheme (152.0 and 78.6 s) against `ref+reuse` (137.9 and 69.8 s) |
| `caffeine_exact_d02_variants.txt` | the exact model: 232.7 s as the tree, the second reference as an incremental build 227.3 s, the cheap K on level 0 279.1 s |
| `rij_total_density_radical.txt`, `rij_total_density_big57.txt` | the fitted J of the two spin densities against that of their sum: Fock build 4.54 -> 3.79 s, gradient 33.5 -> 17.5 s at 57 atoms, the same numbers to 2e-11 |
| `solvent_fit_caffeine.txt`, `solvent_fit_radical.txt`, `solvent_fit_big57.txt` | the solvent's potential, charges, energy and Fock term through the RI-J fitting basis against the exact surface integrals, for a density and for a change of it |
| `solvent_parts_caffeine.txt`, `solvent_parts_big57.txt` | the solvent's numpy parts against rearrangements with the same numbers: `get_D_S` over the threads (18.2 -> 3.1 s at 57 atoms), the gradient's solver term in one pass (18.4 -> 5.8 s), the Fock term the gradient does not use (3.2 s) |
| `k_scan_caffeine.txt`, `k_scan_big57.txt` | the seminumerical K by SGX level, pair and energy tolerance: seconds per build and the error of the K of a change of the density |
| `k_increment_caffeine.txt`, `k_increment_big57.txt` | the K of a change of the density as an incremental build against a full build, by the size of the change and the pair tolerance |

Kept outside git (`scratch/scfgrad/`): the run directories with `pyscf.out`, `run.log`, `clock_log.txt`, the
`perf` data of the first run and `trace.txt` of `big57_rij_step_a`.
