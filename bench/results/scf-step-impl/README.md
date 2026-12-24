# The review's SCF and gradient items in the tree: a search step old against new, 2026-12-23/24

NOTES.md, "The review's SCF and gradient items in the tree: a search step 24 to 30% faster". Laptop, 8 threads, one
job at a time, the `balanced` profile. "Old" is PySCF `perf-2026-12-23b` (3acb2a14b) in a comparison checkout with
the working tree's libraries (`PYSCF_TREE` of `bench/diag/cpu_audit/prun.sh`); the other side is the fork's working
tree on 3acb2a14b, uncommitted when these were written (since committed as 08e874fe9, bee1d95ea, cc3c46b04,
8fc3f7801 and 8a1bf8e7e, tag `perf-2026-12-24`: the state "final", file for file), in the four states the records name: "new" (2026-12-23
23:00 for the test molecules, 2026-12-24 01:20 for the 57-atom runs and the Hessians), "e" (04:00), "final" (06:06,
the tree as it ended, on which the nine suites ran). The states differ in the micro cycles' rule for a model that
shares J and K with its cheap model (from 01:20) and in memory only afterwards; their gradients agree within 1.2e-11
Eh/Bohr (`gradients.txt`).

**The clock.** Every busy core ran at 2.0 GHz until 06:48 on 2026-12-24, when the cap lifted by itself (2.9 GHz on
average from then on, 1.8 to 4.2 GHz between samples; the profile still `balanced`). Runs after that are marked in
the records; their times compare only with each other, their builds, energies, gradients and memory with all.

Settings: the examples' (wB97M-V, grids (99,590), VV10 grids (50,194), `small_rho_cutoff` 1e-7, SMD water, the
two-level SCF, `conv_tol` 1e-9), the search's model with `RIJCOSX(auxbasis=aug_etb)` unless a file says exact. The
molecules and the model of a step are those of `../scf-step/README.md`. "Builds" are Fock builds of the model + of
the cheap model after its SCF + the cycles of that SCF. Memory in MB of 1e6 bytes, sampled every 0.25 s.

| file | what |
|---|---|
| `big57_rijcosx_step.txt` | the 57-atom step, old against final at 2.0 GHz, by part and with the memory by step: 1442.8 -> 1017.7 s (SCF 1151.8 -> 769.6 s, gradient 291.0 -> 248.1 s); peak 14,712 -> 13,072 MB against `max_memory` 14000; the trees of 01:20 and 04:00 and the run with `MALLOC_MMAP_THRESHOLD_` in short form |
| `big57_other_scfs.txt` | 57 atoms, SCFs alone at 2.0 GHz: the exact model 1562.0 -> 1335.0 s, a smaller step 1026.4 -> 737.4 s, from scratch 1253.4 -> 850.1 s, the step with the bound always asked (807.4 s); the exact model on the final tree (mixed clock, time not used) |
| `radical_steps.txt`, `caffeine_steps.txt` | the two test molecules: the RIJCOSX step at 2.0 GHz (107.2 -> 81.3 s and 209.4 -> 158.3 s), by change (the level-2 energy, the exact solvent term, the tag's thresholds), the exact model, from scratch; then, on the faster clock, the final tree and the pairs old/final (69.6 -> 52.1 and 71.6 -> 54.1 s; 138.9 -> 106.5 and 141.2 -> 107.1 s) and the runs with `MALLOC_MMAP_THRESHOLD_` |
| `small_molecules.txt` | six small molecules by what stops the micro cycles (`bench/diag/scf_step/two_level_small.py`), at `conv_tol` 1e-9 and 1e-11: the tree's rule 2 builds of the model in every SCF; without its third test a third build in 3 of 7 runs at 1e-11 |
| `examples.txt` | `examples/wb97mv_ts.py` (16 searches) and `wb97mv_hessian.py`, old against final: steps, frequencies, G, and the builds of every SCF; 15 searches take the same steps, `hcn_rijcosx` 10 for 12 |
| `gradients.txt` | the largest difference of the steps' gradients between the tag's code and the tree's states, and between the states |
| `hessians_after_the_scf.txt` | whole Hessians of the radical and caffeine after an SCF of the tree against the tag's: 2.0e-6 and 1.0e-7 Eh/Bohr^2, 0.010 and 0.0004 cm^-1 |
| `tests_and_solvent_routines.txt` | the nine suites on the final tree (1204 passed, the 5 known failures), the solvent's routines at a fixed density against the tag's (bitwise or within 7e-18 Eh/Bohr), SHA-256 of the surface matrices at 57 atoms from the serial loop and from the pool of threads |
| `allocator.txt` | what stays resident after the SCF: the C allocator's account in the tag's code and in the tree's states (the same memory in use; freed memory kept in the heaps differs), the thread pool's task size, the fit's transforms |

Kept outside git (`scratch/step_impl/`): the run directories (`pyscf.out`, `run.log`, `trace.txt`, `memory.txt`,
the gradients and Hessians), the clock logs of the chains (`clock_log_*.txt`) and, in `chains/`, the chain scripts
with their logs and the scratch scripts of the allocator's censuses.
