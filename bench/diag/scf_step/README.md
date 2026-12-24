# The SCF and the gradient of a search step: what decides their cost, and candidates tried outside the tree, 2026-12-23

NOTES.md, "The SCF and the gradient of a search step by their parts; what could make them faster". Outputs:
`bench/results/scf-step/`. Run from the workspace root through `bench/diag/cpu_audit/prun.sh` (threads, `max_memory`,
a guard on the resident memory); one job at a time. Nothing here changes the tree: `step_variants.py` runs a copy of
`scf.two_level.kernel` with switches, the others time or compare parts. The step itself by its parts and symbols is
`bench/diag/cpu_audit/audit_profile.py --steps scf,grad --model rijcosx` under `prun.sh --perf`.
The last two scripts of the table are of 2026-12-24, when the review's items were in the tree (NOTES.md, "The
review's SCF and gradient items in the tree"): they compare the tree with the tag's code (`PYSCF_TREE` of
`prun.sh`), and their outputs are in `bench/results/scf-step-impl/`.

A search step is modelled as the SCF of a geometry whose coordinates are displaced by normal deviates (`--displace`
Bohr, `--seed`), started from the converged orbitals of the undisplaced geometry (`--load`), as the scanner of a
geometry optimization starts each SCF from the density of the geometry before.

| script | what |
|---|---|
| `step_variants.py` | the SCF of a displaced geometry (and with `--grad` its gradient) under variants of the two-level scheme, each from the same start: time, energy, the builds of the model and of the cheap model, each reference's energy and orbital gradient, the micro cycles (in `pyscf.out`), the parts by time. Variants are sums of switches (`--variants base,reuse+fs,...`): `reuse` (a reference build of a model that shares its SGX object with the cheap model takes J, K and the solvent term of the cheap build of the same density), `noe2` (no energy on the larger SGX grid), `fs` (the cheap model's solvent term through the RI-J fit, the micro cycles' solvent term shifted like the rest of the potential), `loose` and `g06` (the micro cycles stop at conv_tol and at 0.6 conv_tol_grad instead of a tenth and three tenths), `cf4` (the cheap SCF to 1e4 conv_tol instead of 100), `cg` (the cheap SCF stopped by its orbital gradient, sqrt(100 conv_tol), with the energy criterion released to 1e4 conv_tol), `ref` (no cheap SCF: the first reference at the start density), `lowdin` (the start density orthonormalized in the new overlap), `d0` (DIIS from the first Fock matrix), `k0` (the cheap model's K on SGX level 0 throughout), `nol0` (no level-0 phase), `rst` (DIIS emptied when SGX changes its grid), `increm` (an exact model's second reference as an incremental build on the first), `conf0` (no confirming build), `tight`, `plain` (no two-level scheme) |
| `rij_uks_total.py` | the fitted J of two spin densities against that of their sum, in the Fock build and in the gradient: times and differences |
| `solvent_fit_check.py` | the solvent's surface potential, charges, energy and Fock term from the exact surface integrals against those through the RI-J fitting basis, for a density and for a change of it |
| `solvent_serial_parts.py` | the solvent's numpy parts against rearrangements with the same numbers: `get_D_S` by blocks of rows over the threads, the gradient's solver term in one pass over the pairs of surface points instead of four, `S q` without the stored `S` |
| `k_increment.py` | the seminumerical K of a change of the density (the SCF's incremental build, with the full density for its screening) against a full build, by the size of the change and the pair tolerance: time, and the error of K[D] + K[dD] between occupied and virtual orbitals and in the energy. Near convergence the SGX object and the micro cycles build every K in full |
| `k_build_scan.py` | the seminumerical K (mixed-range, as wB97M-V takes it) by SGX grid level and screening thresholds: time per build, error of K and of the K of a change of the density |
| `two_level_small.py` | 2026-12-24, with the items in the tree: six small molecules in SMD water (water, NH2, HCN, NH4+, acetate, phenolate; def2-TZVPD) from scratch by what stops the micro cycles of the two-level SCF (`--variants default,nofit,trust,bound,nobound,tag,plain`, `--models rijcosx,exact`, `--conv-tol`): energy, time, the builds and each reference's gradient, second-order bound and distance from the predicted energy; under `PYSCF_TREE` the tag's code as it is |
| `solvent_terms_ab.py` | 2026-12-24: the solvent's surface matrices, Fock term and gradient terms of a tree at a fixed density (PCM methods and SMD, (H2O)2) saved to compare two trees (`--compare`); `--hash XYZ`: SHA-256 of D and S for the SMD surface of a molecule, to compare the serial loop with the pool of threads at production size |
