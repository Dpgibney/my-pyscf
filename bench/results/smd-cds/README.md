# SMD's non-electrostatic gradient before and after upstream's fix of issue #3618, 2026-12-24

NOTES.md, "SMD gradients of a few small molecules were wrong (upstream's issue #3618)". "Before" is `libsolvent.so` of
PySCF `perf-2026-12-24b`, "after" the same with the workspace sizes of upstream's pull request #3658, which is
`perf-2026-12-24c` (b659e42a3) since. The term depends on
the geometry alone, so all but `total_gradients.txt` need no SCF. Scripts: `bench/diag/smd_cds/`.

| file | what |
|---|---|
| `systems.txt` | the term's gradient against differences of its energy for the two molecules of the issue, the 14 geometries of the systems of the CPU work, and the 42 other geometries stored in the workspace: only the two of the issue are wrong; for all the others both libraries give the same bits |
| `total_gradients.txt` | single-point gradients (wB97M-V/def2-TZVPD, RIJCOSX, SMD water): no change for seven geometries of six of our systems; ethane, CH3SH and CH3OH change by 1.1e-3, 1.3e-3 and 3.2e-3 Eh/Bohr, and only the new ones agree with differences of the total energy |
| `small_molecules.txt` | 29 small molecules in water and in toluene, idealized and with 500 distortions of 0.02 A each: which are affected, how often, by how much |
| `distorted.txt` | up to 3000 random distortions of each of our systems at three widths: none has more vertices on a circle than the arrays hold |
| `ethane_issue3618.xyz`, `ch3sh_issue3618.xyz` | the geometries of the issue |
| `gpu4pyscf_copy.txt` | GPU4PySCF's own copy of the routine, compiled on the laptop from upstream's master and from the branch with the fix: the same errors and the same cure |
| `tests.txt` | the solvent suite with the fix, the new test on the library before it, and the nine suites on the commit |
