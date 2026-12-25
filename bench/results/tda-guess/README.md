# States that TDA misses under several starting-guess rules, 2026-12-25

NOTES.md, "TDA/TDDFT starting guess". Script: `bench/diag/tda/guess_rules.py`.

| file | what |
|---|---|
| `before_solver_fix.txt` | upstream master 2f552330b with the guess as a setting |
| `final_branch.txt` | the same with the solver keeping the whole guess (upstream PR #3758) |
| `fork.txt` | the PySCF fork's solver (tag `perf-2026-12-25`) |
| `kpoints_master.txt` | k-point TDA/TDHF of upstream master against the full matrices |
