# The factor of a scaled VV10 term in gradients, Hessians and responses, 2026-12-25

NOTES.md, "The derivatives of a scaled VV10 term ignored its factor". "Before" is PySCF `perf-2026-12-24c` (b659e42a3).
Script: `bench/diag/vv10_scale/derivatives_check.py`.

| file | what |
|---|---|
| `derivatives.txt` | water and its cation, 6-31G: gradient, Hessian and TDA gradient against finite differences, for wB97M-V, wB97X-V and half of each, before and after; and the two trees' results compared bit for bit |
| `tests.txt` | the three new tests on the code before and after, and the nine suites |
