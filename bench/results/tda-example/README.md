# The excited-state example (laptop, 2026-12-15)

`examples/wb97mv_tda.py` and variants of it on formaldehyde (wB97M-V/def2-TZVPD, 95 functions): PySCF
`perf-2026-12-15`, the user's environment (`scripts/pyscf-env.sh`) with `OMP_NUM_THREADS=6` and
`PYSCF_MAX_MEMORY=8000`, geomeTRIC 1.1.1 from a scratch directory, under `bench/diag/wb97mv/guard.sh` (16 GB).
NOTES.md, "An excited-state example: `examples/wb97mv_tda.py`". Screen outputs without geomeTRIC's colour codes.

| file | what |
|---|---|
| `s0_and_td_checks.py`, `.out` | formaldehyde's ground-state minimum (the example's geometry; tight thresholds), then at it the TDA and the S1 gradient with `grid_response`: `td.conv_tol` 1e-8 and 1e-5, the Z-vector's VV10 response on level 1, `td.two_level` |
| `example.out` | the example as committed: its screen output (132 s) |
| `wb97mv_tda.out`, `wb97mv_tda_opt.xyz` | its PySCF output and the S1 minimum |
| `planar.out`, `planar_opt.xyz` | the example with `START_DISPLACEMENT = 0`: the optimization ends at the planar saddle point |
| `rpa.out` | the example with `TDA = False` (full TDDFT) |
| `uks.out` | the example for the cation (`charge=1`, `spin=1`: UKS), the optimization cut at 4 steps (`maxsteps=4`) to run its code |
| `uks_unconverged.out` | the same cut at 2 steps, with the closing lines of an optimization that did not converge |

`planar.out`, `rpa.out` and `uks.out` ran before the example's closing lines named an optimization that did not
converge as such (they said "at its minimum" either way); the code was otherwise the same.
