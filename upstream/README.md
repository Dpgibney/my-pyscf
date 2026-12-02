# Issues to report upstream

Problems found in upstream code while working in this workspace, with what is needed to report them: where, what is
wrong, a reproducer that runs on the unmodified package, and the fix (already in this workspace's forks).

| file | package | status |
|---|---|---|
| `pyscf-lko-weight-derivative.md` (+ `pyscf_lko_dw_repro.py`) | PySCF: the derivative of the LKO grid weights, `VXCgen_grid_lko_deriv` | fixed in the fork (tag `perf-2026-11-25c`); upstream already has it, reported and fixed independently: issue pyscf/pyscf#3647 (2026-11-16), draft PR #3680 (2026-11-23, the same C change), both open on 2026-11-29. Nothing to report |
