# Issues to report upstream

Problems found in upstream code while working in this workspace, with what is needed to report them: where, what is
wrong, a reproducer that runs on the unmodified package, and the fix (already in this workspace's forks).

| file | package | status |
|---|---|---|
| `pyscf-lko-weight-derivative.md` (+ `pyscf_lko_dw_repro.py`) | PySCF: the derivative of the LKO grid weights, `VXCgen_grid_lko_deriv` | fixed in the fork (tag `perf-2026-11-25c`); upstream already has it, reported and fixed independently: issue pyscf/pyscf#3647 (2026-11-16), draft PR #3680 (2026-11-23, the same C change), both open on 2026-11-29. Nothing to report |
| `pyscf-tddft-missing-states.md` (+ `pyscf_tddft_missing_states_repro.py`) | PySCF: TDA/TDDFT misses low states, the initial guess covers too few orbital gaps | draft of 2026-12-25 for the user to post; fix uncommitted in `pyscf-pr`, branch `tdscf-missing-states` |
| `pyscf-tda-guess-truncated.md` (+ `-pr.md`, `pyscf_tda_guess_truncated_repro.py`) | PySCF: the TDA solver truncates the initial guess | drafts of 2026-12-25; goes before the missing-states PR; fix uncommitted in `pyscf-pr-solver`, branch `tdscf-eigh-initial-guess` |
