Title: Keep the whole initial guess in the TDA eigenvalue solver

---

**Summary**
`_lr_eig.eigh` no longer truncates the initial guess.

**Motivation and context**
Fixes #3757

`eigh` limits the number of new trial vectors per iteration to `space_inc`, and applied that limit to the initial guess too. The guess vectors are ordered by orbital index, not by energy, so the lowest gaps could be dropped. The missing states were not recovered, and the solver reported convergence.

For water (HF/STO-3G, 3 states), raising `deg_eia_thresh` to 0.3 gives a guess of 6 vectors, which was cut to 5. The second state (15.12 eV) was lost.

The limit now applies from the second iteration on. This matches the other two solvers in `_lr_eig.py`: `eig` and `real_eig` already use the whole initial guess in the first iteration and apply `space_inc` only to the vectors added later. A guess larger than `space_inc` now costs a larger first iteration. With default settings this is rare.

**Tests and benchmarks**
- New test `tdscf/test/test_lr_eig.py::test_eigh_keeps_all_initial_guess`, which fails on master.
- The existing `tdscf` and `pbc/tdscf` tests and the TDDFT gradient tests pass.

**Notes**
AI assistance: Claude Code was used to find the bug, write the fix and the test, and draft this description. I reviewed [and edited] the changes.

**Checklist**
- [ ] I have read the CONTRIBUTING.md
- [ ] Changes and PR description checked against the PR review template
- [ ] CI and lint pass for the changed code; unrelated failures can be ignored
