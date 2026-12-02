Fewer trial vectors per cycle of the CPHF solver (`cphf.solve_residual`), measured on the Hessian of
`examples/wb97mv_ts.py`'s model with SGX_RESPONSE (laptop, 10 threads, 2026-11-26; NOTES.md, "The CPHF: fewer trial
vectors per cycle, measured"). Tool: `bench/diag/cphf/trial_rank.py`.

- `radical_trial_rank.log`: the 4-methoxyphenoxyl radical at its minimum (`bench/results/prune/meophenoxyl_opt.xyz`,
  16 atoms, 48 perturbations): the CPHF solved from the same H1 with the same response function by the tree's solver
  (ref, ref2), five variants that keep fewer directions per cycle, and tol 1e-6 (tight); the pivoted-QR sizes of
  ref's cycles; the cost of a call of the response; each variant's Hessian and frequencies against ref and tight.
- `radical_calls.txt`: every call of the response by variant (vectors:seconds).
- `power.txt`: `scripts/check_power.sh` at the start ('balanced': compare within the run).
