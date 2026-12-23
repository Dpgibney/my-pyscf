# The CPU audit of 2026-12-21: profiling by parts, and the checks of what came of it

NOTES.md, "The CPU pathway at wB97M-V/def2-TZVPD in SMD water by its parts". Outputs: `bench/results/cpu-audit/`.
Run from the workspace root through `prun.sh` (the workspace's PySCF, a thread count, `max_memory`, a watchdog on the
resident memory); one job at a time.

    bash bench/diag/cpu_audit/prun.sh OUTDIR THREADS MAXMEM_MB RSS_LIMIT_GB [--perf HZ] script.py args...

`--perf HZ` starts the job under `perf record` (needs `kernel.perf_event_paranoid` <= 2; OUTDIR on a disk, not /tmp).

| script | what |
|---|---|
| `audit_profile.py` | the single point, gradient and Hessian at the examples' settings by their parts: the functions in its `PARTS` are wrapped (wall and CPU time, inclusive and exclusive); `events.jsonl` has every call of 0.2 s or more with its CLOCK_MONOTONIC interval. `--model rijcosx --steps scf,grad`, `--save/--load` the orbitals, `--release-store` |
| `perf_symbols.py` | the symbols of a perf.data in a time window (of `events.jsonl`); `--main`: the main thread alone |
| `refs.py` | the grid-response term of the XC second derivatives and the VV10 second derivatives from saved orbitals: `--save` before a change, `--check` after it (times, largest differences); `--vv10-single 0/1` |
| `two_level_ab.py` | the two-level SCF with `scf.two_level.REUSE_BUILDS` and `SEED_DIIS` off and on in one process |
| `hess_ab.py` | a Hessian with `hessian.rks.VV10_SINGLE_PRECISION` off and on from one SCF in one process: the differences of the Hessians and the frequencies |
| `tight_cphf.py` | the CPHF at residual tolerances down to 1e-12 with the VV10 pair sums in both precisions |
| `kernel_range.py` | the size of the VV10 pair-kernel elements that single precision rounds |
| `scf_variants.py` | the audit's prototype of the two-level SCF variants (reuse, seeds, a difference-density K) |
| `vv10_fp32.py` | the audit: the VV10 kernel sums in single precision in numpy, sgemm against dgemm |
| `gridresp_blocks.py` | the audit: the grid-response term against its block size |
| `cphf_precond.py` | the audit: a CPHF preconditioner with the Coulomb coupling |
| `jk_tol_scan.py` | the cutoff assessment of 2026-12-22: the screening threshold of the exact second-derivative integrals (`JK_ENERGY_TOL`), the two passes at looser thresholds from saved orbitals: times, the change of the blocks and of the frequencies |
| `xc_locality.py` | the cutoff assessment: how many (nuclear perturbation, group of grid points) pairs the XC Fock-derivative kernel would leave out with a threshold on the potential or with a distance, and what that leaves out |
