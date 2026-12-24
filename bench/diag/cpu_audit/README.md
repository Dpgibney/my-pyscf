# The CPU audit of 2026-12-21: profiling by parts, and the checks of what came of it

NOTES.md, "The CPU pathway at wB97M-V/def2-TZVPD in SMD water by its parts". Outputs: `bench/results/cpu-audit/`.
Run from the workspace root through `prun.sh` (the workspace's PySCF, a thread count, `max_memory`, a watchdog on the
resident memory); one job at a time.

    bash bench/diag/cpu_audit/prun.sh OUTDIR THREADS MAXMEM_MB RSS_LIMIT_GB [--perf HZ] script.py args...

`--perf HZ` starts the job under `perf record` (needs `kernel.perf_event_paranoid` <= 2; OUTDIR on a disk, not /tmp).
The guard counts as PySCF does, MB of 1e6 bytes and a limit in GB of 1e9 bytes, and its last line is the kernel's
high-water mark. `PYSCF_TREE=DIR` in the environment runs another PySCF tree than the workspace's (a checkout of
another commit with built libraries: an old-against-new comparison on one clock). Until 2026-12-22 the guard
printed MiB as MB: the guard lines of the logs stored to that date are 4.9%
below the number to hold against `max_memory` (NOTES.md, "The Hessian's memory against `max_memory`, by its steps").

    bash bench/diag/cpu_audit/mem_trace.sh OUTDIR THREADS MAXMEM_MB RSS_LIMIT_GB args-of-audit_profile.py...

traces the resident memory of such a run by its parts (`OUTDIR/memory.txt`).

| script | what |
|---|---|
| `audit_profile.py` | the single point, gradient and Hessian at the examples' settings by their parts: the functions in its `PARTS` are wrapped (wall and CPU time, inclusive and exclusive); `events.jsonl` has every call of 0.2 s or more with its CLOCK_MONOTONIC interval. `--model rijcosx --steps scf,grad`, `--save/--load` the orbitals, `--release-store`. `--save-cphf PREFIX` stores the CPHF equations of the Hessian and their solution, and `--steps cphf --load ORBITALS --load-cphf PREFIX` solves them alone, without an SCF (`--cphf-two-level on|off`, `--cphf-tol`; `--cheap-tol` and `--cheap-floor` for `hessian.rhf.TWO_LEVEL_CHEAP_TOL` and its floor; `--cphf-xc-single on|off` and `--xc-amplification A` for `hobj.cphf_xc_single` and `numint.FXC_SINGLE_AMPLIFICATION`, for the Hessian step too): the time by part, the Hessian terms of the solution (`cphf_terms.npy`), and the first-order orbitals and their Hessian terms against the stored solution (2026-12-23). `--displace BOHR --seed N` moves the geometry by normal deviates after the orbitals are loaded (the SCF of a search step), `--no-e2` runs a RIJCOSX model without its energy on SGX's larger grid (as `examples/wb97mv_ts.py` runs its search model), and `--set NAME=VALUE,...` sets switches of `scf.two_level` (`MICRO_ETOL`, `MICRO_GTOL`, `MICRO_E2TOL`, `MICRO_PRED_REL`, `REUSE_BUILDS`) or `solvent_fit=0` for the cheap model's exact solvent term (2026-12-24) |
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
| `mem_trace.sh`, `mem_sampler.py`, `mem_by_part.py` | the memory question of 2026-12-22: `audit_profile.py` through `prun.sh` beside a sampler of the job's resident memory and its high-water mark (every 0.25 s, on the clock of `events.jsonl`), then the memory by part: the peak against `max_memory`, the time above it, the parts open at the peak, and for each part the resident memory at entry, the peak inside and at exit |
| `kmany_peak.py` | the memory question: one call of the response's seminumerical K of many densities (`sgx_jk.get_k_mo`) from saved orbitals, with the peak of the call (the kernel's high-water mark, reset before it) and a checksum of K; `--max-memory` sets what it is given |
| `mem_over_limit.py` | the 57-atom run of 2026-12-23: how long a traced run (`mem_trace.sh`) was above a memory limit, by the innermost and by the outermost wrapped part, with the highest resident memory in each |
| `hess_sum_rule.py` | the translational sum rule of stored Hessians, max over A of the sum over B of H[A,B]: 1e-10 with the exact terms, 4e-6 to 1.4e-5 with `sgx_deriv`'s seminumerical exchange; needs no calculation |
| `clock_log.sh` | the CPU clock and temperature every 30 s while a job lives (`clock_log.sh PID OUTFILE`): the laptop's clock depends on its power profile, so a long timing run gets one beside it |
