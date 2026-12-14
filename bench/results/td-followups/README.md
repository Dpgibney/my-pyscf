# The TD gradients' follow-ups (Z-vector cycles, ground-state VV10 weights, S pair kernel): outputs, 2026-12-14

NOTES.md, "The TD gradients' follow-ups: Z-vector cycles, ground-state VV10 weights, S pair kernel".
Laptop runs (PySCF) at 6 threads, one job at a time; node1 runs (GPU4PySCF on the GTX 1650 Super) are the `gpu_`
files. Scripts: `bench/diag/tda/` and the checks here (`*.py`, run with `bench/diag/wb97mv/run.sh 6 MAXMEM_MB`).

| file | what |
|---|---|
| `s_kernel_check.py`, `cpu_s_kernel_check.out` | S of the new CPU kernel against the f_t kernel on two copies of the points (water on VV10 grids (26,110), formaldehyde on (50,194)), and their times |
| `f_t_reuse_check.py`, `cpu_f_t_reuse.out` | the grid response of wB97M-V TDA gradients with f_t from the fixed-grid VV10 terms against f_t computed again (RKS water, UKS cation) |
| `cpu_ground_state_limit.out` | `td_ground_state_limit.py --xc m06l,wb97x-v,wb97m-v` with the fix of the ground-state VV10 weights (before: `../td-grid-response/cpu_ground_state_limit.out`) |
| `progress_check.py`, `cpu_progress_check.out` | the progress lines of the CPU kernel, forced (`PROGRESS_AFTER` 0) at caffeine's default VV10 grid |
| `cpu_parts50.out` | `td_grid_response_cost.py --parts --nlcgrids 50,194` (before: `../td-grid-response/cpu_parts.out`, the last run) |
| `cpu_parts_default.out` | `td_grid_response_cost.py --parts` at the default grids |
| `gpu_parts.out` | node1: `td_grid_response_cost.py --gpu --parts --nlcgrids 50,194`, then at the default grids (before: `../td-grid-response/gpu_parts50.out`, `gpu_cost.out`) |
| `cpu_cost.out` | `td_grid_response_cost.py`: the gradient of S1 without and with the response (before: `../td-grid-response/cpu_cost.out`) |
| `gpu_cost.out` | node1, `td_grid_response_cost.py --gpu` (before: `../td-grid-response/gpu_cost.out`) |
| `cpu_tests.out` | the PySCF suites: the TD gradients and `test_logger`; the ground-state gradients, Hessians, CPHF and response functions; the DFT Hessians; other callers of the CPHF solvers (MP2, CASCI, CCSD gradients, ddCOSMO TD) |
| `gpu_tests.out` | node1: `-k "vv10 or grid_response"` in the TD gradient tests of RKS and UKS (with the new kernel test); `-k "wb97mv or vv10"` with `tdscf/tests/test_tdrks_vv10.py`; the first set again after the fallback was added |
| `gpu_fallback_check.py`, `gpu_fallback_check.out` | node1: the TD gradient with `grid_response` through the S kernel and through the fallback for a library without it (the two copies), on the same states |
