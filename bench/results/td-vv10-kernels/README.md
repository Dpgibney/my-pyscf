# The TD gradients' VV10 pair kernels (f_t of one density, the pair motion, each pair once): outputs, 2026-12-14

NOTES.md, "The TD gradients' VV10 pair kernels: f_t of one density and the pair motion, each pair once".
Laptop runs (PySCF) at 6 threads, one job at a time; node1 runs (GPU4PySCF on the GTX 1650 Super) are the `gpu_`
files. Scripts: `bench/diag/tda/` and the checks here (`*.py`, run with `bench/diag/wb97mv/run.sh 6 MAXMEM_MB`).

| file | what |
|---|---|
| `cpu_parts_default.out` | `td_grid_response_cost.py --parts` at the default grids: the VV10 part of the response as a gradient runs it, then the new kernels and those they replaced, in the same run, and their differences (before: `../td-followups/cpu_parts_default.out`) |
| `cpu_parts50.out` | `td_grid_response_cost.py --parts --nlcgrids 50,194` (before: `../td-followups/cpu_parts50.out`) |
| `gpu_parts.out` | node1: `td_grid_response_cost.py --gpu --parts --nlcgrids 50,194`, then at the default grids (before: `../td-followups/gpu_parts.out`) |
| `cpu_kernel_check.py`, `cpu_kernel_check.out` | the TDA gradient through the new kernels against the kernels they replaced (patched in on `_VV10HessData`), the same states; water (RKS) and its cation (UKS), without and with `grid_response` |
| `gpu_kernel_check.py`, `gpu_kernel_check.out` | node1: the same through the GPU kernels against the paths of a library without them (the kernels hidden from `libgdft`) |
| `cpu_props_check.py`, `cpu_props_check.out` | the progress lines of the two CPU kernels (forced, caffeine's default VV10 grid) and their results at 1, 2, 3 and 6 threads, bitwise equal |
| `cpu_cost.out` | `td_grid_response_cost.py`: the gradient of S1 without and with the response (before: `../td-followups/cpu_cost.out`) |
| `gpu_cost.out` | node1, `td_grid_response_cost.py --gpu` (before: `../td-followups/gpu_cost.out`) |
| `cpu_tests.out` | the PySCF suites: the TD gradients (RKS, UKS, RHF, UHF, ddCOSMO, PCM) and the VV10 Hessians |
| `gpu_tests.out` | node1: `-k "vv10 or grid_response"` in the TD gradient tests of RKS and UKS (with the two new kernel tests); `-k "wb97mv or vv10"` with `tdscf/tests/test_tdrks_vv10.py` |
