# The VV10 f_t kernel of several densities, each pair once; one density to the kernel of one: outputs, 2026-12-14

NOTES.md, "The VV10 f_t kernel of several densities, each pair once; one density to the kernel of one". Laptop runs
(PySCF) at 6 threads, one job at a time, node1 runs (GPU4PySCF, GTX 1650 Super) where marked, caffeine
wB97M-V/def2-SVP at the VV10 grid (50,194) (157,224 points, 148,515 kept) unless a file says otherwise. The `dev_`
files, `ab_variants.*`, `cpu_hess_check.*` and `hess_repeat.*` come from the development library, which had temporary
exports for the comparisons (the kernel before as `VXC_vv10nlc_hessian_eval_f_t_ordered`, a variant, a schedule
switch), removed before the commit. Scripts here run with `bench/diag/wb97mv/run.sh 6 MAXMEM_MB script.py`.

| file | what |
|---|---|
| `cost50.out` | `bench/diag/vv10_f_t_cost.py --nt 1,2,4,8,16,32,72 --reps 2 --compare-lib PATH`: the kernel committed against that of tag perf-2026-12-14c (its `nr_numint.c` built into a copy of libdft), the least of two calls each, the two in turn; the fits over two densities and more |
| `cost50_171.out` | the same at 171 densities (the energy term of the 57-atom Hessian of the UKS audit), one call each |
| `old_cost50.out` | the same script before the change (the library of perf-2026-12-14c): 1 to 72 densities, one call each |
| `ab_variants.py`, `ab_variants.out` | one process, two calls each in rotated order: the kernel each pair once under the static and the dynamic schedule of the rounds, a variant over the ordered pairs with the pair kernels of one division, the kernel before; 8 and 72 densities; then `f_t_one` and the pair motion (the TD gradients' kernels, the same rounds) under both schedules, bitwise equal |
| `dev_cmp_static.out`, `dev_cmp_dynamic.out`, `dev_cmp_stacked.out` | `vv10_f_t_cost.py --compare` of the time (the kernel before through the temporary export, one call each, separate runs): the kernel each pair once with the static schedule, with the dynamic one, and with each side's two outputs in one dgemm into a buffer of the thread (slower, not kept); the run-to-run noise these show is why `ab_variants.py` |
| `dev_f_t_check.py`, `dev_f_t_check.out` | the kernel against the kernel before and against `f_t_one` of each density, 1, 2, 5, 33 densities, water and caffeine at small VV10 grids (partial last blocks); 33 densities at 1, 2, 3 threads bitwise equal to 6 |
| `cpu_f_t_check.py`, `cpu_f_t_check.out` | the library committed: the same against `f_t_one`, the threads, and the progress lines (forced, 24 densities, caffeine's default VV10 grid) |
| `cpu_hess_check.py`, `cpu_hess_check.out` | water (RKS) and its cation (UKS), wB97M-V/def2-SVP: every f_t call of a Hessian through both kernels on its densities, then whole Hessians through each kernel alone |
| `hess_repeat.py`, `hess_repeat.out` | three Hessians of one SCF in one process (each pair once, before, each pair once again), three runs: the Hessians land on one of a few values (2.4e-12 to 1.5e-11 Eh/Bohr^2 apart) through either kernel |
| `cpu_tests.out` | the PySCF suites: TD gradients (RKS, UKS, RHF, UHF, ddCOSMO, PCM), the VV10, RKS and UKS Hessians, the CPHF memory and SGX response tests, the TDDFT VV10 tests, the response functions |
| `td_f_t_calls.py`, `td_f_t_calls.out` | the f_t calls of a caffeine TDA gradient (VV10 grid (50,194), the gradient of state 1), logged: 22 of one density (the Z-vector's right-hand side and its Krylov cycles) and 2 of `f_t_one` |
| `td_f_t_ab.py`, `td_f_t_ab.out` | that gradient with f_t through this library and through the copy of tag perf-2026-12-14c's, one process |
| `gpu_td_ab.py`, `gpu_td_ab50.out` | node1: that gradient with the VV10 response of one density through the kernel of one density and through the wide kernel (before), one process |
| `cpu_td_cost.out` | `bench/diag/tda/td_grid_response_cost.py` at the default grids: the gradient of state 1 without and with the grid response (before: `../td-vv10-kernels/cpu_cost.out`) |
| `gpu_td_cost.out` | node1, `td_grid_response_cost.py --gpu` (before: `../td-vv10-kernels/gpu_cost.out`) |
| `gpu_tests.out` | node1, the GPU4PySCF tests: the VV10 response (one density against several), the TD gradients' VV10 and grid-response tests, the TDDFT VV10 tests |
