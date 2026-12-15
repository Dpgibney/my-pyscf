# The Z-vector's VV10 response on coarser grids: outputs, 2026-12-14/15

NOTES.md, "The Z-vector's VV10 response on coarser grids". Caffeine wB97M-V/def2-SVP, TDA (3 states), the gradient
of state 1 without `grid_response`; the reference and the variants from one SCF and TDA, in one process. Laptop
(PySCF, 6 threads): `bench/diag/tda/td_zvector_grids.py` (the VV10 part of the Z-vector's response on
`mf.second_nlcgrids`, the semilocal part on `mf.second_grids`, set after the TDA); node1 (GPU4PySCF, GTX 1650
Super): `bench/diag/tda/gpu_td_zvector_grids.py` (`td_grad.cphf_nlcgrids_level`).

| file | what |
|---|---|
| `cpu_default.out` | the default grids (the VV10 grid as large as the main one), each gradient building its own ground-state VV10 data: the full grid, levels 2, 1, 0 |
| `cpu_50.out`, `cpu_uks_50.out` | the VV10 grid (50,194), the same way: the full grid, levels 1 and 0; caffeine and its cation (UKS) |
| `cpu_default_first.out`, `cpu_50_first.out`, `cpu_uks_50_first.out` | the first comparison, before the cache key's fix and before the script cleared the VV10 data between gradients: the differences hold, but from the third gradient of a process on the times lack the full grid's data build (46 s at the default grids, 13-14 s with (50,194)); also SG-1 and the semilocal response on level 1 (`cpu_default_first.out`) |
| `cpu_water_order.out` | water, the order level 1, full, full, level 1, before the fix: the second gradient builds the full grid's data again, the third does not |
| `cpu_water.out` | water and its cation, def2-SVP, default grids: the first runs of the script |
| `gpu_default.out`, `gpu_50.out` | node1, the default grids (levels 2, 1, 0) and the VV10 grid (50,194) (levels 1 and 0, caffeine and its cation) |
| `gpu_order.out` | node1, the default grids in the order level 1, full, level 1: the same times either way |
| `cpu_tests.out` | the PySCF TD gradient and Hessian suites (`test_vv10_second_nlcgrids`, `test_vv10_data_kept` new) |
| `gpu_tests.out` | node1, the GPU4PySCF TD gradients' VV10, grid-response and `cphf_nlcgrids_level` tests, and the wB97M-V central-difference tests |
