# The grid response of the TDDFT gradients, and VV10 guards on the GPU: outputs, 2026-12-13/14

NOTES.md, "The grid response of the TDDFT gradients, and VV10 guards on the GPU". Laptop runs (PySCF) at 6 threads,
one job at a time; node1 runs (GPU4PySCF on the GTX 1650 Super) are the `gpu_` files. Scripts: `bench/diag/tda/`
(see `bench/diag/README.md`). The differences of `td_grad_fd.py`: water in 6-31G (its cation for UKS), grids (50,194),
`small_rho_cutoff` 0, step 1e-3 Bohr unless a header says otherwise.

| file | what |
|---|---|
| `cpu_fd.out` | `td_grad_fd.py --grid-response --all-coords`: SVWN, PBE, TPSS (RKS TDA and triplet, UKS TDA and RPA), wB97X-V and wB97M-V on VV10 grids (26,110), B3LYP at step 5e-4 |
| `cpu_fd_b3lyp.out` | B3LYP at step 1e-3: RKS TDA, triplet, RPA, UKS TDA, RPA |
| `cpu_fd_tpss_steps.out` | RKS TPSS at steps 5e-4 and 2.5e-4 with the response, and on fixed grids (`--fixed-grid`) |
| `cpu_fd_tpss_tight.out` | RKS TPSS at step 5e-4 with the TD's conv_tol 1e-10, then also the CPHF's at 1e-12 |
| `cpu_fd_m06l.out` | M06-L on grids (75,302): RKS TDA, triplet, UKS TDA with the response; RKS TDA on fixed grids (twice) |
| `cpu_fd_vv10_coarse.out` | wB97X-V on VV10 grids (14,50) at step 5e-4, RKS and UKS TDA |
| `cpu_vv10_parts.out` | `td_vv10_grid_response_parts.py`, VV10 grids (26,110) and (14,50): the VV10 response and its two parts |
| `cpu_rks_triplet_vs_uks.out` | `td_rks_triplet_vs_uks.py`: M06-L, the RKS triplet against UKS (energies, fixed-grid gradients) |
| `cpu_ddcosmo.out` | `td_ddcosmo_grid_response.py`: ddCOSMO TDA gradients with and without the response |
| `cpu_ground_state_limit.out` | `td_ground_state_limit.py --xc m06l,wb97x-v,wb97m-v`: the TD code at amplitudes x 1e-7 against the ground-state gradient, and the ground-state VV10 code's term of the points below the cutoff |
| `cpu_tests.out` | the seven new tests, then the TD gradient suites (`test_tdrks_grad`, `test_tduks_grad`, `test_tdrhf_grad`, `test_tduhf_grad`, `test_ddcosmo_tdscf_grad`, `test_pcm_tdscf`) |
| `cpu_refs_default_grids.out` | `td_grid_response_refs.py`: the references of the GPU tests (PySCF on the default grids) |
| `cpu_cost.out` | `td_grid_response_cost.py`: caffeine wB97M-V/def2-SVP, the gradient of S1 without and with the response, the Z-vector's Krylov cycles |
| `cpu_parts.out` | `td_grid_response_cost.py --parts` (default VV10 grids, then (50,194) twice; the split of the VV10 part in the last) |
| `gpu_fd.out`, `gpu_fd2.out` | node1, `td_grad_fd.py --gpu --grid-response`, three coordinates: B3LYP, SVWN, PBE, TPSS, wB97M-V and wB97X-V on VV10 grids (14,50); then RKS TPSS and M06-L on fixed grids, RKS TPSS at step 5e-4, wB97M-V RPA at the TD's conv_tol 1e-8 (in `gpu_fd.out` that run stops with an AssertionError: a displaced geometry's TD did not converge at the default conv_tol) |
| `gpu_cost.out` | node1, `td_grid_response_cost.py --gpu`: caffeine wB97M-V/def2-SVP, the gradient of S1 without and with the response (the UKS run after it stopped by hand: "Terminated"); then `td_grad_fd.py --gpu`, wB97M-V UKS TDA and RPA on VV10 grids (14,50) |
| `gpu_after.out` | node1: `td_ground_state_limit.py --gpu --xc m06l,wb97x-v,wb97m-v`; `td_grid_response_cost.py --gpu --parts` at the default VV10 grids and at (50,194). Its lines "of the VV10 part" are wrong: the script did not synchronize the GPU's stream before reading the clock then (the f_t kernel's time shows under the pair motion); the totals per call are right (each part ends in a copy to the host) |
| `gpu_parts50.out` | node1: `td_grid_response_cost.py --gpu --parts --nlcgrids 50,194` with the stream synchronized: the split of the VV10 part |
| `gpu_tests.out` | node1: the seven new tests and the guard test, the suites that reach the changed files (TD gradients, VV10 response and Hessians, NACs), then the seven again with PySCF's references on the default grids |
