# TDDFT (TDA) at wB97M-V/def2-TZVPD: outputs of the audit and its follow-ups, 2026-12-13

NOTES.md, "TDDFT (TDA) at wB97M-V/def2-TZVPD: the audit and what came of it". The audit's own runs used 10 threads
on the laptop; every laptop run after the user's limit used 6 threads, one job at a time. node1 runs (GPU4PySCF on
the GTX 1650 Super; CPU checks on its PySCF 2.14.0 wheel, with solver files patched in by `--solver`) are marked.
Scripts: `bench/diag/tda/` (see `bench/diag/README.md`). wB97M-V with grids (99,590) and VV10 grids (50,194)
unless a file says otherwise. `gpu4pyscf_issue_facts.md`: the facts for upstream issues (A-I) that the user writes.

| file | what |
|---|---|
| `caffeine_tda_audit.out` | `tda_audit.py caffeine`: the audit's TDA variants (block 20, block = nstates), 5 singlets, the time of each term of the response (10 threads) |
| `caffeine_two_level_prototype.out` | the two-level TDA by hand (cheap model, then exact) before `td.two_level` (10 threads) |
| `xc_path_bench.out` | `xc_path_bench.py`: the XC response per trial vector on AO matrices against the factored one, and SMD's |
| `formaldehyde_gas.out`, `formaldehyde_gas_si10.out`, `formaldehyde_gas_sinone.out`, `formaldehyde_smd.out`, `formaldehyde_tl.out`, `formaldehyde_rpa.out` | `tda_audit.py formaldehyde`: gas phase (block 20, 10, nstates), SMD water (the solvated response with and without `vind_lowrank`), the two-level prototype, full TDDFT by block |
| `caffeine_rpa_before_fix.out` | caffeine full TDDFT, 5 singlets, block = nstates and block 20, the solver before the dependence fix (6 threads) |
| `caffeine_rpa_fixed.out` | the same at block = nstates with the fixed solver |
| `caffeine_two_level_1e-4.out`, `caffeine_two_level_1e-3.out` | caffeine TDA, plain guess and `td.two_level` at two_level_conv_tol 1e-4 and 1e-3 |
| `caffeine_1state.out` | caffeine TDA with one state, block 20 (S1) and block = nstates (S2 returned as converged) |
| `caffeine_1state_min_guess.out` | the same with the tree's own guess (`td.min_guess = 5`): S1 |
| `formaldehyde_1state.out` | formaldehyde TDA with one state, both blocks |
| `check_two_level.out` | `check_two_level.py`: `td.two_level` against the plain guess, 10 cases |
| `caffeine_s1_gpu.out` | node1, `caffeine_s1.py --gpu`, def2-SVP: the root returned from one and five gaps at each block, labelled by mirror parity |
| `node1_chain3.out` | node1: the same with v1.9.0's GPU solver; the GPU tree with min_guess (TD tests, caffeine from its own guess); `guess_irrep_scan.py` with the fork's solver and with stock 2.14's |
| `uracil_refs.out`, `uracil_min_guess_off.out` | uracil HF/6-31G: the full-matrix TDA/RPA roots and the tree's one-state roots (the test references); the new test with `min_guess = 1`, which fails |
| `pbc_diamond_tdhf.out` | node1, `pbc_diamond_tdhf.py`: the setup of `DiamondPBE0::test_tdhf` with PySCF 2.14's solver, the fork's before the guess tracking and after |
| `benzene_roots_cpu.out`, `benzene_roots_gpu.out`, `benzene_roots_631g_cpu.out`, `benzene_roots_631g_cpu_head.out`, `benzene_small.out`, `node1_benzene_bench.out` | `benzene_roots.py` (pyscf/gpu4pyscf#1105): roots lost by solver and block, def2-SVP, 6-31G, STO-3G and 3-21G; CPU on node1 with the solver files, GPU on node1 |
| `n2_symmetry.out`, `n2_symmetry_guess.out`, `n2_symmetry_tree.out` | N2 with one state: the first block cut to nstates loses an irrep (node1 with the solver files; the laptop tree) |
| `rpa_symmetry_instability.out` | symmetry-adapted full TDHF on an unstable reference stops in `real_eig` (2.14 and the fork) |
| `davidson_lindep_molecules.out`, `davidson_adaptive.out` | `davidson_lindep.py` (the dependence test on molecules, before and after the fix) and `davidson_block.py` (block 20, nstates, switching) |
| `node1_lr.out` | node1: GPU4PySCF's UKS and RKS TDA/TDDFT cycles at 1e-5 and 1e-7 with the fix; the GPU TD tests |
| `gpu_uks_tddft_fd.out` | node1: the GPU UKS full TDDFT gradient against fixed-grid differences at td.conv_tol 1e-7 and 1e-9 |
| `mgga_grad.out` | `test_tda_singlet_mgga`'s case at each solver and conv_tol |
| `cpu_fd.out`, `cpu_fd2.out`, `gpu_fd_uks.out`, `hfp_fd.out`, `uks_fd_candidates.out` | excited-state gradients against central differences: CPU RKS/UKS, the GPU UKS before the exclude_nlc fix, HF+ (unusable: symmetry-broken UKS), the UKS test molecules on fixed grids |
| `node1_chain.out`, `node1_fixed.out`, `node1_water.out`, `node1_water2.out`, `node1_water3.out` | node1: GPU gradients without VV10, the new GPU tests on moving grids (two UKS failed by the grid response), v1.9.0's UKS response and exclude_nlc; the gradients on fixed grids; the water cation by functional and grid |
| `node1_slow_vv10.out`, `node1_slow_vv10b.out`, `node1_td_tests_track.out` | node1: the five GPU VV10 gradient tests (`-m slow`) before and after td.conv_tol 1e-9; the GPU TD tests with the guess tracking |
| `sgx_td_layout_2.14.out`, `sgx_fix_check.out`, `sgx_fix_layout.out`, `sgx_fix_tests.out` | TD on an SGX SCF: PySCF 2.14 stops (RKS); the fork's K of a non-C-contiguous stack against a C copy; the layouts the RKS TD passes; the SGX tests |
| `ut_new.out`, `ut_uks_vv10.out` | the new CPU tests on their first run (the two UKS VV10 ones failed on HF+) and after the move to H2O+ |
| `tests_cpu_1_before_guess.log`, `tests_cpu_2_min_guess.log`, `tests_cpu_3_final.log`, `tests_cpu_test_tdrhf.log` | the CPU suites (TD, TD gradients, solvent TD, x2c TD, PBC TD, SGX): 241/7, 244/5, 245/4 passed/failed (the 4: xcfun, absent from this build); `test_tdrhf.py` with `test_min_guess` |
| `tests_cpu_td_other.log`, `tests_gpu_td_other.log` | before the commits: the other CPU test files that run TD code (6 threads), and the 42 other GPU4PySCF ones (node1, `-m "not slow"`) |
