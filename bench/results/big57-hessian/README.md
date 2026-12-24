# The 57-atom doublet's whole Hessian with PySCF `perf-2026-12-23b` (laptop, 2026-12-23)

FMNH radical + HNCO (`bench/diag/wb97mv/uks_ts_audit/fmnh_hnco.xyz`), UKS wB97M-V/def2-TZVP in SMD water, 1198
AOs, 171 perturbations; 8 threads, `max_memory` 14000, the examples' Hessian settings (`sgx_deriv`,
`sgx_response` with the RI-J response, the two-level CPHF, `cphf_xc_single`). Started with

    bash bench/diag/cpu_audit/mem_trace.sh scratch/big57/e2e 8 14000 22 \
        bench/diag/wb97mv/uks_ts_audit/fmnh_hnco.xyz --spin 1 --basis def2-tzvp --steps scf,hess \
        --load scratch/audit-keep/big_scf --save scratch/big57/e2e/scf \
        --sgx-response --response-auxbasis aug_etb --sgx-deriv 2 --deriv-auxbasis aug_etb \
        --save-cphf scratch/big57/e2e/cphf

Hessian 16,105.2 s, peak 15,594 MB (of 1e6 bytes). **Clock:** the SCF and the first 1345 s of the Hessian on the
`performance` profile (about 3 GHz), the rest at 2.0 GHz (`balanced`, from 13:16:25); see NOTES.md, "The 57-atom
doublet's Hessian in one piece".

| file | what |
|---|---|
| `run.log` | the profiler's tables: the SCF and the Hessian by part (calls, wall inclusive and exclusive, CPU/wall) |
| `memory_by_part.txt` | `mem_by_part.py`: resident memory by part in order and by kind of part |
| `over_limit.txt` | `mem_over_limit.py`: the 3795 s above `max_memory`, by part |
| `clock_log.txt` | the clock every 30 s: fastest and 8th fastest core (MHz), `scaling_max_freq`, hottest zone (C) |
| `pyscf_out_lines.txt` | the solver, grid and timer lines of PySCF's own output (the CPHF's cycles) |
| `sum_rule.txt` | `hess_sum_rule.py`: the translational sum rule of this Hessian and of three test-molecule ones |
| `response_grids.txt` | the XC and K responses of the two test molecules' CPHF solutions on coarser and finer grids against the model's, in the solver's measure (`response_parts.py --xc-level`, `--k-level`): whether a cheaper model of the trial vectors would pay |
