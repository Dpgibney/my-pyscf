# The CPHF of the Hessian: what a two-level solver has to correct, 2026-12-23

NOTES.md, "The Hessian after `sgx_deriv`: its XC terms at fixed orbitals in one pass, the kernel part of the XC Fock
derivative from the orbitals, and a two-level CPHF". Outputs: `bench/results/hess-xc/`. Run from the workspace root
through `bench/diag/cpu_audit/prun.sh`; one job at a time.

| script | what |
|---|---|
| `vv10_levels.py` | for the converged first-order orbitals of a Hessian (`audit_profile.py --save-cphf`) and the orbitals of its SCF (`--save`): the VV10 response of all perturbations on the grids of each level of `--levels` (and the XC kernel's on those of `--xc-levels`), its time, and its difference to the first level in the measure of the CPHF solver, the norm of the virtual block over the orbital energy differences. No SCF is run |

The equations themselves are solved alone by `bench/diag/cpu_audit/audit_profile.py --steps cphf --load ORBITALS
--load-cphf PREFIX` (`--cphf-two-level on|off`, `--cphf-tol`, `--cheap-tol`, `--cheap-floor`), which compares the
first-order orbitals and the Hessian terms they give with the stored solution and stores the terms
(`cphf_terms.npy`).
