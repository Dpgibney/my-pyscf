# The CPHF of the Hessian: what a two-level solver has to correct, and its parts in single precision, 2026-12-23

NOTES.md, "The Hessian after `sgx_deriv`: its XC terms at fixed orbitals in one pass, the kernel part of the XC Fock
derivative from the orbitals, and a two-level CPHF". Outputs: `bench/results/hess-xc/`. Run from the workspace root
through `bench/diag/cpu_audit/prun.sh`; one job at a time.

| script | what |
|---|---|
| `vv10_levels.py` | for the converged first-order orbitals of a Hessian (`audit_profile.py --save-cphf`) and the orbitals of its SCF (`--save`): the VV10 response of all perturbations on the grids of each level of `--levels` (and the XC kernel's on those of `--xc-levels`), its time, and its difference to the first level in the measure of the CPHF solver, the norm of the virtual block over the orbital energy differences. No SCF is run |
| `response_parts.py` | the two largest parts of a CPHF cycle, each alone, on the stored first-order orbitals of a Hessian (or `--random N` vectors, for a size without one): the XC-kernel response and the seminumerical exchange of all perturbations, their times, and their sizes in the measure of the solver. `--xc-level L` / `--k-level L` take them on other grids than the model's (what a cheaper model of the trial vectors would leave a two-level solver to correct). `--save` / `--ref` compare a run with a stored one: `--single xc` (with `--xc-rows A` and `--xc-sets`) gives the rounding error of the single-precision XC kernel, `--k-round` what rounding the exchange's contracted integrals alone would do. NOTES.md, "The CPHF's XC response with matrix products in single precision"; outputs in `bench/results/cphf-single/` |
| `xc_single_basis.py` | the rounding error of the single-precision XC response against the conditioning of the basis: small molecules in bases with more and more nearly linearly dependent AOs, random first-order orbitals, the error with every AO row rounded, with the rows of `numint.single_precision_rows` in double precision, with the vectors that `numint.single_precision_sets` admits, and at the edge of what it admits. Runs its own (density-fitted PBE) SCFs, a few minutes |

The equations themselves are solved alone by `bench/diag/cpu_audit/audit_profile.py --steps cphf --load ORBITALS
--load-cphf PREFIX` (`--cphf-two-level on|off`, `--cphf-tol`, `--cheap-tol`, `--cheap-floor`, `--cphf-xc-single on|off`,
`--xc-amplification A`), which compares the
first-order orbitals and the Hessian terms they give with the stored solution and stores the terms
(`cphf_terms.npy`).
