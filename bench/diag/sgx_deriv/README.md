# Seminumerical exchange and RI-J for the Hessian's terms at fixed orbitals (`sgx_deriv`), 2026-12-22

NOTES.md, "Seminumerical exchange and RI-J for the Hessian's terms at fixed orbitals". Outputs:
`bench/results/sgx-deriv/`. Run from the workspace root through `bench/diag/cpu_audit/prun.sh` (the workspace's PySCF,
a thread count, `max_memory`, a watchdog on the resident memory); one job at a time.

    bash bench/diag/cpu_audit/prun.sh OUTDIR THREADS MAXMEM_MB RSS_LIMIT_GB bench/diag/sgx_deriv/script.py args...

| script | what |
|---|---|
| `hess_sgx_deriv.py` | a Hessian at the examples' settings (wB97M-V/def2-TZVPD, SMD, the two-level SCF, grid response, response grids 2/1, `sgx_response` with the RI-J response) with the fixed-orbital J and K terms exact and by `sgx_deriv`, from one SCF in one process: times, the differences of the Hessians and of the frequencies. Variants `exact`, `sgxL` (the exchange terms on grid level L, exact Coulomb terms), `sgxLj` (and RI-J in `aug_etb`); `--ref HESSIAN_NPY` compares with a stored Hessian of the same settings instead of a first variant; `--save-cphf` keeps the orbitals and each variant's first-order orbitals for `deriv_error.py` |
| `small_hessians.py` | the same comparison for three small molecules without a solvent, tight SCF, by grid level and Coulomb treatment |
| `aux_scan.py` | the RI-J terms alone (a pure functional): the error by fitting basis |
| `aux_fit_scan.py` | the Hessian with the exchange terms on level 2 and the exact Coulomb terms against the same with RI-J in several fitting bases (`df.aug_etb`, the option's `'aug_etb'` = `df.hessian.rij.aug_etb_deriv` and parts of it, `autoaux`, named bases), for any molecule, spin and orbital basis: what the fit alone costs |
| `k_terms.py` | from stored orbitals: `sgx_hess.get_k_deriv` against the exact exchange terms (made once, kept in an npz): the second derivatives, and the derivative of K in AOs and between the orbitals; `--no-fit` without the overlap fitting |
| `rij_terms.py` | from stored orbitals: `df.hessian.rij.get_j_deriv`, its time and its errors against the exact Coulomb terms; `--aux aug_etb` (`df.aug_etb`), `aug_etb_deriv` (the option's basis), `aug_etb_deriv_light` (that on H to Be only) or a name |
| `ek_levels.py` | from stored orbitals: the two parts of the second-derivative exchange term on several grid levels, every combination against the exact term and by the frequency change its error alone makes |
| `kernel_parts.py` | from stored orbitals: the time of the exchange kernel by part, and (`--blocks`) by the points per block |
| `deriv_error.py` | the option's error in a Hessian without the exact Hessian (an unrestricted reference): from the orbitals, the first-order orbitals and the Hessian of a run with the option (`hess_sgx_deriv.py --save-cphf`, `audit_profile.py --save-cphf`), the exact J and K terms at fixed orbitals once and, to first order in the difference of the Fock derivatives, the Hessian with them: `H(option) + dE2 + 2 (T + T^T)`, no second CPHF. The error by part (Coulomb fit, exchange grid; fixed orbitals, orbital response), in the frequencies and in the sum rule; the terms are kept in `OUT` (a stopped run goes on; another `--level` or `--aux` needs the option's terms only); `--ref-hessian`: against an exact Hessian of the same orbitals, what the first-order form leaves |
| `terms_time.py` | from stored orbitals: one timed evaluation of the exchange terms and of the RI-J terms, without a reference (`--basis`): for molecules whose exact terms take hours (the 57-atom doublet of `bench/diag/wb97mv/uks_ts_audit/`) |
| `edit_example.py` | an example (`examples/wb97mv_ts.py`, `examples/wb97mv_hessian.py`) with its molecule and switches replaced, to stdout: to run an example as written on another molecule (`--xyz`, `--spin`, `--basis`, `--smd`, `--set NAME=VALUE`, `--response`, `--save-hessian`) |
| `common.py` | shared: the molecule and the stored orbitals (`orb.npz` of `bench/diag/cpu_audit/audit_profile.py`) |

`bench/diag/cpu_audit/audit_profile.py --sgx-deriv LEVEL --deriv-auxbasis aug_etb` gives the Hessian by its parts with
the option on.
