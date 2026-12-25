# my-pyscf

Exact speedups of PySCF and GPU4PySCF: every change keeps the results of the unmodified codes to rounding (energies
within 1e-9 Eh, the same SCF cycles). `NOTES.md` is the full log: the CPU iterations (It0-It26 and the PCM work, PySCF, qcint) and the
GPU4PySCF investigation (parts 1-39, measured on a GTX 1650 Super), with every measurement and the reasons for each
change.

Since 2026-11-07 the PySCF fork also has an opt-in approximation, RI-J with seminumerical exchange set up as ORCA's
RIJCOSX (`NOTES.md`, "RIJCOSX in PySCF"): RI-J through a J-engine that stores no 3-index tensor, SGX's K screened by
shell pair, grid levels 0 -> 1 and the energy once more on level 2. On node2 it runs about as fast as ORCA 6.1.1's
RIJCOSX (caffeine and n-C20H42/def2-TZVP B3LYP: 58 and 123 s against 57 and 110 s; n-C20H42/def2-QZVP 651 against
620 s) with the same errors against exact (-0.56 and -1.03 mEh), in 2-3.5 GB and nothing on disk. For wB97M-V most
of the time is VV10, which PySCF evaluates in every cycle on the XC grid: set `mf.nlcgrids.level = 1` (n-C20H42:
427 s, the energy within 2e-5 Eh of the default grid's; ORCA 242 s with VV10 added after the SCF, 1206 s with it in
every cycle). VV10 runs on the fused XC kernels, so wB97M-V needs the memory of wB97X (3.3 GB at the default
max_memory). The exact defaults are unchanged.

The analytical Hessian's VV10 terms (energy second derivative, Fock derivative, CPHF and TDDFT response) were
rewritten on the fused kernels and matrix products, with the same results to 4e-13 (`NOTES.md`, "The wB97M-V
Hessian"): the exact wB97M-V/def2-TZVP Hessian of n-C20H42 takes 2 h 17 min on the laptop (VV10 40 min of it,
estimated at ~15 h before), propane/def2-SVP 19.6 s instead of 220 s. One change is not to rounding: the CPHF no
longer recomputes the response of its solution (one response fewer) and starts from the uncoupled solution as an
explicit guess, so DFT Hessians move within the CPHF's own convergence error, 1e-7 to 1e-5 in Hessian elements
(PySCF's Krylov solver stops short of its tolerance for DFT; converged, the old and new start agree).

For wB97M-V/def2-TZVPD with production grids (`NOTES.md`, "wB97M-V/def2-TZVPD: the review and what came of it";
caffeine, 614 functions, XC grid (99,590), VV10 grid (50,194), the laptop): `mf.two_level = True` gets the exact
SCF's own solution from 2 of its Fock builds instead of 15, iterating on a cheap model's Fock matrix corrected at
a reference density (178.7 s against 451 s, the energy within 1.3e-10 Eh). The XC and VV10 terms of the RKS gradient are
contracted on the grid (14.5 -> 4.9 s), SGX evaluates the exchange of a range-separated hybrid in one pass (needs
the qcint of this workspace), and the CPHF response of the Hessian takes its own grids (`mf.set_second_grids(2)`,
`mf.set_second_nlcgrids(1)`) and seminumerical K (`hobj.sgx_response = True`, now on grid level 1): the Hessian in
2041 s against 3176 s, frequencies within 0.04 cm^-1 of the exact response's (VV10 response on level 0: 1867 s,
0.07 cm^-1).
Hessians solve their CPHF equations with `cphf.solve_residual` to a residual of 1e-4 by default
(`hobj.cphf_residual_tol`; `None` for PySCF's Krylov solver): at its default tolerance the Krylov solver stops
short of a converged solution for DFT, by 0.01-0.03 cm^-1 for closed shells, 0.3 cm^-1 for wB97M-V in SMD and
1.2 cm^-1 for a UKS/B3LYP radical, and takes longer.
SMD and PCM Hessians and gradients no longer recompute the surface integrals for every nuclear coordinate or hold
surface arrays quadratic in the points with nine components (`NOTES.md`, "SMD Hessians, UKS and the rest of the
wB97M-V list"): the solvent terms of caffeine's SMD Hessian take 32 s (above 16 GB and unfinished before), the
solvent term of its gradient 6.5 s instead of 45 s. The CPHF of a solvated model runs from the same factors as in
the gas phase (it fell back to AO matrices for every PCM/SMD Hessian: 1549 -> 668 s), so caffeine's
wB97M-V/def2-TZVPD Hessian in SMD water takes 2156 s and about 12 GB (`max_memory` 12000), with the VV10 response on level 1
(`mf.set_second_nlcgrids(1)`: level 0 moves a soft mode of H2PO4- in SMD by 0.2 cm^-1). UKS has the same gradient
and response options, and Hessians of VV10 functionals, which upstream does not implement.
At production size (`NOTES.md`, "A production-size energy and gradient": NAD+ in SMD water, 1916 functions, 14,934
surface points, 10 threads, `max_memory` 16000): the exact energy and gradient take 59 and 73 minutes, with
`mf.RIJCOSX(auxbasis=df.aug_etb(mol))` 28 and 7.5 minutes (-4.3e-5 Eh, gradient within 9.8e-5 Eh/Bohr) in at most 17.9 GB. The SMD gradient asked for
about 45 GB there for the derivatives of its surface matrices (by their sizes; 20 GB at 10,000 points) and takes 1.2 GB now, and the RI-J
gradient runs through the J-engine (232 -> 31 s).
These are in the tags below, from `perf-2026-11-10` on (PySCF and qcint together: the one-pass exchange of a range-separated
hybrid needs the new qcint). `examples/wb97mv_hessian.py` has the settings.
Since `perf-2026-11-24` the analytical DFT Hessian has its grid response (`hobj.grid_response = True`, which
raised NotImplementedError; RKS, UKS and their density-fitted versions, LDA to meta-GGA and VV10; `NOTES.md`, "The grid
response of the analytical DFT Hessian"): it is then the derivative of the grid-response gradient, to 1e-8 against
finite differences. Without it, wB97M-V/def2-TZVPD at (99,590) puts the Cl force constant of HCl 8% too stiff, CH3Cl's
C-Cl stretch 3.7 cm^-1 high and the soft modes of an SN2 saddle point up to 41 cm^-1 off (light-atom molecules: 0.3
cm^-1 or less). It costs about 17% of paracetamol's wB97M-V/def2-SVP Hessian and stays off by default, as upstream.
With it, 99 radial points on P, S and Cl are within 0.08 cm^-1 of 150 and 250 (they were up to 4 cm^-1 off).
`examples/wb97mv_ts.py` is a transition-state search with geomeTRIC from that Hessian (`geometric_solver.kernel`
takes a Hessian array as `hessian`), with the frequencies and the free energy at the saddle point. Both TS examples
leave out the grid points that hold less than 1e-7 electrons together (`mf.small_rho_cutoff = 1e-7`, off by default):
at 57 atoms 83% of the XC grid's points remain, an estimated 5% of the Hessian, and the imaginary and soft (34-56
cm^-1) modes of two saddle points moved by 3e-4 cm^-1 at most (`NOTES.md`, "Pruning: low-density grid points and a
VV10 pair cutoff").
Since `perf-2026-11-25` Hessians of open-shell molecules run at production size (`NOTES.md`, "A UKS
transition-state Hessian at production size: the audit"; a 57-atom doublet in SMD water, wB97M-V/def2-TZVP, 1198
functions, on the laptop's 10 cores). The solvent's Hessian terms kept an array for every task of their thread
pool (22.5 GB there on 8 threads, more on more; the term now takes 6.7 GB), the unrestricted CPHF and Fock
derivative made the AO matrices of all 342 perturbed densities where the restricted ones work from their factors,
and the two-electron second derivatives were screened like Fock matrices, by one density element (now by the two
each integral meets: the two passes take 24 min instead of 57, and the Hessian moves by 7e-10). Its Hessian is now
about 6 h, half of it the CPHF equations, and 15-20 GB; 5 h with RI-J in the response
(`hobj.sgx_response_auxbasis = 'aug_etb'`: 78 s instead of the 942 s of direct J in each evaluation of the response
of its 171 perturbations, for 0.1 cm^-1). A step of its RIJCOSX search (SCF and gradient) takes 17 min. The parts
were timed one at a time, not as one run. `examples/wb97mv_ts.py` has the switches for such molecules: `RIJCOSX`,
`SGX_RESPONSE` and `START_HESSIAN_BASIS`, and takes unrestricted orbitals when `mol.spin` is set.
Since `perf-2026-11-25b` such a Hessian tells where it is (`NOTES.md`, "Progress lines of the analytical Hessian"):
at `verbose = 4` every step that has run for 30 s writes a line at each 10 percent, as the integral passes did
(`XC second derivatives, grid response: 45% of the grid after 31 s`, `J and K Fock matrix derivatives: 81% of the
atoms ...`, `CPHF cycle 1 after 40 s: max residual 0.117931, 48 of 48 perturbations left` for a 16-atom radical; the
terms of a response and the VV10 pair kernels too); before, a 57-atom Hessian wrote one line in the hours after its
second-derivative integrals. The CDS
term of the SMD Hessian no longer writes the 6 natm geometries of its finite differences there (`verbose = 6` has
them); the same in the GPU tree. `lib.logger.PROGRESS_AFTER` and `PROGRESS_STEP` set the 30 s and the 10 percent.
Since `perf-2026-12-01` the gradients of a COSX or RIJCOSX model refuse a solvent model that was applied before it:
`mf.SMD().RIJCOSX().nuc_grad_method()` raises NotImplementedError, where it returned the gradients without the
solvent's terms (for water, 1e-2 Eh/Bohr off with PCM and 14 with SMD, without a warning). The solvent goes on last,
`mf.RIJCOSX().SMD()`, as in the examples; that order is unchanged. The guard is the one of pyscf/pyscf#3695.

TDDFT at wB97M-V/def2-TZVPD was audited on 2026-12-13 (`NOTES.md`, "TDDFT (TDA) at wB97M-V/def2-TZVPD: the audit and
what came of it"; caffeine, 5 singlets, the laptop). In both trees, tag `perf-2026-12-13` (Python only: nothing to
rebuild): the Davidson adds as many trial vectors per cycle as states are sought, after a fix of its dependence test,
which dropped independent corrections once the residuals fell below 1e-6 (TDA 1657 -> 1180 s, full TDDFT 8876 -> 5459
s, the same energies); the solvers follow the whole guess, which holds at least `td.min_guess = 5` gaps (with one state
the solver had returned S2 as converged where HOMO -> LUMO is not in S1's irrep: caffeine, uracil); the excited-state
gradients of VV10 functionals have their VV10 terms (the GPU ones were 5-9e-4 Eh/Bohr off, the CPU ones refused). In
PySCF also: a solvated TDDFT keeps the factored XC response (5.3 -> 1.0 s per trial vector), the RKS TD of an RIJCOSX
SCF no longer stops, and `td.two_level = True` takes its guess from the excitations of the two-level SCF's cheap model
(TDA 2114 -> 1190 s at 6 threads). In GPU4PySCF also: the UKS response leaves the VV10 kernel out with
`exclude_nlc`, as RKS does.

Since `perf-2026-12-14` the TDA/TDDFT gradients of both trees take `td_grad.grid_response = True` (`NOTES.md`, "The
grid response of the TDDFT gradients, and VV10 guards on the GPU"; Python only), as the ground-state gradients and
Hessians do: the gradients of the energy on grids that move with the atoms, VV10 included, within 1-2e-7 Eh/Bohr of
central differences, with sums over the atoms of 1e-14 where they were 3e-5 (water) to 1e-3 (H2O+). Off by
default; caffeine wB97M-V/def2-SVP on the default grids +20% on the laptop, +17.5% on the GPU, nearly all of it
the VV10 part. The GPU's other TD derivatives that leave out the VV10 terms (ris and spin-flip gradients,
nonadiabatic couplings) now raise for VV10 functionals instead of returning results without them.

Since `perf-2026-12-14b` (`NOTES.md`, "The TD gradients' follow-ups"; both libraries changed, so
`scripts/cpu_setup.sh` and `scripts/gpu_setup.sh` rebuild them) the VV10 part of that response takes S from a
kernel over each pair of grid points once and reuses the VV10 response of the fixed-grid terms: +6.6% on the
laptop, +3.1% on the GPU. In PySCF also: the TD gradients allow the Z-vector 50 cycles (caffeine's S1 needs 21;
20 stopped it), print CPHF progress lines after 30 s, and the ground-state VV10 grid response no longer gives the
points below the density cutoff a weights' term (1e-9 Eh/Bohr).

Since `perf-2026-12-14c` (`NOTES.md`, "The TD gradients' VV10 pair kernels"; both libraries changed, so
`scripts/cpu_setup.sh` and `scripts/gpu_setup.sh` rebuild them) the VV10 terms of the TD gradients take f_t of one
density (twice per gradient) and the grid response's pair motion from kernels over each pair of grid points once:
caffeine's S1 gradient takes 942 s on the laptop and 1739 s on the GPU without `grid_response` (was 983 s and
1824 s), 972 s and 1770 s with it (was 1047 s and 1880 s), so the response now adds 3.1% and 1.8%.

Since `perf-2026-12-14d` (`NOTES.md`, "The VV10 f_t kernel of several densities, each pair once; one density to the
kernel of one"; PySCF's library changed, so `scripts/cpu_setup.sh` rebuilds it; GPU4PySCF changed in Python alone)
the VV10 response of one trial density comes from the kernel of one density in both trees, and PySCF's kernel of
several densities goes over each pair of grid points once. The Z-vector of a TD gradient takes one density in each
Krylov cycle: caffeine's S1 gradient takes 466 s on the laptop and 651 s on the GPU without `grid_response` (was
942 s and 1739 s), 489 s and 683 s with it (was 972 s and 1770 s). The Hessians gain a few seconds: their calls carry
many densities.

Since `perf-2026-12-15` (`NOTES.md`, "The Z-vector's VV10 response on coarser grids"; Python only, nothing to rebuild)
a TD gradient can take the VV10 response of its Z-vector on a coarser grid: `mf.set_second_nlcgrids(1)` in PySCF (the
Hessians' switch, which the TD gradients already took) and `td_grad.cphf_nlcgrids_level = 1` in GPU4PySCF (new), both
off by default. On caffeine's default grids the S1 gradient (without `grid_response`) then takes 193 s on the laptop
and 225 s on the GPU, against 477 s and 651 s on the full grid in the same runs, and moves by 2.1e-7 Eh/Bohr at most.
PySCF's TD gradients also keep their ground-state VV10 data for the next gradient of the same molecule; before, the
second gradient built them again (46 s for caffeine).

`examples/wb97mv_tda.py` puts the excited-state work together (`NOTES.md`, "An excited-state example"): the
wB97M-V/def2-TZVPD TDA at a geometry (excitation energies, wavelengths and oscillator strengths; the orbital
transitions in its output), the gradient of one state with `grid_response` and the Z-vector's VV10 response on
level 1, and geomeTRIC's optimization of that state, with its emission energy and the adiabatic excitation energy at
the minimum. The optimization starts from the geometry displaced at random by up to 0.05 A (`START_DISPLACEMENT`):
an optimization keeps the symmetry of its start, and formaldehyde's S1 is pyramidal, so from the planar geometry it
stops at the planar saddle point, 0.011 eV higher and with an emission energy 0.22 eV higher. Formaldehyde takes 2.2
minutes on 6 cores of the laptop. PySCF's TD gradients take neither PCM/SMD nor density fitting or RIJCOSX, so the
example runs in the gas phase with exact J and K.

The CPU pathway at wB97M-V/def2-TZVPD in SMD water was audited by its parts on 2026-12-21 (`NOTES.md`, "The CPU
pathway at wB97M-V/def2-TZVPD in SMD water by its parts"; the examples' settings, caffeine and a 16-atom radical, 8
threads of the laptop, Linux `perf`): the exact two-electron integral passes are 37% of caffeine's single point,
92% of its gradient and 48% of its Hessian (the radical: 20%, 84% and 31%). Three of the audit's other items are in
`perf-2026-12-22` (PySCF's library changed, so `scripts/cpu_setup.sh` rebuilds it). The grid-response term of the XC second derivatives works from the orbitals
in kernels over the grid points (caffeine 146 -> 26 s, the same to 1e-12). The two-level SCF takes the cheap
model's potential of a reference from the build it has just made and starts the DIIS of its micro cycles from the
cheap SCF's last cycles: 5 builds of the cheap model after its SCF instead of 7 or 8, a single point 6% (caffeine)
to 10% (the radical) shorter, the energy within 6e-11 Eh. And the VV10 pair sums of a Hessian that are matrix
products are made in single precision and added up in double (`hessian.rks.VV10_SINGLE_PRECISION`, on by default;
`False` for double precision): Hessian elements within 1.6e-11 Eh/Bohr^2 and frequencies within 1.4e-7 cm^-1, the
CPHF in the same cycles. With `grid_response` on 8 threads, caffeine's Hessian takes 2159 s instead of 2402 s and
the radical's 775 s instead of 914 s; the single points 253 s instead of 269 s and 100 s instead of 111 s (caffeine
with the RIJCOSX model: 177 s instead of 188 s); the gradients are unchanged (caffeine 206 s, 53 s with RIJCOSX).
The two-level SCF now stops at another point within `conv_tol` (the density 3e-6 away and as well converged), so
against earlier runs at `conv_tol` 1e-9 gradients move by 1e-6 Eh/Bohr and frequencies by 0.005 cm^-1.

Since `perf-2026-12-22b` (`NOTES.md`, "Seminumerical exchange and RI-J for the Hessian's terms at fixed orbitals";
PySCF's library changed, so `scripts/cpu_setup.sh` rebuilds it) an RKS or UKS Hessian can take its two-electron
derivative terms at fixed orbitals, the exact integrals that were 54% of caffeine's Hessian and 37% of the radical's
after the audit, from seminumerical exchange and RI-J: `hobj.sgx_deriv = True` evaluates their exchange part on
SGX's grid of level `hobj.sgx_deriv_level` (2), and `hobj.sgx_deriv_auxbasis = 'aug_etb'` their Coulomb part by
RI-J. The SCF and its orbitals are untouched, and both are off by default. With both, at the examples' settings on 8
threads, caffeine's Hessian takes 1226 s instead of 2213 s and the radical's 562 s instead of 813 s; at 9 to 11
atoms nothing is gained. Against the Hessian with the exact terms the frequencies change by at most 0.2 cm^-1 on
the four molecules compared (rms 0.03 to 0.05), most at the softest modes, and the imaginary modes of two saddle
points by at most 0.09 cm^-1. The error is that of the quadrature and falls with the level (0.14, 0.13, 0.016 and
0.001 cm^-1 on levels 2 to 5 for a 9-atom saddle point); level 1 is too coarse (3.3 cm^-1). For the Coulomb part
use `aug_etb` or a fitting basis made for the orbital basis: `def2-universal-jfit` moves frequencies by 1.3 to 4.9
cm^-1. RHF and UHF Hessians and density-fitted SCF objects refuse the option; a Hessian of production size was
not run with it (its terms alone at 57 atoms: 1111 s). It was on 2026-12-23, and the option's error in it was
measured on 2026-12-24 from the exact terms and that run's first-order orbitals: 0.10 cm^-1 at most in the
57-atom doublet's frequencies (rms 0.02, 0.02 at most below 100 cm^-1), the size it has at 9 to 24 atoms
(`NOTES.md`, "The error of `sgx_deriv` at 57 atoms").

Since `perf-2026-12-22c` (`NOTES.md`, "The Hessian's memory against `max_memory`, by its steps" and "The examples take the
Hessian's J/K terms at fixed orbitals from `sgx_deriv`"; Python only, nothing to rebuild):
- **Memory.** A DFT Hessian releases the integrals that the SCF stored (`SCF.semi_direct`) when its XC steps do
  not fit beside them under `max_memory`, and says so in the output; the seminumerical exchange of the CPHF
  response no longer keeps one block's array through the next block. With `max_memory` 12000 the Hessians of the
  radical and of caffeine peak at 12.1 and 12.4 GB where they peaked at 14.4 and 16.2 GB, in the same time and
  with the same results. What is left above the limit is the response's seminumerical exchange, by 1 to 3%.
- **The fitting basis of `sgx_deriv`'s Coulomb terms.** `hobj.sgx_deriv_auxbasis = 'aug_etb'` is now
  `df.hessian.rij.aug_etb_deriv(mol)`: the even-tempered basis of `df.aug_etb` with the functions that the
  derivative of the density takes (each angular momentum with the exponents of the one below as well, and one
  more angular momentum; 1.7 to 1.8 times the functions). With `df.aug_etb` itself the bending mode of H + H2,
  whose atoms have no neighbour with more fitting functions, was 1.2 cm^-1 low (def2-TZVP); it is 0.002 cm^-1 off
  now, and the fit alone costs 0.002 to 0.04 cm^-1 on three small molecules where it cost 0.04 to 0.10. Against
  the Hessian with the exact terms the frequencies of the radical are now within 0.11 cm^-1 (0.13 before), those
  of caffeine within 0.10 (0.11) and those of the two saddle points within 0.15 and 0.11 (0.20 and 0.11). The
  RI-J terms take 6 s more of the radical's Hessian (558 s; 769 s with the exact terms) and 19 s more of
  caffeine's (1209 s), and 0.2 GB at most while they run.
- **The examples.** `examples/wb97mv_hessian.py` and `examples/wb97mv_ts.py` take the J/K terms at fixed orbitals
  from `sgx_deriv` as they are written (`SGX_DERIV = True` in the TS example, for its start Hessian and the
  Hessian at the saddle point; `False`, or without the two lines of the Hessian example, the integrals are exact).
  The TS example's eight variants on HCN <-> HNC and H + H2 find the old example's saddle points with its
  frequencies within the printed 0.1 cm^-1 (0.2 for HCN in SMD), in the same number of steps except HCN's search
  on RIJCOSX gradients (12 steps for 9, 1.2 cm^-1), which stops where that model's gradient is converged; at one
  geometry the option changes HCN's frequencies by 0.006 cm^-1 or less. The GPU example is unchanged: the option
  has no GPU counterpart.
- **In SMD, the frequencies of a hydrogen between two heavy atoms** can be far off, with or without the option:
  the non-electrostatic (CDS) term of SMD does not see that hydrogen while its sphere is covered by its
  neighbours', and has a large curvature just beyond. For CH3 + CH4 that is 0.021 A off the C...C line, and two
  end points of searches for its saddle point, 1.4e-6 Eh apart and 2 to 3 degrees from the linear C-H-C of the
  saddle point, differ there: the lowest real modes at 40, 57 and 76 cm^-1 at one, a second imaginary mode
  (-1009 cm^-1) at the other, where the saddle point has 55, 309 and 311 cm^-1 and the gas phase at the second
  end point 111, 324 and 324; the free energies are 0.45 kcal/mol apart. The Hessian with the exact integrals
  has the same modes. Not changed (`NOTES.md`, the second section named above).

Since `perf-2026-12-23` (`NOTES.md`, "The Hessian after `sgx_deriv`: its XC terms at fixed orbitals in one pass, the
kernel part of the XC Fock derivative from the orbitals, and a two-level CPHF"; PySCF's library changed, so
`scripts/cpu_setup.sh` rebuilds it) the XC terms of a DFT Hessian and its CPHF with a VV10 functional are faster,
without a new approximation:
- **The XC second derivatives at fixed orbitals** come from one pass over the grid that works with the occupied
  orbitals, where three passes built matrices in the pairs of AOs (`hessian.rks._get_exc_deriv2`): caffeine
  154 -> 36 s and the radical 111 -> 22 s with the grid response, the arrays the same to 2e-12. A 57-atom
  doublet at def2-TZVP: 1206 -> 539 s without the grid response (713 s with it); the terms of the AOs of two
  atoms, which grow with the square of the atoms that a block of points sees, are most of that.
- **The XC Fock matrix derivatives** take their kernel potentials from the same orbital response of the
  density: caffeine 128 -> 118 s, the radical 79 -> 69 s, the arrays the same to 4e-15.
- **A two-level CPHF** (`hobj.cphf_two_level`, on by default; `False` for the plain solver): the cycles of trial
  vectors take the VV10 response on grids of level 0 (`hobj.cphf_two_level_nlcgrids_level`), a tenth of its
  cost on the level-1 grids of the response; the solution takes it once on the response's own grids, and the
  solver goes on with the model's own response only for perturbations whose residual is then above
  `cphf_residual_tol` (none on either molecule). A term that `hess_elec` adds keeps the Hessian right to second
  order in the residuals, as the plain solver's is; the same term was missing between two blocks of atoms of
  the plain solver, for molecules whose perturbations do not fit in one. Caffeine's CPHF 554 -> 465 s, the
  radical's 232 -> 199 s.

At the examples' settings on 8 threads caffeine's Hessian takes 991 s instead of 1209 s and the radical's 424 s
instead of 558 s, with Hessian elements within 5e-8 Eh/Bohr^2 and frequencies within 7e-5 cm^-1 of those of
`perf-2026-12-22c` and the memory peaks where they were; the TS example takes the same steps to the same saddle
points. What is left of caffeine's Hessian: the CPHF 47% (the XC kernel and the seminumerical K of its trial
vectors are 35% of the Hessian), the second derivatives at fixed orbitals 33%, the XC Fock derivatives 12%. A
Hessian of production size was not run.

Since `perf-2026-12-23b` (`NOTES.md`, "The CPHF's XC response with matrix products in single precision; the
seminumerical K assessed"; PySCF's library changed, so `scripts/cpu_setup.sh` rebuilds it) the XC-kernel response of
the trial vectors of a DFT Hessian's CPHF runs its matrix products in single precision (`hobj.cphf_xc_single`, on by
default; `False` for double precision). The densities of the trial vectors, their potentials and the sums over the
grid stay in double precision, and two tests keep the diffuse functions of a basis from multiplying the rounding
errors: the AO rows with large orbital coefficients are taken in double precision (71 of 402 for the radical), and
a trial vector whose AO coefficients are too large next to its orbital coefficients goes through the
double-precision kernel (5 of 272 and 3 of 364 responses of the two CPHFs). The XC response is 1.75 to 1.97 times as
fast (1.96 for a 57-atom doublet at def2-TZVP), the CPHF equations alone take 18 to 19% less from stored orbitals,
and the solver takes the same cycles to the same residuals: caffeine's Hessian 717 -> 655 s and the radical's 305 ->
267 to 275 s, with Hessian elements within 1.7e-9 Eh/Bohr^2 and frequencies within 3e-6 cm^-1 of double precision
and the memory peaks where they were; the TS example takes the same steps to the same saddle points. A small
molecule's Hessian is then the same from run to run to 1e-10 to 2e-10 Eh/Bohr^2 where it was to 1e-13 (the OH
radical). These times are not on the clock of the paragraphs above: the laptop's 2.0 GHz cap lifted on
2026-12-23, and since then it runs at 3.0 to 3.3 GHz, thermally limited, 1.4 to 1.5 times as fast (under the cap the
two Hessians took 991 and 424 s without this change). Single precision for the seminumerical K of the trial vectors
was measured and not done: 4 to 6% of a Hessian at the most, for a rewrite of its kernels. A Hessian of production
size was not run.

Since `perf-2026-12-24` (`NOTES.md`, "The review's SCF and gradient items in the tree: a search step 24 to 30% faster",
after "The SCF and the gradient of a search step by their parts; what could make them faster"; Python only, no
rebuild) a step of a geometry search, the SCF from the orbitals of the geometry before and then the gradient, takes
24 to 30% less with the RIJCOSX model. In the two-level SCF, a model that shares J and K with its cheap model (a
RIJCOSX model: the two differ in their grids) takes both from the cheap build of a reference's density and evaluates
the XC terms only; the cheap model takes the solvent's surface terms from its Coulomb fit, inside its J build
(`mf.two_level_solvent_fit`, on by default), where every Fock build made two passes over the surface integrals, and
the model's own terms stay exact; and the correction cycles stop on looser thresholds (an energy change of `conv_tol`
and 0.6 `conv_tol_grad`, for 0.1 and 0.3 of them) and then on a second-order bound of the energy left, so that the
confirming build passes by a test that these cycles control. An unrestricted model fits the J of its total density,
once, in the Fock build and in the gradient; the solvent's surface matrices are made over the threads, the solver
term of its gradient in one pass over the pairs of surface points instead of four, and its charges without a Fock
term that nothing used. `examples/wb97mv_ts.py` runs its RIJCOSX search model without the energy on the larger SGX
grid, one K build per step that a search does not need (`RIJCOSX` is still off by default there). wB97M-V in SMD
water on 8 threads: a step of a 57-atom doublet (def2-TZVP) 1443 -> 1018 s (the SCF 1152 -> 770 s, with 5 Fock
builds of the cheap model after its SCF where there were 8; the gradient 291 -> 248 s), caffeine's 209 -> 158 s and
a 16-atom radical's 107 -> 81 s (def2-TZVPD); with the exact model the SCF of the 57-atom step 1562 -> 1335 s and
the two test molecules' steps 438 -> 418 s and 149 -> 134 s. Every SCF took two Fock builds of its model, as before.
What the SCF accepts is unchanged, but it stops elsewhere inside that test: energies within 5e-10 Eh, gradients
within 2.7e-6 Eh/Bohr and a Hessian's frequencies within 0.010 cm^-1 of the previous tag's; the TS example's 16
searches take the same steps, but for the one with the RIJCOSX model, which takes 10 for 12 and ends 1.0 cm^-1
away. The step's memory peak is within `max_memory` now (13.1 GB for 14.7 at a limit of 14.0: the blocks of the
seminumerical K's gradient were sized for too few arrays). These times are at 2.0 GHz, as those of the paragraphs
before the last one: the laptop ran under its cap again from 2026-12-23 13:16 to 2026-12-24 06:48, and pairs of runs
on the faster clock after that give -23 to -25% for the two test molecules' steps. Not run: a whole search at
production size, and the exact model's gradient at 57 atoms. The 57-atom doublet's Hessian was run in one piece
with `perf-2026-12-23b` (`NOTES.md`, "The 57-atom doublet's Hessian in one piece"): 4 h 28 min on 8 threads (its
first 8% on the faster clock), 66% of it the CPHF equations, with a memory peak of 15.6 GB at `max_memory` 14000.

Since `perf-2026-12-24b` (`NOTES.md`, "The CPHF's blocks of points and of perturbations follow `max_memory`"; Python
only, no rebuild) the CPHF equations of a Hessian go by `max_memory`. They are solved for as many atoms together as fit
under it, by a count of what the solver keeps and what an evaluation of the response takes, and for 8 atoms at the
least, also where those do not fit; before, the blocks came from a fixed 2000 MB whatever the limit was. A line of the
output has the choice and the `max_memory` from which all atoms go together. The seminumerical exchange of the trial
vectors sizes its blocks of grid points beside its own arrays. The 57-atom doublet's CPHF (def2-TZVP, SMD water, 8
threads, `max_memory` 14000; run alone, with the memory of the rest of its Hessian held) peaks at 13.8 GB for 15.6 and
is never above the limit, where it was for an hour. At 12000 a 16-atom radical's Hessian peaks at 11.7 GB for 12.1 and
caffeine's at 11.9 for 12.4 (def2-TZVPD), in the same time (274 and 645 s, on the faster clock) and with the same
results within 1.1e-9 Eh/Bohr^2. A small limit costs time now: that 57-atom molecule takes 8 blocks up to 10000 MB, 5
at 10667 (what `scripts/pyscf-env.sh` sets in a 16 GB job), 2 from 14000 and one from 19419 (a job of 30 GB), and 8
blocks for 2 add some 20% to its Hessian by estimate. One step there may still be above the limit, the XC Fock
derivative, which has a rule of its own (14.5 GB for 150 s in the run of 2026-12-23). Not run: a whole Hessian of that
molecule with this tag.

Since `perf-2026-12-24c` (`NOTES.md`, "SMD gradients of a few small molecules were wrong"; PySCF's `libsolvent` changed, so
`scripts/cpu_setup.sh` rebuilds it) the gradient of SMD's non-electrostatic term has room for every vertex of the
circles in which the atoms' spheres cut each other, the change of upstream's open pull request #3658. Before, it was
wrong for some molecules of 6 to 8 atoms, by up to 2.3e-2 Eh/Bohr: of 29 tried, staggered ethane at every geometry,
CH3SH, CH3NH2 and CH3OH at 69, 18 and 10% of slightly distorted ones, C2H5F and CH3PH2 at less than 1%. Energies were
right. SMD optimizations and frequencies of such molecules from before this tag are suspect. The systems measured here
are not affected: at 56 geometries of 3 to 96 atoms the gradient is the same to the last bit. GPU4PySCF has the same
error in its own copy of the routine; the pinned tag does not have the fix yet.

Since `perf-2026-12-25` (Python only; `NOTES.md`, "The derivatives of a scaled VV10 term ignored its factor" and "TDA/TDDFT
starting guess") gradients, Hessians and responses of functionals with a fraction of VV10, such as `0.5*wb97x-v`, use that
fraction; before, they took the whole term (gradients of water off by up to 5.9e-4 Eh/Bohr). wB97M-V results are the same to
the last bit. TDA and TDDFT start from `nstates` + 4 orbital gaps (`td.extra_guess = 4`, which replaces `td.min_guess`),
also with k-points: of 384 TDA runs on 12 small molecules 2 miss a state where 28 did, for about 21% more trial vectors
(none for one state). GPU4PySCF has neither change.

GPU4PySCF has the two-level SCF since `perf-2026-11-22` (`NOTES.md`, "GPU4PySCF, part 36"; a GTX 1650 Super,
caffeine, wB97M-V, XC grid (99,590), VV10 grid (50,194), SMD water): `mf.two_level = True` iterates with the same J
and K on coarser XC and VV10 grids and evaluates the model's own grids twice, in the plain SCF's number of cycles:
the def2-SVP SCF takes 53 s instead of 127 s, def2-TZVP 273 s instead of 380 s, def2-TZVPD 584 s instead of 727 s,
with energies within 4e-11 Eh of the plain SCF's. The gradient takes the solvent's surface charges and the VV10
potential from the SCF's last cycle, the exchange derivatives of a range-separated hybrid in two passes of n roots
instead of one of n and one of 2n, and the solvent's terms without arrays of three times the surface points squared:
def2-SVP 15.4 -> 7.4 s, def2-TZVP 47 s where the card's 4 GB ran out before, def2-TZVPD 108 s. Without `two_level`
the energies are those of `perf-2026-11-03` to 2e-13 Eh. What is left there is the exact exchange: 70% of the
def2-TZVPD SCF and, with J, 91% of its gradient.

Since `perf-2026-11-22b` the cheap model of that two-level SCF evaluates the exchange seminumerically (`NOTES.md`,
"GPU4PySCF, part 37"): `gpu4pyscf.sgx`, a new package (upstream GPU4PySCF has no COSX) whose CUDA kernels are
generated per class of shell pairs and compiled at run time, in single precision for the cheap model, while each of
the two reference evaluations builds the model's own K. The same job's SCF then takes 42 s (def2-SVP), 130 s
(def2-TZVP) and 246 s (def2-TZVPD), and 41, 112 and 192 s with `mf.two_level_auxbasis = 'aug_etb'` (a fitted J in the
cheap model as well); energies within 2e-10 Eh of the plain SCF's, gradients unchanged. A K build of
caffeine/def2-TZVPD takes 3.1 s in double and 0.39 s in single precision against 32.8 s for the exact one.
`mf.COSX()` is the approximate model by itself (energies only: +1e-5 Eh for caffeine on its default grid). What is
left of the 192 s: the model's own K at the two references (62 s), XC (46 s), the solvent's surface integrals (40 s),
J (22 s).

Since `perf-2026-11-22c` the two contractions of a PCM or SMD model with its surface charges, done in every SCF cycle,
run on kernels of that package (`NOTES.md`, "GPU4PySCF, part 38"): 3.1 to 3.7 times faster than the Rys ones in double
precision, the plain SCF's energies unchanged to 2e-13 Eh. The same job's SCF: plain 125 s (def2-SVP), 367 s
(def2-TZVP) and 704 s (def2-TZVPD); two-level 37, 114 and 223 s, and 35, 95 and 169 s with the fitted J. What a
reference of the two-level SCF builds as a change of the density (the model's K; its J with the fitted J) now enters
the energy at second order, which took a screening error of up to 3e-11 Eh out of it.
`mf.two_level_sgx_ref_level = 3` (off by default: an approximation, 2e-12 Eh in these tests) also takes the K of the
references after the first from a seminumerical K of the change of the density, in double precision: def2-TZVPD
223 -> 208 s (169 -> 154 s with the fitted J), H2PO4- in def2-TZVPD 18 -> 14 s, 2% at def2-TZVP, and slower at
def2-SVP; in single precision it loses 2e-10 Eh with diffuse functions. Part 38 also measured an SCF's energy against
one tight build of the potential of its final density: up to 1.3e-10 Eh apart for the plain SCF, of either sign (J and K
are summed over builds that are each screened for one cycle's change of the density, as upstream does).

Since `perf-2026-11-22d` the energy is carried from cycle to cycle instead (`NOTES.md`, "GPU4PySCF, part 39"):
`mf.second_order_energy`, on by default, takes the J and K built for a cycle's change of the density at second order
in that change, where upstream traces their sum with the whole density. The Fock matrices, the cycles, the gradients
and the time are the same; the plain SCF's energy is then within 9e-12 Eh of the tight build of its own density
(def2-SVP -6.8e-12, def2-TZVP -8.2e-12, def2-TZVPD -5.7e-12, where it was +1.07e-10, -7.2e-11 and -1.26e-10), the
two-level SCF's likewise, and the two agree to 1.4e-11 Eh. This is the one change that moves a default energy with
respect to v1.9.0 beyond rounding, by up to 1.2e-10 Eh in these tests; `mf.second_order_energy = False` gives
upstream's energy back (the def2-SVP job to 5e-13 Eh), and `scripts/gpu_bench.sh` compares with v1.9.0 that way.

Since `perf-2026-11-23` the analytical Hessian is part of this (`NOTES.md`, "GPU4PySCF, part 40"; the same job,
def2-SVP, 72 nuclear perturbations). With SMD the Hessian ran out of the card's 4 GB (the allocator did not give the
device back what CuPy's pool held unused, and the solvent's terms built arrays of nine times the surface points
squared); it now takes 738 s. In the gas phase, where the baseline runs, 1464 -> 710 s. The CPHF equations are solved
by the CPU tree's residual solver (`hobj.cphf_residual_tol = 1e-4`; `None` for upstream's Krylov solver, which stops
short of convergence: caffeine's frequencies move by up to 0.30 cm^-1 with respect to the baseline's, 1.7 and 2.5
cm^-1 for a small closed- and open-shell test molecule), started from the solution of a cheap model that differs in
one thing, the grid of the VV10 response (`hobj.cphf_two_level`, on; `False` for the plain solver): the model's own
response, 80% of it VV10's all-pairs kernel, is then built once instead of six times (CPHF 894 -> 277 s), and the
Hessian is the plain solver's to 2.5e-8 a.u. The two VV10 derivative terms share their all-pairs pass, and the
solvent's response comes from stored integrals of the surface charges with the orbital products. These are the
defaults; like the residual solver in the CPU tree they move Hessians with respect to v1.9.0 by what its CPHF was
short of convergence. Two switches are not exact and off: `hobj.nlc_fock_grid_response = False` leaves out the grid
response that upstream always puts into the VV10 Fock derivative (621 s; 0.03 cm^-1), `hobj.cphf_nlcgrids_level = 0`
puts the VV10 response of the CPHF on a coarse grid, as `mf.set_second_nlcgrids` does in the CPU tree (590 s; 0.02
cm^-1). What is left of the 738 s is mostly VV10's all-pairs kernels in double precision (345 s on this card); at
def2-TZVP the exact J and K take over (2400 of 3420 s in a first run: 888 s for their second-derivative integrals,
100 s for each response of the CPHF whatever its number of trial vectors).

Since `perf-2026-11-25` (GPU4PySCF) open-shell Hessians have what the closed-shell ones had, and there is a
transition-state example for the GPU (`NOTES.md`, "GPU4PySCF, part 41"; a 16-atom radical, wB97M-V, SMD water, the
Hessian with its grid response). The XC response of the unrestricted CPHF equations is built in the MO basis, as the
restricted one (2.8 times faster in def2-TZVP; the Hessian 1669 -> 1516 s, in def2-SVP 500 -> 468 s, unchanged to
1e-9 a.u.); the CPHF equations run in as many blocks of atoms as the device memory asks for, where they stopped
unless 16 atoms fit at once (11 GB free for an open shell with 1200 functions); the solvent's stored integrals of
the two spins share one memory limit. `gpu4pyscf.geomopt.geometric_solver` takes a Hessian array for geomeTRIC, and
`examples/wb97mv_ts_gpu.py` is `examples/wb97mv_ts.py` on the GPU: on HCN <-> HNC and H + H2 (a doublet), in the gas
phase and in SMD water, it finds the CPU example's saddle points within 0.1 cm^-1. The two trees' Hessians agree to
0.002 cm^-1 for open and closed shells in def2-SVP and def2-TZVP. The GPU had exact J and K only there then, without
a RIJCOSX gradient or an approximate response (part 42, below, added both). An option with the same Hessian,
`hobj.cphf_two_level_parts = ('nlc', 'k')`, took another 10% off the def2-TZVP Hessian on this card (1365 s) and is
off: its K runs in single precision, which this card favors. Nothing was run at the CPU audit's 57 atoms (the card has
4 GB). In SMD, frequencies depend on the molecule's orientation in both trees, through the points of the cavity's
surface: a rigid rotation of the HCN saddle point moves them by up to 8 cm^-1 (0.05 cm^-1 in the gas phase), so
compare them at one geometry in one orientation.

Since part 42 (`NOTES.md`, "GPU4PySCF, part 42") the GPU has the CPU tree's two approximations for larger molecules:
analytical gradients of COSX and RIJCOSX models (`mf.RIJCOSX(auxbasis='aug_etb')`: RI-J and the seminumerical K of
`gpu4pyscf.sgx` on its level-1 grid; the derivative integrals from the same kernels, through shells of l+1 and l-1;
exact to 2e-9 Eh/Bohr against finite differences), and `hobj.sgx_response` with `hobj.sgx_response_auxbasis`, the
seminumerical K and RI-J in the CPHF response only (HCN 2e-6 in the Hessian, 0.01 cm^-1, as in the CPU tree; the
16-atom radical's def2-TZVP Hessian 1516 -> 1240 s, 0.016 cm^-1). `examples/wb97mv_ts_gpu.py` has the CPU example's
`RIJCOSX` and `SGX_RESPONSE` switches. On the GTX 1650 Super a RIJCOSX step of that radical takes what an exact one
does (92 against 93 s): the exact two-level SCF already iterates on single-precision seminumerical K, and RIJCOSX has to
stay in double precision (a density-fitted SCF rebuilds the whole potential each cycle and stalls at conv_tol 1e-10 in
single precision). It is meant for molecules whose exact K dominates a step, which do not fit that card. The
derivative of the LKO grid weights that both trees' COSX gradients use was wrong in PySCF (`VXCgen_grid_lko_deriv`:
1/f(R)^3 for 1/(f(R)^2 R), about 1e-6 of the grid terms here); it is fixed in the CPU tree, and the GPU has a kernel of
its own. `upstream/pyscf-lko-weight-derivative.md` has the details and a reproducer on stock PySCF; upstream knows it
as pyscf/pyscf#3647, with the same fix proposed in #3680 (both open on 2026-12-01), so there is nothing to report.

Both transition-state examples now end with the free energy at the saddle point (`NOTES.md`, "The TS examples: the free
energy, ..."): PySCF's thermochemistry of an ideal gas of rigid rotors and harmonic oscillators without the imaginary
mode, Grimme's quasi-RRHO entropy (freq0 100 cm^-1, ORCA's default; the GPU example has the formula itself, as the GPU
environment's PySCF 2.14 has no option for it), 1 atm or, with a solvent model, 1 mol/L, and the rotational symmetry
number of the point group within 0.01 Bohr: PySCF's own 1e-5 Bohr found the D-infinity-h saddle point of H + H2 in one
search of 16 (symmetry number 2, 0.41 kcal/mol in G). On ORCA 6.1.1's own frequencies G is ORCA's within 5e-7 Eh. Each
SCF starts from the converged density of the one before it: the search's first from the start Hessian's (projected
into the full basis with `START_HESSIAN_BASIS`), the one at the saddle point from the search's last. In 32 searches on
both trees the steps and frequencies are unchanged, with 4 to 6 fewer cycles of the cheap model at the saddle
point and the same electronic state throughout; the two Fock builds of the model in every two-level SCF stay.

The GPU example was then audited at wB97M-V/def2-TZVPD on an 11-atom radical, the H transfer CH3O + HOCH3 (`NOTES.md`,
"GPU4PySCF, part 43"; the GTX 1650 Super; `bench/gpu/ts_audit.py` times every part of the example's own text, samples
the device memory in use, and with `--ballast` shows the job a smaller card). The workflow went from 2060 s to 1571 s
with the same 34 steps, energy and frequencies. A Hessian went from 486 s to 350 s and its peak of device memory from
2966 MiB to 1111 MiB: the density derivatives of the grid-response terms run on the kernels of the Fock derivative (51 s
-> 2 s in each of the two XC terms), the second derivatives of the density come from the occupied orbitals, the second
derivatives of the grid weights are contracted in sub-blocks instead of being held for half of the free memory, two VV10
kernels are evaluated once, and the steps over the grid points follow the free memory: the same Hessian runs with 1.2 GB
of the device free (897 MiB; in SMD water 1127 MiB), where it ran out of memory. For a 16-atom radical (402 functions)
the Hessian went from 2827 s to 2469 s and its peak from 3385 MiB to 1773 MiB: J and K, left as they were, are 75% of
it. An SCF of the search went from 24.2 s to 18.4 s (the UKS density on the grid from the occupied orbitals, as RKS had
it). What is left of a Hessian: the CPHF 43%, the derivative integrals of J and K 30%, the XC terms 15%, the VV10 terms
12%; of a step of the search: the SCF 77%, the gradient 23%. Two options, off by default: `SEARCH_SCF_CONFIRM = False`
in the example (one Fock build of the model per SCF of the search instead of two: the same 34 steps, the search 15%
shorter) and `hobj.cphf_two_level_parts = ('nlc', 'k')` (on this card 10% off this Hessian and 19% off that of the
16-atom radical). A def2-SVP start Hessian did not pay at this size (50 steps for 34), and an extrapolated start density
for the SCFs of the search gained nothing (`bench/gpu/scanner_extrapolation.diff`). These changes are in the tag
`perf-2026-12-06`.

The two trees' pathways for this workflow were then compared, and what the CPU one had and the GPU one lacked was added
(`NOTES.md`, "GPU4PySCF, part 44"). The example fits the J of the cheap model of its two-level SCF
(`mf.two_level_auxbasis = 'aug_etb'`, the CPU tree's default; the model's own Fock builds stay exact): an SCF of the
search 18.4 -> 16.5 s, the workflow 1571 -> 1500 s on that tag. The tree has three more things. A Hessian at
verbose 4 writes a percent line for each of its steps that has run for 30 s and one at every 10% after it, as the CPU
tree does (`gpu4pyscf.lib.logger.Progress`: the loops over the grid, the VV10 kernels, the derivative integrals of J and
K, the solvent's steps). An unrestricted Hessian takes the Fock-derivative integrals of J and K of both spins from one
pass over the integrals, two passes where a range-separated hybrid needed four (39.5 -> 22.9 s for the radical, 341 ->
208 s for the 16-atom one; the kernels contract K with a second density, and a pass with one density takes what it
took). The second derivatives of the grid weights come from the atoms that share a grid point
(`hessian/weight_deriv2.py`) instead of every triple of atoms: for the XC grid of the CPU audit's 57-atom molecule 880 s
-> 28 s on this card, in 122 MiB of arrays where the sub-blocks took 258 MiB, and within 6e-12 of the sums in extended
precision where the kernel before was within 2e-8. With all four the workflow takes 1466 s with the same 34 steps and
frequencies, a Hessian 333 s, the 16-atom radical's 2326 s (2469 s), at the same peaks of device memory. The fork's
three are in the tag `perf-2026-12-06b`; its kernels changed, so `scripts/gpu_setup.sh` rebuilds the libraries
(the Python alone, the branch `perf`, makes a pass for each spin as before). Left as they are: progress lines within
a pass of the CPHF response, and the three things the GPU tree has that the CPU tree lacks (the two-level CPHF,
`SEARCH_SCF_CONFIRM = False`, `second_order_energy`).

```python
mf = dft.RKS(mol, xc='b3lyp').RIJCOSX()   # instead of the exact J/K or mf.density_fit()
mf.kernel()
```

The modified code lives in forks; the tags pin what was measured (`scripts/pins.txt`):

| code | fork | branch | tag | compared against |
|---|---|---|---|---|
| GPU4PySCF | [Dpgibney/gpu4pyscf](https://github.com/Dpgibney/gpu4pyscf) | `exp/prim-screen` (all changes; its CUDA kernels are generated by `bench/gpu/exp_prim_screen.py`), `perf` (the Python changes) | `perf-2026-12-15` | `v1.9.0` |
| PySCF | [Dpgibney/pyscf](https://github.com/Dpgibney/pyscf) | `perf` | `perf-2026-12-25` | master 44313dfb4 |
| qcint | [Dpgibney/qcint](https://github.com/Dpgibney/qcint) | `perf` | `perf-2026-11-10` | cdda2892f |

## Setting up the CPU PySCF on another computer

Needs Linux on x86-64 with gcc, g++, gfortran, make, git and Python 3 with venv (3.12 or newer gets the pinned
numpy 2.5.4, scipy 1.18.1 and h5py 3.16.0); cmake 3.22 or newer is installed into the venv if missing.

```bash
git clone https://github.com/Dpgibney/my-pyscf && cd my-pyscf && bash scripts/cpu_setup.sh
source scripts/pyscf-env.sh && python my_script.py   # the venv, the tree on PYTHONPATH, one thread per core
```

`cpu_setup.sh` clones the trees of `scripts/pins.txt` and builds them as measured: OpenBLAS, libxc, qcint
(profile-guided and `-march=native`, so build on the type of machine that will run it) and PySCF against them,
then checks a water B3LYP energy (20 min on node2's 6 cores). `--with-base` also builds the unmodified PySCF and
compares the XC, J and K kernels of both trees (`bench/kernels.py`); `--jobs N` sets the build parallelism.
Rerunning it after a `git pull` rebuilds only what the new pins change.

`pyscf-env.sh` works out its defaults each time it is sourced, from what the process may use: one OpenMP thread
per physical core of its CPUs, and `PYSCF_MAX_MEMORY` at 2/3 of its memory. In a Slurm job these are the job's
`-c` and `--mem` (read from its CPU binding, its memory cgroup and Slurm's variables); elsewhere they are the
machine's, with at most 20000 MB. Values you export before sourcing it win. A job script needs nothing else:

```bash
#!/bin/bash
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
source ~/my-pyscf/scripts/pyscf-env.sh   # 16 threads (8 if those are 8 hyperthreaded cores), ~45800 MB
python job.py                            # run it directly, or with srun -c $SLURM_CPUS_PER_TASK
```

## Testing GPU4PySCF on another GPU

Needs an NVIDIA GPU of compute capability 7.0 or newer, a CUDA 12 toolkit (`nvcc`), cmake, gcc, git and Python
3.10 to 3.13 (3.12 is what was tested; the pinned CuPy has no wheel for 3.14: `bash scripts/gpu_setup.sh --python
python3.12` picks the interpreter of the venv).

```bash
git clone https://github.com/Dpgibney/my-pyscf && cd my-pyscf
bash scripts/gpu_setup.sh        # the venv, and both trees (modified and v1.9.0) built for this GPU
bash scripts/gpu_bench.sh        # unit tests, then the comparison with v1.9.0 -> bench/results/<host>/
source scripts/gpu-env.sh perf   # to run your own scripts against the modified tree (base: v1.9.0)
```

`gpu_bench.sh --quick` runs caffeine def2-SVP B3LYP only (SCF, gradient, Hessian, TDDFT); the full set adds PBE,
r2SCAN, def2-TZVP, density fitting and the VV10 functionals (B97M-V, wB97M-V).
After the comparison it runs the production-like job (`bench/gpu/prod_parts.py`: caffeine, wB97M-V with the
production grids in SMD water, every part of the SCF and of the gradient timed) for v1.9.0, the modified tree and
its two-level SCF four ways (the model's own K in the cheap model, the seminumerical K, a fitted J as well, and
`two_level_sgx_ref_level = 3` on top of that). Where the modified tree is compared with v1.9.0 it runs with
`second_order_energy` off, so that the difference is the code's;
`--large` adds NAD+ on def2-TZVPD (1916 functions), for a card with 24 GB or more.

## Layout

- `NOTES.md`: the experiment log and its results.
- `bench/`: the benchmark and validation harness (CPU: `run_bench.py`, `validate.py`, `kernels.py`; GPU: `bench/gpu/`).
- `bench/results/`: raw results (the laptop's in `bench/results/`, node1's GTX 1650 Super in `node1/`, node2's
  Ryzen 5 4500 in `node2/`).
- `scripts/`: build and environment scripts (`node1_*` and `node2_*` are specific to those machines).
