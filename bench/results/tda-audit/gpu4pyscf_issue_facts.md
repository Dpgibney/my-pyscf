# Facts for upstream issues: GPU4PySCF A-D, PySCF E-G, both H, PySCF I (for the user to write up; both projects' AI_POLICY.md ask that issue text be the reporter's own)

A-D checked against GPU4PySCF master 9cb99738 (2026-12-11) and v1.9.0; for A no existing issue found (searched
"nlc gradient", "vv10 tddft", "exclude_nlc", "tddft gradient wb97m-v", "excited state gradient nlc", "TDA gradient",
"tdrks nlc"); for D none either ("davidson lindep", "linear dependency trial", "TDDFT not converged", "real_eig",
"conv_tol TDA davidson"), but the related #1105 (below D). Each of E-G names its own search.

## A. TDA/TDDFT nuclear gradients of VV10 functionals leave out every VV10 term

- Files: gpu4pyscf/grad/tdrks.py, gpu4pyscf/grad/tduks.py (`grad_elec`, `_contract_xc_kernel`).
- `_contract_xc_kernel` raises NotImplementedError only when `td.exclude_nlc` is False. With the default
  (exclude_nlc = True) the gradient runs and contains no VV10 term at all. The RKS Z-vector response is built
  by `td_grad.base.gen_response(singlet=None, hermi=1)`, which honours exclude_nlc, so it has no VV10 kernel either.
- What exclude_nlc = True means: the excitation energy omega is computed without the VV10 kernel, but the orbitals
  and orbital energies come from the ground-state Fock matrix, which contains the VV10 potential. The gradient of
  E_gs + omega therefore still has VV10 terms through the orbital relaxation:
  1. the VV10 response to the relaxed difference density (same place as f1oo[0], the energy-weighted density
     and the Z-vector right-hand side);
  2. the VV10 kernel in the Z-vector (CPHF) equations;
  3. the derivative of the ground-state VV10 potential, contracted with the relaxed density (same place as vxc1);
  4. the AO-derivative matrices of the VV10 response to the relaxed density (same places as f1oo[1:], fxcz1[1:]).
  No derivative of the VV10 kernel itself is needed (it is not in omega).
- Size (node1, GTX 1650 Super, gpu4pyscf v1.9.0-based tree; formaldehyde C 0 0 0; O 0 0 1.205; H 0 +-0.943 -0.588,
  def2-SVP, wB97M-V, grids (99,590), VV10 grid (50,194), SCF conv_tol 1e-12, TDA nstates 3, first singlet;
  central differences of E_gs + omega with h = 1e-3 Bohr):
  - analytic - FD: O z 5.73e-4, C z 4.99e-4, H y 8.89e-4 Eh/Bohr (H y has the wrong sign);
  - the ground-state gradient of the same runs: within 1.8e-6;
  - the same TDA gradient with mf.nlc = False (the functional without VV10): within 1.3e-6.
- With the four terms added (the fork's fix), analytic - FD (largest of O z, C z, H y, H z): RKS TDA singlet
  2.5e-6, triplet 2.1e-6, RPA 2.5e-6; UKS (formaldehyde cation, after B below) TDA 5.0e-6, RPA 5.2e-6. The
  ground-state gradient's own error is 1.8e-6 (RKS) and 2.0e-6 (UKS) in the same runs. Against differences on
  the grids of the reference geometry (kept fixed; the TD gradients have no grid response, so this tests their
  terms alone): water cation, cc-pVDZ, UKS TDA, 1.25e-7 (O z, H1 y, H1 z); formaldehyde def2-SVP, RKS TDA
  5.1e-7, UKS (cation) TDA 6.8e-7, RPA 6.8e-7, where the ground-state gradient differs from the fixed-grid
  differences by 5.4e-7 in the same runs (the truncation of the step).
- CPU PySCF refuses these gradients: `NotImplementedError: TDDFT gradient with NLC contribution is not supported
  yet. Please set exclude_nlc field of tdscf object to True ...`, raised although exclude_nlc is already True.
- Other GPU modules that call these kernels (or copies) without VV10 terms and do not refuse: grad/tduks_sf.py,
  grad/tdrks_ris.py, nac/tdrks.py, nac/tdrks_ris.py, nac/tdrks_grad_nacv.py, nac/tdrks_ris_grad_nacv.py,
  nac/tduks_sf.py (not measured).
- Reproducer: bench/diag/tda/td_grad_fd.py --gpu rks-tda (workspace repo), or the short version:

      from pyscf import gto
      from gpu4pyscf import dft
      def run(x):
          mol = gto.M(atom=[['C', x[0]], ['O', x[1]], ['H', x[2]], ['H', x[3]]], unit='Bohr',
                      basis='def2-svp', verbose=0)
          mf = dft.RKS(mol, xc='wb97m-v')
          mf.grids.atom_grid = (99, 590); mf.nlcgrids.atom_grid = (50, 194); mf.conv_tol = 1e-12
          mf.kernel()
          td = mf.TDA(); td.nstates = 3; td.conv_tol = 1e-6; td.kernel()
          return mf, td
      x0 = gto.M(atom='C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588',
                 basis='def2-svp').atom_coords()
      mf, td = run(x0)
      g = td.nuc_grad_method().kernel(state=1)
      h = 1e-3
      e = []
      for s in (1, -1):
          x = x0.copy(); x[1, 2] += s * h
          m, t = run(x)
          e.append(m.e_tot + t.e[0])
      print(g[1, 2], (e[0] - e[1]) / (2 * h))   # differ by ~6e-4

## B. The UKS TDA/TDDFT response ignores exclude_nlc

- File: gpu4pyscf/tdscf/uhf.py, `TDBase.gen_response` (line ~746 on master): calls
  `self._scf.gen_response(mo_coeff=None, mo_occ=None, hermi=hermi)` without `with_nlc`, and
  `scf/_response_functions._gen_uhf_response` defaults to with_nlc=True. So UKS excitation energies of VV10
  functionals include the VV10 kernel even with exclude_nlc = True (the default).
- Inconsistent with: tdscf/rhf.py (passes `with_nlc=not self.exclude_nlc` and warns), the solvated wrapper
  solvent/tdscf/pcm.py (passes it too, so solvated UKS honours exclude_nlc and gas-phase UKS does not), CPU PySCF.
- Size, on unmodified v1.9.0 (node1; formaldehyde cation, wB97M-V, grids (99,590), VV10 grid (50,194), SCF conv_tol
  1e-10, nstates 5, TD conv_tol 1e-7; bench/diag/tda/gpu_uks_nlc_kernel.py): the default energies (exclude_nlc =
  True) equal those with exclude_nlc = False to every digit printed, and differ from those without the VV10 kernel
  (the same SCF, mf.nlc = False during the TD only) by, state 1..5, meV:
  - def2-SVP TDA: +0.877 +0.867 +0.839 +1.493 +0.027
  - def2-SVP TDDFT: +0.962 +0.849 +0.786 +1.577 +0.053
  - def2-TZVPD TDA: +0.879 +0.816 +0.913 +1.488 +0.032
  - def2-TZVPD TDDFT: +0.951 +0.780 +0.854 +1.566 +0.054
  The TD with the kernel took longer: def2-SVP TDA 205 s against 117 s without it, def2-TZVPD TDA 794 s against
  669 s, TDDFT 20 s against 10 s and 52 s against 41 s (one run each).
- The UKS gradient (A) assumes no VV10 kernel in omega, so with B unfixed its finite-difference check is off by
  1.7e-5 Eh/Bohr even with A fixed.

## C. (Not a bug of A or B; context for any finite-difference check) The TD gradients have no grid response, and for
## some open-shell states it is large

- Both trees: `_contract_xc_kernel` carries "#TODO: to include the response of grids". PySCF's own UKS test of a
  meta-GGA is skipped: `@unittest.skip('tduks-mgga has large error due to grids response')`
  (pyscf/grad/test/test_tduks_grad.py). GPU4PySCF's UKS finite-difference tests use grids.level = 9 without pruning
  and tolerance 1e-4.
- Water cation (O 0 0 0; H 0 -+0.757 0.587 Angstrom, charge 1, spin 1), cc-pVDZ, UKS TDA, first state (the beta
  3a1 -> 1b1 excitation, amplitude 0.999), grids (99,590), central differences h = 1e-3 Bohr, O z component:
  - analytic - FD on grids that move with the atoms: B3LYP 5.88e-4 (GPU4PySCF and CPU PySCF 2.14.0 give the same
    digits), wB97X-V 2.65e-4, TPSS 2.25e-4, wB97M-V 3.31e-4 (3.32e-4 with mf.nlc = False). The H components agree
    to <= 3e-6 (B3LYP 1e-7), so the analytic gradient is not translation invariant: sum over atoms = 5.9e-4 (B3LYP).
  - on grids kept at the reference geometry: B3LYP O z 5.6e-9, max 1.4e-7 over O z, H1 y, H1 z (GPU4PySCF); CPU
    PySCF 2.14.0 O z 1.0e-8, max 1.4e-7. So the analytic gradient is the exact derivative of the fixed-grid
    energy, and the 5.9e-4 is the grid response.
  - finer grids do not remove it (wB97M-V without VV10, O z): (75,302) -1.39e-4, (99,590) +3.32e-4, (150,974)
    +2.47e-4, (250,1202) +1.75e-4. The ground-state gradient's error in the same runs: <= 3.8e-6 (B3LYP 7.2e-6).
- RKS for comparison: water cc-pVDZ, wB97M-V TDA singlet, max 8.3e-7 on moving grids.

## D. The Davidson solvers drop independent corrections once residuals fall below about 1e-6 (tight conv_tol)

Root cause (gpu4pyscf/tdscf/_lr_eig.py, the same in master 9cb99738 of 2026-12-11 and in v1.9.0):
- eigh (master line 239): `if dx_norm[k] > tol_residual and xt_norm[k]**2 > lindep:` keeps a correction when the
  length of the preconditioned correction *after* its projection on the trial space exceeds sqrt(lindep) = 1e-6.
  The correction is not normalized before the projection, so its length goes with the residual; at |r| below
  about 1e-6 independent corrections fail the test and are dropped as "dependent".
- real_eig: VW_Gram_Schmidt_fill_holder (master line ~1035) drops directions whose overlap eigenvalue is below
  lindep = 1e-12, again on unnormalized corrections (the eigenvalues go with |r|^2). real_eig has no fallback:
  when all are dropped it stops ("Linear dependency in trial subspace") and returns converged = False.
- eig: master already changed its test to `xt_norm > lindep**.5` with the comment "only linear dependence should
  discard a correction" (v1.9.0: `max(lindep**.5, tol_residual)`), but the corrections are still unnormalized.
- PySCF's lib.linalg_helper.davidson1 normalizes each preconditioned correction before projecting it.
- With MAX_SPACE_INC = None (#704) only the roots' corrections are added, so nothing else feeds the space when
  they are dropped; with block 20 the corrections of higher Ritz vectors (larger residuals) keep it growing.

Effect, GPU4PySCF (the fork's tree on v1.9.0), formaldehyde cation, def2-SVP, wB97M-V, grids (99,590)/(50,194),
5 states:
  - UKS TDA: conv_tol 1e-5: 8 calls, 40 vectors, 8.3 s; 1e-7: 70 calls, 350 vectors, 93 s (converged).
  - UKS TDDFT: 1e-5: 8 calls, 36 vectors, 6.7 s; 1e-7: 9 calls, 41 vectors, 7.5 s, converged = False for all 5.
  - The energies agree to the digits printed in all four.
Same in CPU PySCF 2.14.0 (_lr_eig.py identical to PySCF master as of 307b0c86b, 2026-11-30), same case, 8 threads:
  - default block 20: TDA 1e-5 8 calls/120 vectors, 1e-7 17/300 (converged); TDDFT 1e-5 23/330, 1e-7 31/368
    (converged).
  - MAX_SPACE_INC = None: TDA 1e-5 9/45, 1e-7 78/390 (converged; |r| stuck at 4.9e-7 for 40 cycles); TDDFT 1e-5
    27/89, 1e-7 33/117, converged = False.
  - RKS (neutral formaldehyde), None at 1e-7: TDA 42 calls, TDDFT 28 calls, neither converged; block 20
    converges both (11 and 19 calls).
- Not the operator: the computed TDA operator is symmetric (x_i.Ax_j - x_j.Ax_i below 1.4e-15 for 8 random
  vectors; RKS and UKS; wB97M-V, B3LYP, HF, PBE, wB97X-V).
- Reproducer without chemistry: A = diag(uniform(0.2, 2, n)) + symmetric Gaussian noise (sd 0.002-0.03), n 300
  or 1000, 5 roots from unit vectors, the diagonal as preconditioner (bench/diag/tda/davidson_synthetic.py,
  davidson_lindep.py). PySCF's eigh: at 1e-7 block 5 takes 41-186 calls (two fail), block 20 8-42; at 1e-9 all
  12 fail. With the corrections normalized before the projection: at 1e-5 the same calls, vectors and
  eigenvalues; at 1e-7 block 5 takes 10-49 calls (50-245 vectors) and block 20 8-28; at 1e-9 all 12 converge.
- The fix tested on the GPU (each preconditioned correction normalized before the projection in eigh, eig and
  real_eig; eig's test `xt_norm > lindep**.5`; bench/diag/tda/gpu_td_cycles.py), same cases:
  - UKS TDA: 1e-5: 8 calls, 40 vectors, 8.2 s (unchanged); 1e-7: 10 calls, 50 vectors, 9.0 s (was 70/350, 93 s).
  - UKS TDDFT: 1e-5: 8/36, 6.6 s (unchanged); 1e-7: 11/47, 8.9 s, converged (was 9/41, unconverged).
  - RKS (neutral): TDA 1e-5 9/45, 1e-7 11/55; TDDFT 1e-5 9/39, 1e-7 11/51; all converged.
  - MAX_SPACE_INC = 20 with the fix: more vectors and more time in every case (UKS TDA 1e-5: 7 calls, 100 vectors,
    15.0 s); the same energies.
- GPU TD tests with the fix (`-m "not slow"`: tdscf test_tdrhf, test_tdrks, test_tduhf, test_tduks,
  test_tdrks_vv10, grad test_tdrks_grad, test_tduks_grad): 78 passed, 1 failed: test_tdrks.py::test_tda_lda_triplet,
  its second half (HF/6-31G, LDA without density fitting, triplets, `td.lindep = 1e-6`, nstates = 5): it finds the
  pi pair at 1.088903 twice and misses the state at 1.079709 (0.0092 Eh). Not the fix's doing: the solver before
  the fix does the same at the default lindep (1e-12), and so does CPU PySCF 2.14 with block 20. The guess of five
  (the lowest orbital-energy differences, 0.342 x2, 0.487, 1.0998 x2) lacks the sigma excitation (1.1056) that the
  missing state needs, and no pi vector reaches it in the linear molecule; lindep = 1e-6 found it by chance
  through the corrections the old test dropped. With nstates = 6 (as the test's first half already uses) both
  solvers find all six to 8e-14; the fork's test now does that.
- At the default conv_tol (1e-5) block = nstates is the faster everywhere measured (CPU: UKS TDA 8.0 s against
  20.6 s, TDDFT 16.7 against 59.2 s; caffeine/def2-TZVPD RKS TDA 1180 s against 1657 s).

- Related, open, not ours: pyscf/gpu4pyscf#1105 (2026-12-12): benzene B3LYP/def2-SVP full TDDFT, 8 states,
  loses its bright E1u pair (7.3325 eV, f = 0.59) with MAX_SPACE_INC = None. Reproduced on node1 (GPU4PySCF
  v1.9.0 + the fork; bench/diag/tda/benzene_roots.py):
  - def2-SVP, full TDDFT: the pair missing, converged = True, 6 calls, 48 trial vectors, 6.6 s, with the fork's
    solver before the fix of D and after it alike (the issue reports master too). TDA: all 8 (the first-cycle
    exception of #731 keeps the guess).
  - 6-31G, full TDDFT: the same loss (2.0e-2 Eh off; 4.1 s).
  - Cause, as the issue says: the guess has 10 vectors (8 gaps and their degenerate partners) and real_eig keeps
    nroots Ritz vectors after the first iteration (`omega[:space_inc]`); the pair starts above them.
  - The issue's second suggestion (follow at least the guess's vectors: `space_inc = max(nroots, len(x0))` in
    eigh and real_eig when MAX_SPACE_INC is None) finds all 8: def2-SVP TDA 6 calls, 60 vectors, 8.2 s; full
    TDDFT 7 calls, 60 vectors, 8.3 s; block 20: TDA 100 vectors, 13.0 s, full TDDFT 109 vectors, 14.0 s. 6-31G:
    all 8 to 1.9e-8, 3.6 s. No cost where the guess has nstates vectors (no degeneracy at its edge). Not a cure
    for every case: a root whose excitations have no weight in the space never enters, at any block size.
  - GPU TD tests with the fix of D, the guess followed, the test changes above and a benzene 6-31G test
    (test_tdrks.py::test_tddft_degenerate_guess, fails without the guess followed): 80 passed (`-m "not slow"`,
    the files listed above); the five slow VV10 gradient tests pass.

## E. (PySCF, for completeness) the same test in pyscf/tdscf/_lr_eig.py

- eigh (`xt_norm[k]**2 > lindep`), eig (`xt_norm > max(lindep**.5, tol_residual)`) and real_eig
  (VW_Gram_Schmidt_fill_holder) test unnormalized corrections, as in D.
- pyscf/pyscf#3315 (merged 2026-07-15) restarts real_eig "after residual directions became linearly dependent";
  the cause in D is still there, and eigh has no such restart.
- PySCF keeps `MAX_SPACE_INC = 20`. Block = nstates there would need three more things besides the fix of D:
  - the guess followed, as in D (#1105): PySCF's real_eig with None loses benzene's pair the same way
    (def2-SVP, 14 calls, 97 vectors, converged), and its eigh one of the 7.5902 eV TDA pair as well (it cuts
    the guess, below); following max(nroots, len(guess)) finds all 8 (TDA 90 vectors, full TDDFT 120;
    block 20: 120 and 252);
  - GPU4PySCF's first-cycle exception (#731, 2026-05-08: `if icyc != 0:  # keep all the initial guess vectors in
    the first iteration`). PySCF's eigh cuts every block to space_inc, the first too. get_init_guess adds the
    excitations degenerate with its last one, and corrections keep the irreps of their roots, so an irrep cut
    from the first block never enters. N2/6-31G (1.2 A), nstates = 1: in HF the HOMO is 1pi_u, the guess is the
    four pi_u -> pi_g excitations (Au, B1u, B1u, Au in D2h), the cut keeps Au, and the triplet TDA returns
    0.1848240527 (converged) instead of 0.1414732672; UHF the same. test_tdrhf.py and
    test_tduhf.py::test_symmetry_init_guess fail. Without symmetry it found the root (11 calls). Script:
    bench/diag/tda/n2_symmetry_guess.py (stock 2.14: block 20 finds all, None misses the two symmetric triplets;
    with the exception all found, 7 calls).
  - test_tdrks_grad.py::test_tda_singlet_mgga (HF/6-31G, M06-L, TDA 5 states, state 3, reference to 6 places,
    TD at the default conv_tol 1e-5): block 20 gives 2.2e-7 off the reference, block = nstates 7.6e-7 (the test
    allows 5e-7), the same excitation energy to 1e-10; with td.conv_tol = 1e-9 every solver variant is within 3e-8.
    The test measures the path of a loose convergence.

## F. (PySCF) TDA/TDDFT on an SGX SCF stops with an AssertionError (a K output not C-contiguous)

- PySCF 2.14.0 (node1): formaldehyde, def2-SVP, `sgx.sgx_fit(dft.RKS(mol, xc='b3lyp'))` with `with_df.dfj = True`,
  SCF converged, then `mf.TDA()` with 5 states: AssertionError `assert (c.flags.c_contiguous)` in
  lib/numpy_helper.py `_dgemm`, from tdscf/rhf.py vind -> scf/_response_functions.py vind -> sgx/sgx.py get_jk ->
  sgx/sgx_jk.py get_jk_favorj (line 1231) -> `_sgxdot_ao_gv` (line 145) -> `lib.dot(ao.conj().T, gv[i].T,
  c=vv[i], beta=1.0)`. Script: bench/diag/tda/sgx_td_layout.py.
- Cause: `vk = numpy.zeros_like(dms)` copies the memory layout of the density matrices, and the RKS TDA/TDDFT
  response passes a stack that is not C-contiguous (built by lib.einsum); `_sgxdot_ao_gv` then writes vk[i]
  through lib.dot(c=...), which requires C order. Master (307b0c86b, 2026-11-30) has the same allocations
  (sgx_jk.py lines 978, 1057, 1190; it differs from 2.14 in two unrelated assertions).
- Which stacks (bench/diag/tda/sgx_td_layout.py): on PySCF 2.14 the RKS TDA and the RKS TDDFT both stop at their
  first K call (5 matrices, not C-contiguous); the UKS TDA and TDDFT run (their stacks are C-contiguous). In the
  fork the RKS TDA passed non-C-contiguous stacks of 5 matrices, the RKS TDDFT of 3-5.
- The fork also asserted C order in its density screening (`_check_arr` from `_make_shl_mat`); its fix:
  `dms = numpy.ascontiguousarray(dms.reshape(-1,nao,nao))` on entry to get_k_only and get_jk_favorj; test
  sgx/test/test_sgx_jk.py::test_get_k_only_transposed_dms (5 dms through a transposed view, hermi 0 and 1, both
  routes, against the C-ordered copy to 1e-13).
- No upstream issue found (searched 2026-12-13: "sgx c_contiguous", "sgx tddft", "sgx TDA",
  "AssertionError c.flags.c_contiguous").

## G. (PySCF, unrelated to the above) symmetry-adapted full TDDFT/TDHF on an unstable reference stops with an IndexError

- PySCF 2.14.0 (node1) and the fork: N2/6-31G at 1.2 Angstrom, `symmetry=True`, RHF, `td = mf.TDHF();
  td.singlet = False; td.kernel(nstates=1)` (also nstates 3, 8): IndexError "index 3 is out of bounds for axis 0
  with size 3" in tdscf/_lr_eig.py real_eig, `v_ir = np.hstack(v_ir)[idx]`.
- The triplet RPA matrix has an imaginary root (0.143678i; RHF -> UHF instability); the singlets (no complex
  roots) and the triplets at 1.098 Angstrom (no complex roots) run. Without symmetry the solver skips the imaginary
  root and returns 0.0920802013 (the lowest real root of the full matrix).
- Cause: TDDFT_subspace_eigen_solver returns only the roots with omega^2 > 0; the symmetry branch of real_eig
  writes `omega[i0:i1] = _w` with i1 = i0 + idx.size (a single root broadcasts into the slice) and appends
  `[ir] * _w.size` labels, so the labels come out shorter than omega and the argsort indexes past them.
- Script: bench/diag/tda/rpa_symmetry_instability.py.
- No upstream issue or PR found (searched 2026-12-13: "real_eig IndexError", "v_ir IndexError", "TDHF symmetry
  IndexError", "TDDFT symmetry out of bounds", "TDDFT_subspace_eigen_solver", "TDHF symmetry"; the search finds
  #3315 for "real_eig").

## H. (Both) With nstates = 1 the guess is one gap, and the root returned as converged can be S2

- The guess: PySCF `TDA.get_init_guess`, GPU4PySCF `TDA.init_guess` take the nstates lowest orbital-energy gaps
  and those within deg_eia_thresh of the last. For nstates = 1: one unit vector, HOMO -> LUMO. The solvers then
  expand the trial space from it; corrections keep the irrep of their Ritz vector (up to noise), so a lowest
  root in another irrep is reached only through noise, at any block size.
- Caffeine, geometry with an exact mirror plane (z = 0: the rings and one H of each methyl), wB97M-V, TDA,
  nstates = 1. Script: bench/diag/tda/caffeine_s1.py (labels each root by its mirror parity, from the MOs').
  - GPU4PySCF (the fork, node1), def2-SVP: HOMO -8.691 eV (A''), HOMO-1 -9.476 (A'), LUMO 0.905 (A''). The six
    lowest roots (block 20 from six gaps): 4.9616 A'' (S1), 5.3559 A', 6.0159 A', 6.1335 A'', 6.2149 A'',
    6.5658 A''. From the one-gap guess (A'): block 20 returns 5.3559 eV, converged (11 calls, 132 vectors);
    block = nstates (GPU4PySCF's default since #704) returns 5.3559 eV, converged (16 calls, 16 vectors). From
    the five lowest gaps (two A''): S1 at both (block = nstates following the guess: 11 calls, 55 vectors;
    block 20: 9 calls, 140 vectors). The GPU solver before the fork's changes (v1.9.0's _lr_eig.py, the same file: no dependence fix,
    no guess tracking) gives the same: 5.3559 eV from one gap at block = nstates (16 calls, 16 vectors) and
    at block 20 (11 calls, 132 vectors), both converged.
  - PySCF (the fork, laptop, 6 threads), def2-TZVPD: block 20 returned S1 (4.9989 eV; 14 calls, 212 vectors,
    1900 s); block = nstates returned 5.1709 eV (S2), converged (17 calls, 17 vectors, 879 s).
  - Small molecules, stock PySCF 2.14 (node1; bench/diag/tda/guess_irrep_scan.py; uracil with a regular-hexagon
    ring, all atoms in one plane). From the one-gap guess, at PySCF's default block 20 and at block = nstates
    alike, the root returned is S2: uracil B3LYP/6-31G 5.2885 eV (A') for S1 4.1948 (A''); uracil HF/6-31G 6.3450
    (A') for 5.8087 (A''); caffeine B3LYP/6-31G 4.7553 (A') for 4.1790 (A''); all converged. Uracil
    B3LYP/STO-3G finds S1 (its HOMO is the n orbital, so HOMO -> LUMO is A'' there). From three or five gaps
    every case finds S1.
  - The smallest reproducer: uracil HF/6-31G (80 functions, under a second): `mf.TDA().kernel(nstates=1)` gives
    0.2331743924 Eh, the full matrix's second root; the lowest is 0.2134660036 (TDHF: 0.2200413646 for
    0.2076312548). Geometry in the fork's tdscf/test/test_tdrhf.py::test_min_guess.
- What the fork did: `td.min_guess = 5` (TDBase): the kernels' own guess holds at least 5 gaps, and the solvers
  follow the whole guess (D). caffeine/def2-TZVPD, one state (the fork, laptop): S1 in 12 calls, 72 vectors,
  1217 s, against 1900 s for block 20 and 879 s for the one-gap run that returned S2. GPU4PySCF (the fork) at
  def2-SVP from the kernel's own guess: S1 in 11 calls, 55 vectors, 96.9 s; GPU TD tests 80 passed.
- Related: GPU4PySCF's `_krylov_tools` (TDDFT-ris) starts from `min(n_states + extra_init, 2*n_states)` vectors.
  In pyscf/pyscf#2037 (closed, convergence of a large molecule) a reply notes that the default guess is the
  single excitation of the lowest orbital-energy difference and suggests noise in x0.
- Searched 2026-12-13 (pyscf/pyscf and pyscf/gpu4pyscf issues: "init guess lowest state", "missed lowest root
  TDDFT", "nstates=1 wrong state", "TDA wrong root", "lowest excited state missing", "TDDFT guess", "lowest state",
  "missing root", ...): no report of this; #1105 (benzene's E1u pair, D) is the closest.

## I. (PySCF) pbc/tdscf/test/test_uks.py::DiamondPBE0::test_tdhf asserts the roots of a missed lowest state

- The test (since pyscf/pyscf#2382): "# nstates=6 is required to derive the lowest state", then
  `ref = [4.6851639, 4.79043398, 4.79043398]`, `self.kernel('TDDFT', ref[1:3])` with nstates = 5, and
  `abs(td.e[:2] - eref[1:3])` against the full matrix: it asserts that the first two roots returned are the
  full matrix's second and third.
- PySCF 2.14.0 (node1; bench/diag/tda/pbc_diamond_tdhf.py, the test's setup): roots 4.790434, 4.790434,
  4.7904341, 8.7413469, 8.7413469 eV, converged; the full matrix (the test's `diagonalize`) 4.6853472,
  4.790434 (x3), 8.7413469 (x2). The guess for 5 states has 6 vectors.
- The fork: block = nstates following 5 Ritz vectors: 4.790434 (x3), 8.7988608 (x2); following the guess's 6
  vectors: 4.68534716, 4.79043397 (x2), 4.79043415, 8.79886078: the lowest found, the 8.7413 pair still missed
  (the test checks two roots). The fork's test now asserts the two lowest roots of the full matrix.
- The test's ref[0], 4.6851639, is 1.8e-4 eV off the full matrix's 4.68534716.
- No issue on it found (the searches of H).
