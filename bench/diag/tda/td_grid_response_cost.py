"""The cost of the grid response of TDA gradients (td_grad.grid_response): one excited-state gradient without
and with it, and the size of the response, on the CPU (PySCF) or the GPU (GPU4PySCF).

    bench/diag/wb97mv/run.sh 6 12000 bench/diag/tda/td_grid_response_cost.py [--xc wb97m-v] [--basis def2-svp]
    python td_grid_response_cost.py --gpu ...      (node1, after source scripts/node1-gpu-env.sh perf)

Caffeine, the SCF and the TDA (3 states) at the default grids of the functional, the gradient of state 1.
--uks: its cation (UKS)
--cphf-max-cycle N: the Z-vector's cycles at most (100; the CPU's default, 20, stopped caffeine's: "Krylov solver
  failed to converge"); the CPU's Krylov cycles are counted and printed
--parts: after the SCF, time the two parts of the response alone (_grid_response, the semilocal one, and
  _vv10_grid_response), with stand-ins for the difference and transition density matrices (1e-2 of the ground
  state's: their cost does not depend on the values); no TDA, no gradients. The VV10 part is timed as a gradient
  runs it: with the ground-state record and the response (f_t and S) of its fixed-grid VV10 terms (stand-ins of
  the size of the points) given. Then the pair kernels alone: the pair motion and the f_t kernel of one density
  (with S; a gradient runs it twice, in its fixed-grid VV10 terms), each pair once, and for comparison the kernels
  they replaced (2026-12-14), the pair motion of the Hessians' kernel and the f_t kernel of several densities
--nlcgrids 50,194: the VV10 grids (default: the functional's, as large as the main grids)
"""
import argparse
import os
import sys
import time
import numpy as np
from pyscf import gto, lib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from molecules import CAFFEINE  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--gpu', action='store_true')
p.add_argument('--xc', default='wb97m-v')
p.add_argument('--basis', default='def2-svp')
p.add_argument('--uks', action='store_true')
p.add_argument('--cphf-max-cycle', type=int, default=100)
p.add_argument('--parts', action='store_true')
p.add_argument('--nlcgrids', default=None)
args = p.parse_args()

if args.gpu:
    import gpu4pyscf
    from gpu4pyscf import dft
    print('gpu4pyscf from', gpu4pyscf.__file__, flush=True)
else:
    import pyscf
    from pyscf import dft
    print('pyscf from', pyscf.__file__, 'threads', lib.num_threads(), flush=True)
    # the cycles of the Krylov solver of the Z-vector (cphf.solve calls lib.krylov)
    KRYLOV_CYCLES = []
    _krylov = lib.krylov
    def _counted_krylov(aop, b, *a, **kw):
        n = [0]
        def aop_counted(x):
            n[0] += 1
            return aop(x)
        try:
            return _krylov(aop_counted, b, *a, **kw)
        finally:
            KRYLOV_CYCLES.append(n[0])
    lib.krylov = _counted_krylov

mol = gto.M(atom=CAFFEINE, basis=args.basis, charge=1 if args.uks else 0, spin=1 if args.uks else 0,
            verbose=4, output='/dev/null')
mf = (dft.UKS if args.uks else dft.RKS)(mol, xc=args.xc)
mf.conv_tol = 1e-10
if args.nlcgrids:
    mf.nlcgrids.atom_grid = tuple(int(n) for n in args.nlcgrids.split(','))
t0 = time.perf_counter()
mf.kernel()
t1 = time.perf_counter()
if args.parts:
    if args.gpu:
        from gpu4pyscf.grad import tdrks as tdrks_grad
    else:
        from pyscf.grad import tdrks as tdrks_grad
    tdg = mf.TDA().nuc_grad_method()
    mem = () if args.gpu else (tdg.max_memory,)
    dm0 = mf.make_rdm1()
    if args.uks:
        dm0 = (dm0[0], dm0[1])
        dmP = dmT = (dm0[0] * .01, dm0[1] * .01)
        dmP_total = dmP[0] + dmP[1]
        singlet = None
    else:
        dmP = dmT = dmP_total = dm0 * .01
        singlet = True
    print(f'caffeine{"+" if args.uks else ""} {args.xc}/{args.basis}: nao {mol.nao}, grids '
          f'{mf.grids.weights.size}, nlcgrids {mf.nlcgrids.weights.size if mf.do_nlc() else 0}; SCF {t1-t0:.0f} s',
          flush=True)
    if args.gpu:
        import cupy
        sync = cupy.cuda.get_current_stream().synchronize
    else:
        def sync():
            pass
    if mf.do_nlc():
        # the ground-state record of the VV10 response, built here as a gradient's fixed-grid VV10 terms build it
        # (PySCF keeps it on the grid, GPU4PySCF in the list kept), and stand-ins for the response f_t of those terms
        sync()
        t0 = time.perf_counter()
        if args.gpu:
            from gpu4pyscf.hessian.rks import get_nlc_response_ground_state
            kept = []
            gs = get_nlc_response_ground_state(mf, mol, mf.mo_coeff, mf.mo_occ, kept)
            n_nlc = gs.rho_i.size
            f_t = (cupy.zeros(n_nlc), cupy.zeros(n_nlc), cupy.zeros(n_nlc))
            vv_args = (kept, f_t)
        else:
            from pyscf.hessian import rks as rks_hess
            dm_total = dm0[0] + dm0[1] if args.uks else dm0
            vv = rks_hess._vv10_hess_data(mf, mol, dm_total, tdg.max_memory)
            n_nlc = vv.ngrids
            f_t = (np.zeros(n_nlc), np.zeros(n_nlc), np.zeros(n_nlc))
            vv_args = (tdg.max_memory, f_t)
        sync()
        print(f'  the ground-state record of the VV10 response: {time.perf_counter() - t0:.1f} s, {n_nlc} points',
              flush=True)
    for rep in range(2):  # the first call of each part on the GPU includes its warm-up
        sync()
        t0 = time.perf_counter()
        tdrks_grad._grid_response(tdg, dm0, dmP, dmT, singlet, *mem)
        sync()
        t1 = time.perf_counter()
        line = f'  call {rep + 1}: semilocal part {t1 - t0:.1f} s'
        if mf.do_nlc():
            tdrks_grad._vv10_grid_response(tdg, dmP_total, *vv_args)
            sync()
            line += f', VV10 part {time.perf_counter() - t1:.1f} s'
        print(line, flush=True)
    if mf.do_nlc():
        # the pair kernels: the pair motion (of the VV10 part) and the f_t kernel of one density (with S; a
        # gradient runs it in its fixed-grid VV10 terms), each pair once; then the kernels they replaced. The GPU's
        # kernels run asynchronously: the stream is synchronized before each reading of the clock.
        if args.gpu:
            rho, natm = gs.rho_i, mol.natm
            own = mf.nlcgrids.atm_idx[gs.rho_nonzero_mask]
            rw = gs.grids_weights * rho
            dk, dw = gs.dkappa_drho_i * rho * .01, gs.domega_drho_i * rho * .01
            kernels = (
                ('the pair motion', lambda: tdrks_grad._vv10_pair_motion(gs, own, natm, rho * 0 + .51, dk, dw)),
                ('the f_t kernel of one density, with S',
                 lambda: tdrks_grad._vv10_f_t_one(gs, rho * .01, rho * 0 + 1e-3)),
                ('before: the pair motion of the Hessians\' kernel',
                 lambda: tdrks_grad._vv10_pair_motion_hessian_kernel(gs, own, (rw * .51, rw * dk, rw * dw), natm)),
                ('before: the f_t kernel of several densities (here one)',
                 lambda: tdrks_grad._vv10_f_t(gs, rho * .01, rho * 0 + 1e-3)))
        else:
            rho, natm = vv.rho, mol.natm
            dk, dw = vv.dkappa_drho * rho * .01, vv.domega_drho * rho * .01
            kernels = (
                ('the pair motion', lambda: vv.pair_motion(natm, rho * 0 + .51, dk, dw)),
                ('the f_t kernel of one density, with S', lambda: vv.f_t_one(rho * .01, rho * 0 + 1e-3)),
                ('before: the pair motion of the Hessians\' kernel (E, U, W [natm*3,ngrids])',
                 lambda: vv.grid_response_pair(natm)),
                ('before: the f_t kernel of several densities (here one)',
                 lambda: vv.f_t((rho * .01)[None], (rho * 0 + 1e-3)[None])))
        res = []
        for label, run in kernels:
            sync()
            t0 = time.perf_counter()
            res.append(run())
            sync()
            print(f'  {label}: {time.perf_counter() - t0:.1f} s', flush=True)
        # the new kernels against the old (the Hessians' kernel gives E, U, W on the CPU: contracted here)
        if args.gpu:
            pm_ref = res[2]
        else:
            E, U, W = res[2]
            w_rho = vv.weights * rho
            pm_ref = (E.dot(w_rho * .51) + U.dot(w_rho * dk) + W.dot(w_rho * dw)).reshape(natm, 3)
            E = U = W = None
        pm_err = float(abs(res[0] - pm_ref).max() / abs(pm_ref).max())
        ft_err = max(float(abs(x - r[0]).max() / abs(r).max()) for x, r in zip(res[1][:2], res[3]))
        print(f'  max differences over the largest values: the pair motion {pm_err:.1e}, f_t {ft_err:.1e}',
              flush=True)
    sys.exit()
td = mf.TDA()
td.nstates = 3
td.kernel()
t2 = time.perf_counter()
print(f'caffeine{"+" if args.uks else ""} {args.xc}/{args.basis}: nao {mol.nao}, grids {mf.grids.weights.size}, '
      f'nlcgrids {mf.nlcgrids.weights.size if mf.do_nlc() else 0}; SCF {t1-t0:.0f} s, TDA {t2-t1:.0f} s, '
      f'omega {td.e[0]:.8f}', flush=True)
g = {}
for gr in (False, True):
    tdg = td.nuc_grad_method()
    tdg.grid_response = gr
    tdg.cphf_max_cycle = args.cphf_max_cycle
    t0 = time.perf_counter()
    g[gr] = np.asarray(tdg.kernel(state=1))
    cycles = '' if args.gpu else f'; Krylov cycles of the Z-vector {KRYLOV_CYCLES[-1]}'
    print(f'  gradient, grid_response {gr}: {time.perf_counter()-t0:.1f} s; '
          f'sum over the atoms {np.abs(g[gr].sum(axis=0)).max():.2e}{cycles}', flush=True)
dg = g[True] - g[False]
print(f'  grid response: max {np.abs(dg).max():.2e}, rms {np.sqrt((dg**2).mean()):.2e} Eh/Bohr', flush=True)
