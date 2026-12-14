"""Excited-state gradients of a VV10 functional (exclude_nlc = True, the default) against central finite
differences of E_gs + omega, and the ground-state gradient against FD of E_gs, on the CPU (PySCF) or
the GPU (GPU4PySCF).

    bench/diag/wb97mv/run.sh 6 8000 bench/diag/tda/td_grad_fd.py [--xc wb97m-v] [--basis def2-svp] CASE ...
    python td_grad_fd.py --gpu CASE ...      (node1, after source scripts/node1-gpu-env.sh perf)

CASE: rks-tda, rks-tda-triplet, rks-rpa, uks-tda, uks-rpa (formaldehyde; its cation for UKS); state 1 of 3,
grids (99,590) and VV10 (50,194), step 1e-3 Bohr on four coordinates.
--nonlc: the control, the same functional without its VV10 part (mf.nlc = False)
--mol water: water (its cation for UKS) at the geometry of the GPU4PySCF TD gradient tests, three coordinates
--to-gpu: build the SCF object on the CPU and convert it (mf.to_gpu()), as those tests do
--grids R,A: the radial and angular points of the XC grid (99,590)
--fixed-grid: the differences on the grids of the reference geometry, kept as they are; the gradients have no
  grid response, so they are the derivatives of that energy, and these differences test them alone
--grid-response: the gradients with the response of the grids (td_grad.grid_response, and grid_response of the
  ground-state gradients), against the differences on moving grids (the default)
--small-rho-cutoff X: mf.small_rho_cutoff (0: no pruning of the grids, whose points then do not change between
  the geometries of the differences)
--nlcgrids R,A: the VV10 grid (50,194); --all-coords: every coordinate; --states N: td.nstates (3);
--td-conv-tol X: td.conv_tol (1e-6); --cphf-conv-tol X: the Z-vector's tolerance (with 200 cycles at most)
"""
import argparse
import time
import numpy as np
from pyscf import gto

p = argparse.ArgumentParser()
p.add_argument('cases', nargs='+')
p.add_argument('--gpu', action='store_true')
p.add_argument('--xc', default='wb97m-v')
p.add_argument('--basis', default='def2-svp')
p.add_argument('--nonlc', action='store_true')
p.add_argument('--step', type=float, default=1e-3)
p.add_argument('--mol', default='formaldehyde', choices=('formaldehyde', 'water'))
p.add_argument('--to-gpu', action='store_true')
p.add_argument('--grids', default='99,590')
p.add_argument('--fixed-grid', action='store_true')
p.add_argument('--grid-response', action='store_true')
p.add_argument('--small-rho-cutoff', type=float, default=None)
p.add_argument('--nlcgrids', default='50,194')
p.add_argument('--all-coords', action='store_true')
p.add_argument('--states', type=int, default=3)
p.add_argument('--td-conv-tol', type=float, default=1e-6)
p.add_argument('--cphf-conv-tol', type=float, default=None)
args = p.parse_args()

if args.gpu:
    import gpu4pyscf
    from gpu4pyscf import dft
    print('gpu4pyscf from', gpu4pyscf.__file__, flush=True)
else:
    import pyscf
    from pyscf import dft
    print('pyscf from', pyscf.__file__, flush=True)

if args.mol == 'water':
    atom = [['O', (0, 0, 0)], ['H', (0, -0.757, 0.587)], ['H', (0, 0.757, 0.587)]]
    COORDS = [(0, 2), (1, 1), (1, 2)]
else:
    atom = [['C', (0, 0, 0)], ['O', (0, 0, 1.205)], ['H', (0, 0.943, -0.588)], ['H', (0, -0.943, -0.588)]]
    COORDS = [(1, 2), (0, 2), (2, 1), (2, 2)]
STATE = 1
h = args.step  # Bohr

REF_GRIDS = []

def run(case, coords_bohr):
    uks = case.startswith('uks')
    mol = gto.M(atom=[[a[0], c] for a, c in zip(atom, coords_bohr)], unit='Bohr', basis=args.basis,
                charge=1 if uks else 0, spin=1 if uks else 0, verbose=0)
    if args.to_gpu:
        from pyscf import dft as cpu_dft
        mf = (cpu_dft.UKS if uks else cpu_dft.RKS)(mol, xc=args.xc).to_gpu()
    else:
        mf = (dft.UKS if uks else dft.RKS)(mol, xc=args.xc)
    mf.grids.atom_grid = tuple(int(n) for n in args.grids.split(','))
    mf.nlcgrids.atom_grid = tuple(int(n) for n in args.nlcgrids.split(','))
    if args.small_rho_cutoff is not None:
        mf.small_rho_cutoff = args.small_rho_cutoff
    if REF_GRIDS:
        for g, (c, w) in zip((mf.grids, mf.nlcgrids), REF_GRIDS):
            if c is None:  # no VV10
                continue
            g.coords = c.copy()
            g.weights = w.copy()
            if not args.gpu:
                g.non0tab = g.screen_index = g.make_mask(mol, g.coords)
    mf.conv_tol = 1e-12
    if args.nonlc:
        mf.nlc = False
    mf.kernel()
    assert mf.converged
    td = mf.TDDFT() if case.endswith('rpa') else mf.TDA()
    if case.endswith('triplet'):
        td.singlet = False
    td.nstates = args.states
    td.conv_tol = args.td_conv_tol
    td.kernel()
    assert td.converged[STATE-1]
    return mf, td

mol0 = gto.M(atom=atom, basis=args.basis, verbose=0)
x0 = mol0.atom_coords()
if args.all_coords:
    COORDS = [(ia, ix) for ia in range(mol0.natm) for ix in range(3)]
for case in args.cases:
    t0 = time.perf_counter()
    REF_GRIDS.clear()
    mf, td = run(case, x0)
    if args.fixed_grid:
        REF_GRIDS.extend((g.coords, g.weights) for g in (mf.grids, mf.nlcgrids))
    gs_grad = mf.nuc_grad_method()
    gs_grad.grid_response = args.grid_response
    g_gs = gs_grad.kernel()
    t1 = time.perf_counter()
    tdg = td.nuc_grad_method()
    tdg.grid_response = args.grid_response
    if args.cphf_conv_tol is not None:
        tdg.cphf_conv_tol = args.cphf_conv_tol
        tdg.cphf_max_cycle = 200
    g_ex = tdg.kernel(state=STATE)
    t2 = time.perf_counter()
    print(f'== {case} {args.mol} {args.xc}/{args.basis}', 'VV10 off (mf.nlc = False)' if args.nonlc else '',
          'to_gpu' if args.to_gpu else '', f'grids ({args.grids})', 'fixed' if args.fixed_grid else '',
          'grid_response' if args.grid_response else '', f'small_rho_cutoff {mf.small_rho_cutoff}',
          f'do_nlc {mf.do_nlc()} exclude_nlc {td.exclude_nlc} E_gs {mf.e_tot:.10f} omega {td.e[STATE-1]:.10f}'
          f' (gradient {t2-t1:.1f} s)', flush=True)
    print(f'{"coord":>8s} {"gs analytic":>14s} {"gs FD":>14s} {"diff":>10s} | '
          f'{"exc analytic":>14s} {"exc FD":>14s} {"diff":>10s}', flush=True)
    worst = 0
    for ia, ix in COORDS:
        e = []
        for s in (+1, -1):
            x = x0.copy()
            x[ia, ix] += s * h
            m, t = run(case, x)
            e.append((m.e_tot, m.e_tot + t.e[STATE-1]))
        fd_gs = (e[0][0] - e[1][0]) / (2 * h)
        fd_ex = (e[0][1] - e[1][1]) / (2 * h)
        worst = max(worst, abs(g_ex[ia,ix] - fd_ex))
        lab = f'{mol0.atom_symbol(ia)}{ia}{"xyz"[ix]}'
        print(f'{lab:>8s} {g_gs[ia,ix]:14.8f} {fd_gs:14.8f} {g_gs[ia,ix]-fd_gs:10.2e} | '
              f'{g_ex[ia,ix]:14.8f} {fd_ex:14.8f} {g_ex[ia,ix]-fd_ex:10.2e}', flush=True)
    print(f'   {case}: max |exc analytic - FD| {worst:.2e} ({time.perf_counter()-t0:.0f} s); '
          f'sum over the atoms of the exc gradient {np.abs(g_ex.sum(axis=0)).max():.2e}', flush=True)
