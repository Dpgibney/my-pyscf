"""The cost of the Hessians' VV10 kernel of several trial densities (_VV10HessData.f_t), which the energy's second
derivative, the Fock matrix derivative and every CPHF response call: the time of a call against the number of
densities, and its fixed part (the pairs) and the part per density from a straight-line fit (over two densities
and more: one density goes to the kernel of one density).

    bench/diag/wb97mv/run.sh 6 8000 bench/diag/vv10_f_t_cost.py [--nlcgrids 50,194] [--nt 1,6,24,72]
        [--compare-lib PATH] [--reps 1]

Caffeine, wB97M-V/def2-SVP, the ground-state data of the initial guess (the kernel's cost does not depend on the
density's values, and the points kept are those of a converged density within a few percent), random trial
densities of the size of rho and gamma.
--nlcgrids 50,194 (the default) or default: the VV10 grids
--nt: the numbers of densities
--compare-lib PATH: also the f_t kernel of another build of libdft (VXC_vv10nlc_hessian_eval_f_t of PATH, e.g.
  the library of tag perf-2026-12-14c, whose kernel goes over the ordered pairs), on the same densities in the same
  run, the two in turn, and the largest difference of the results over their largest value
--reps N: each time the least of N calls (with --compare-lib, the order of the two kernels alternating)
"""
import argparse
import ctypes
import time
import numpy as np
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
from molecules import CAFFEINE

p = argparse.ArgumentParser()
p.add_argument('--xc', default='wb97m-v')
p.add_argument('--basis', default='def2-svp')
p.add_argument('--nlcgrids', default='50,194')
p.add_argument('--nt', default='1,6,24,72')
p.add_argument('--compare-lib')
p.add_argument('--reps', type=int, default=1)
args = p.parse_args()
other = ctypes.CDLL(args.compare_lib) if args.compare_lib else None


def f_t_other(vv, rho_t, gamma_t):
    '''_VV10HessData.f_t through VXC_vv10nlc_hessian_eval_f_t of the library of --compare-lib'''
    ntrial = rho_t.shape[0]
    f_rho_t = np.empty((ntrial, vv.ngrids))
    f_gamma_t = np.empty((ntrial, vv.ngrids))
    a = (vv.coords, vv.weights, vv.rho, vv.omega, vv.kappa, vv.U, vv.W, vv.A, vv.B, vv.C,
         vv.domega_drho, vv.domega_dgamma, vv.dkappa_drho, vv.d2omega_drho2, vv.d2omega_dgamma2,
         vv.d2omega_drho_dgamma, vv.d2kappa_drho2, np.ascontiguousarray(rho_t), np.ascontiguousarray(gamma_t))
    other.VXC_vv10nlc_hessian_eval_f_t(
        f_rho_t.ctypes.data_as(ctypes.c_void_p), f_gamma_t.ctypes.data_as(ctypes.c_void_p),
        *[x.ctypes.data_as(ctypes.c_void_p) for x in a], ctypes.c_int(vv.ngrids), ctypes.c_int(ntrial),
        # double precision in a library that has the single-precision switch (2026-12-21 on); older ones ignore it
        ctypes.c_int(0))
    return f_rho_t, f_gamma_t


def timed(fn, *a):
    t0 = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t0


print('threads', lib.num_threads(), flush=True)
mol = gto.M(atom=CAFFEINE, basis=args.basis, verbose=0)
mf = dft.RKS(mol, xc=args.xc)
if args.nlcgrids != 'default':
    mf.nlcgrids.atom_grid = tuple(int(x) for x in args.nlcgrids.split(','))
t0 = time.perf_counter()
vv = rks_hess._vv10_hess_data(mf, mol, mf.get_init_guess(), mf.max_memory)
print(f'VV10 grid {mf.nlcgrids.atom_grid}: {vv.ngrids_full} points, {vv.ngrids} kept; '
      f'ground-state data {time.perf_counter() - t0:.1f} s', flush=True)

rng = np.random.default_rng(1)
gamma = (vv.nabla_rho**2).sum(axis=0)
rows = []
rows_other = []
for nt in [int(x) for x in args.nt.split(',')]:
    rho_t = vv.rho * rng.standard_normal((nt, vv.ngrids))
    gamma_t = gamma * rng.standard_normal((nt, vv.ngrids))
    dt = dt0 = np.inf
    for rep in range(args.reps):
        if other is not None and rep % 2 == 1:
            ref, t = timed(f_t_other, vv, rho_t, gamma_t)
            dt0 = min(dt0, t)
        f, t = timed(vv.f_t, rho_t, gamma_t)
        dt = min(dt, t)
        if other is not None and rep % 2 == 0:
            ref, t = timed(f_t_other, vv, rho_t, gamma_t)
            dt0 = min(dt0, t)
    rows.append((nt, dt))
    line = f'{nt:4d} densities: {dt:8.2f} s, {dt / nt:7.3f} s per density'
    if other is not None:
        rows_other.append((nt, dt0))
        diff = [float(abs(x - y).max() / abs(y).max()) for x, y in zip(f, ref)]
        line += (f'; the other library {dt0:8.2f} s ({dt0 / dt:.2f}x); differences f_rho_t {diff[0]:.1e}, '
                 f'f_gamma_t {diff[1]:.1e}')
    print(line, flush=True)

for label, r in (('this library', rows), ('the other library', rows_other)):
    r = [x for x in r if x[0] > 1]
    if len(r) > 1:
        n, t = np.array(r).T
        slope, fixed = np.polyfit(n, t, 1)
        print(f'fit over two densities and more, {label}: {fixed:.2f} s + {slope:.3f} s per density; the fixed '
              f'part equals {fixed / slope:.1f} densities', flush=True)
