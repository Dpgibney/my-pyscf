'''A/B in one process, the order rotated between repetitions: f_t of nt densities by the kernel over each pair
once (round robin under the static and the dynamic schedule), over the ordered pairs with the pair matrices of
one division (rows), and over the ordered pairs as before (old); f_t_one and the pair motion under both
schedules. Caffeine wB97M-V/def2-SVP, VV10 grid (50,194), the densities of the initial guess. It needs the development
library's temporary exports, removed before the commit: VXC_vv10nlc_hessian_eval_f_t_rows (the kernel over the
ordered pairs with the pair kernels of one division), VXC_vv10nlc_hessian_eval_f_t_ordered (the kernel before)
and VXC_vv10nlc_set_schedule_tmp (omp_set_schedule, with VV10_ROUND_ROBIN's loops at schedule(runtime)).

    bench/diag/wb97mv/run.sh 6 8000 ab_variants.py 8,72 2
'''
import sys, time, ctypes
import numpy as np
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
from molecules import CAFFEINE
NTS = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [8, 72]
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
libdft = rks_hess.libdft
print('threads', lib.num_threads(), flush=True)
mol = gto.M(atom=CAFFEINE, basis='def2-svp', verbose=0)
mf = dft.RKS(mol, xc='wb97m-v')
mf.nlcgrids.atom_grid = (50, 194)
vv = rks_hess._vv10_hess_data(mf, mol, mf.get_init_guess(), mf.max_memory)
print(f'{vv.ngrids} points', flush=True)


def ordered(fn, rho_t, gamma_t):
    nt = rho_t.shape[0]
    fr, fg = np.empty((nt, vv.ngrids)), np.empty((nt, vv.ngrids))
    a = (vv.coords, vv.weights, vv.rho, vv.omega, vv.kappa, vv.U, vv.W, vv.A, vv.B, vv.C,
         vv.domega_drho, vv.domega_dgamma, vv.dkappa_drho, vv.d2omega_drho2, vv.d2omega_dgamma2,
         vv.d2omega_drho_dgamma, vv.d2kappa_drho2, rho_t, gamma_t)
    fn(fr.ctypes.data_as(ctypes.c_void_p), fg.ctypes.data_as(ctypes.c_void_p),
       *[x.ctypes.data_as(ctypes.c_void_p) for x in a], ctypes.c_int(vv.ngrids), ctypes.c_int(nt))
    return fr, fg


def sched(dyn):
    libdft.VXC_vv10nlc_set_schedule_tmp(ctypes.c_int(dyn))


rng = np.random.default_rng(7)
gamma = (vv.nabla_rho**2).sum(axis=0) if hasattr(vv, 'nabla_rho') else np.abs(rng.standard_normal(vv.ngrids))
summary = []
for nt in NTS:
    rt = np.ascontiguousarray(vv.rho * rng.standard_normal((nt, vv.ngrids)))
    gt = np.ascontiguousarray(gamma * rng.standard_normal((nt, vv.ngrids)))
    variants = [
        ('pair once, static', lambda: (sched(0), vv.f_t(rt, gt))[1]),
        ('pair once, dynamic', lambda: (sched(1), vv.f_t(rt, gt))[1]),
        ('rows, one division', lambda: ordered(libdft.VXC_vv10nlc_hessian_eval_f_t_rows, rt, gt)),
        ('old, ordered pairs', lambda: ordered(libdft.VXC_vv10nlc_hessian_eval_f_t_ordered, rt, gt)),
    ]
    times = {v[0]: [] for v in variants}
    ref = None
    for rep in range(REPS):
        order = variants[rep % len(variants):] + variants[:rep % len(variants)]
        for name, fn in order:
            t0 = time.perf_counter()
            fr, fg = fn()
            dt = time.perf_counter() - t0
            times[name].append(dt)
            if ref is None:
                ref = (fr, fg)
                diff = 0.
            else:
                diff = max(abs(fr - ref[0]).max() / abs(ref[0]).max(), abs(fg - ref[1]).max() / abs(ref[1]).max())
            print(f'  nt {nt:3d} rep {rep}: {name:20s} {dt:7.2f} s  (difference {diff:.1e})', flush=True)
    for name in times:
        line = f'nt {nt:3d}: {name:20s} ' + ' '.join(f'{x:6.2f}' for x in times[name]) + f'  min {min(times[name]):6.2f} s'
        summary.append(line)
        print(line, flush=True)
# the TD kernels under both schedules
r1 = vv.rho * rng.standard_normal(vv.ngrids)
g1 = gamma * rng.standard_normal(vv.ngrids)
n = vv.ngrids
al = 1 + 0.1 * rng.standard_normal(n)
dk = vv.dkappa_drho * vv.rho * rng.standard_normal(n)
dw = vv.domega_drho * vv.rho * rng.standard_normal(n)
TD = [("f_t_one", lambda: vv.f_t_one(r1, g1))] + ([("pair motion", lambda: vv.pair_motion(mol.natm, al, dk, dw))] if vv.atm_idx is not None else [])
for label, fn in TD:
    times = {0: [], 1: []}
    outs = {}
    for rep in range(REPS):
        for dyn in ((0, 1) if rep % 2 == 0 else (1, 0)):
            sched(dyn)
            t0 = time.perf_counter()
            out = fn()
            times[dyn].append(time.perf_counter() - t0)
            outs.setdefault(dyn, out)
            print(f'  {label} rep {rep} {"dynamic" if dyn else "static"}: {times[dyn][-1]:.2f} s', flush=True)
    same = all(np.array_equal(a, b) for a, b in zip(np.atleast_1d(outs[0]) if label == 'pair motion' else outs[0],
                                                    np.atleast_1d(outs[1]) if label == 'pair motion' else outs[1]))
    for dyn in (0, 1):
        line = f'{label:12s} {"dynamic" if dyn else "static ":8s} ' + ' '.join(f'{x:6.2f}' for x in times[dyn]) + f'  min {min(times[dyn]):6.2f} s'
        summary.append(line)
        print(line, flush=True)
    summary.append(f'{label}: static and dynamic bitwise equal: {same}')
print('SUMMARY'); print('\n'.join(summary), flush=True)
