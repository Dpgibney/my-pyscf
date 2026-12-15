'''PySCF: VXC_vv10nlc_hessian_eval_f_t (_VV10HessData.f_t: each pair once, the pair kernels in dgemm)
1. against f_t_one of each density (the three sums per point, each pair once), and against the kernel it replaced
   (over the ordered pairs) where the library has it (the temporary export VXC_vv10nlc_hessian_eval_f_t_ordered of
   the development library); water and caffeine wB97M-V, small VV10 grids (point counts not multiples of 128),
   the density of the initial guess, random trial densities;
2. the same sums for any number of threads: 33 densities at 1, 2, 3 threads bitwise equal to those at 6;
3. its progress lines, forced with PROGRESS_AFTER = 0, caffeine def2-SVP at the default VV10 grid, 24 densities.

    bench/diag/wb97mv/run.sh 6 6000 cpu_f_t_check.py
'''
import sys, time, ctypes
import numpy as np
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
from molecules import CAFFEINE, WATER

libdft = rks_hess.libdft
ordered = getattr(libdft, 'VXC_vv10nlc_hessian_eval_f_t_ordered', None)


def f_t_ordered(vv, rho_t, gamma_t):
    nt = rho_t.shape[0]
    fr, fg = np.empty((nt, vv.ngrids)), np.empty((nt, vv.ngrids))
    a = (vv.coords, vv.weights, vv.rho, vv.omega, vv.kappa, vv.U, vv.W, vv.A, vv.B, vv.C,
         vv.domega_drho, vv.domega_dgamma, vv.dkappa_drho, vv.d2omega_drho2, vv.d2omega_dgamma2,
         vv.d2omega_drho_dgamma, vv.d2kappa_drho2, np.ascontiguousarray(rho_t), np.ascontiguousarray(gamma_t))
    ordered(fr.ctypes.data_as(ctypes.c_void_p), fg.ctypes.data_as(ctypes.c_void_p),
            *[x.ctypes.data_as(ctypes.c_void_p) for x in a], ctypes.c_int(vv.ngrids), ctypes.c_int(nt))
    return fr, fg


def rel(x, y):
    return float(abs(x - y).max() / abs(y).max())


nthreads = lib.num_threads()
print(f'{nthreads} threads; the kernel over the ordered pairs in the library: {ordered is not None}', flush=True)
for name, atom, basis, grid in (('water', WATER, '6-31g', (14, 50)), ('water', WATER, '6-31g', (26, 110)),
                                ('caffeine', CAFFEINE, 'def2-svp', (14, 50))):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = dft.RKS(mol, xc='wb97m-v')
    mf.nlcgrids.atom_grid = grid
    vv = rks_hess._vv10_hess_data(mf, mol, mf.get_init_guess(), 4000)
    rng = np.random.default_rng(3)
    gamma = (vv.nabla_rho**2).sum(axis=0)
    print(f'{name} {grid}: {vv.ngrids} points ({vv.ngrids % 128} in the last block of 128)', flush=True)
    for nt in (2, 5, 33):
        rho_t = vv.rho * rng.standard_normal((nt, vv.ngrids))
        gamma_t = gamma * rng.standard_normal((nt, vv.ngrids))
        f = vv.f_t(rho_t, gamma_t)
        one = [np.array(x) for x in zip(*[vv.f_t_one(rho_t[k], gamma_t[k])[:2] for k in range(nt)])]
        line = (f'  {nt:2d} densities: against f_t_one f_rho_t {rel(f[0], one[0]):.1e}, f_gamma_t '
                f'{rel(f[1], one[1]):.1e}')
        if ordered is not None:
            ref = f_t_ordered(vv, rho_t, gamma_t)
            line += f'; against the ordered pairs {rel(f[0], ref[0]):.1e}, {rel(f[1], ref[1]):.1e}'
        print(line, flush=True)
        if nt == 33:
            same = []
            for n in (1, 2, 3):
                with lib.with_omp_threads(n):
                    g = vv.f_t(rho_t, gamma_t)
                same.append(all(np.array_equal(x, y) for x, y in zip(g, f)))
            print(f'  33 densities at 1, 2, 3 threads bitwise equal to those at {nthreads}: {same}', flush=True)

mol = gto.M(atom=CAFFEINE, basis='def2-svp', verbose=0)
mf = dft.RKS(mol, xc='wb97m-v')
mf.stdout = sys.stdout
mf.verbose = 4
mf.nlcgrids.build()
vv = rks_hess._vv10_hess_data(mf, mol, mf.get_init_guess(), 6000)
rng = np.random.default_rng(5)
rho_t = vv.rho * rng.standard_normal((24, vv.ngrids))
gamma_t = (vv.nabla_rho**2).sum(axis=0) * rng.standard_normal((24, vv.ngrids))
lib.logger.PROGRESS_AFTER = 0.
t0 = time.perf_counter()
vv.f_t(rho_t, gamma_t)
print(f'f_t of 24 densities at the default VV10 grid: {vv.ngrids} points, {time.perf_counter() - t0:.1f} s', flush=True)
