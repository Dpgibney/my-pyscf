'''The new VXC_vv10nlc_hessian_eval_f_t (each pair once, dgemm) against the kernel over the ordered pairs and
against f_t_one per density; water and caffeine wB97M-V, small VV10 grids (point counts not multiples of 128);
the results at 1, 2, 3 threads against 6, bitwise. With the development library, which had the kernel before as a
temporary export (VXC_vv10nlc_hessian_eval_f_t_ordered, removed before the commit); cpu_f_t_check.py repeats the
checks on the library committed.

    bench/diag/wb97mv/run.sh 6 4000 dev_f_t_check.py
'''
import ctypes
import numpy as np
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
from molecules import CAFFEINE


def f_t_ordered(vv, rho_t, gamma_t):
    ntrial = rho_t.shape[0]
    f_rho_t = np.empty((ntrial, vv.ngrids))
    f_gamma_t = np.empty((ntrial, vv.ngrids))
    a = (vv.coords, vv.weights, vv.rho, vv.omega, vv.kappa, vv.U, vv.W, vv.A, vv.B, vv.C,
         vv.domega_drho, vv.domega_dgamma, vv.dkappa_drho, vv.d2omega_drho2, vv.d2omega_dgamma2,
         vv.d2omega_drho_dgamma, vv.d2kappa_drho2, np.ascontiguousarray(rho_t), np.ascontiguousarray(gamma_t))
    rks_hess.libdft.VXC_vv10nlc_hessian_eval_f_t_ordered(
        f_rho_t.ctypes.data_as(ctypes.c_void_p), f_gamma_t.ctypes.data_as(ctypes.c_void_p),
        *[x.ctypes.data_as(ctypes.c_void_p) for x in a], ctypes.c_int(vv.ngrids), ctypes.c_int(ntrial))
    return f_rho_t, f_gamma_t


def rel(x, y):
    return float(abs(x - y).max() / abs(y).max())


for name, atom, basis, grid in (('water', 'O 0 0 0.1; H 0 .76 -.5; H 0 -.76 -.5', '6-31g', (14, 50)),
                                ('water', 'O 0 0 0.1; H 0 .76 -.5; H 0 -.76 -.5', '6-31g', (26, 110)),
                                ('caffeine', CAFFEINE, 'def2-svp', (14, 50))):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = dft.RKS(mol, xc='wb97m-v')
    mf.nlcgrids.atom_grid = grid
    vv = rks_hess._vv10_hess_data(mf, mol, mf.get_init_guess(), 4000)
    rng = np.random.default_rng(3)
    gamma = (vv.nabla_rho**2).sum(axis=0)
    print(f'{name} {grid}: {vv.ngrids} points ({vv.ngrids % 128} in the last block)', flush=True)
    for nt in (1, 2, 5, 33):
        rho_t = vv.rho * rng.standard_normal((nt, vv.ngrids))
        gamma_t = gamma * rng.standard_normal((nt, vv.ngrids))
        f = vv.f_t(rho_t, gamma_t)
        ref = f_t_ordered(vv, rho_t, gamma_t)
        one = [np.array(x) for x in zip(*[vv.f_t_one(rho_t[k], gamma_t[k])[:2] for k in range(nt)])]
        print(f'  {nt:3d} densities: against the ordered pairs f_rho_t {rel(f[0], ref[0]):.1e} f_gamma_t '
              f'{rel(f[1], ref[1]):.1e}; against f_t_one {rel(f[0], one[0]):.1e} {rel(f[1], one[1]):.1e}', flush=True)
        if nt == 33:
            same = []
            for n in (1, 2, 3):
                with lib.with_omp_threads(n):
                    g = vv.f_t(rho_t, gamma_t)
                same.append(all(np.array_equal(x, y) for x, y in zip(g, f)))
            print(f'  33 densities at 1, 2, 3 threads bitwise those at {lib.num_threads()}: {same}', flush=True)
