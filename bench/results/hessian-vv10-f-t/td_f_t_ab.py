'''PySCF: the TDA gradient with the f_t calls through this library and through another build of libdft (its
VXC_vv10nlc_hessian_eval_f_t, e.g. the library of tag perf-2026-12-14c, whose kernel goes over the ordered pairs,
for one density too), in one process: caffeine wB97M-V/def2-SVP, VV10 grids (50,194), TDA 3 states, the gradient
of state 1 (without grid_response); each f_t call logged (densities, time). The Z-vector's VV10 response calls f_t
of one density in every Krylov cycle.

    bench/diag/wb97mv/run.sh 6 8000 td_f_t_ab.py PATH_TO_OTHER_LIBDFT
'''
import sys, time, ctypes
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
from molecules import CAFFEINE

other = ctypes.CDLL(sys.argv[1])
f_t_this = rks_hess._VV10HessData.f_t
CALLS = []


def f_t_other(vv, rho_t, gamma_t):
    rho_t = numpy.ascontiguousarray(rho_t, dtype=numpy.double)
    gamma_t = numpy.ascontiguousarray(gamma_t, dtype=numpy.double)
    nt = rho_t.shape[0]
    fr = numpy.empty((nt, vv.ngrids))
    fg = numpy.empty((nt, vv.ngrids))
    a = (vv.coords, vv.weights, vv.rho, vv.omega, vv.kappa, vv.U, vv.W, vv.A, vv.B, vv.C,
         vv.domega_drho, vv.domega_dgamma, vv.dkappa_drho, vv.d2omega_drho2, vv.d2omega_dgamma2,
         vv.d2omega_drho_dgamma, vv.d2kappa_drho2, rho_t, gamma_t)
    other.VXC_vv10nlc_hessian_eval_f_t(
        fr.ctypes.data_as(ctypes.c_void_p), fg.ctypes.data_as(ctypes.c_void_p),
        *[x.ctypes.data_as(ctypes.c_void_p) for x in a], ctypes.c_int(vv.ngrids), ctypes.c_int(nt))
    return fr, fg


def logged(fn):
    def f_t(vv, rho_t, gamma_t):
        t0 = time.perf_counter()
        out = fn(vv, rho_t, gamma_t)
        CALLS.append((rho_t.shape[0], time.perf_counter() - t0))
        return out
    return f_t


print('threads', lib.num_threads(), flush=True)
mol = gto.M(atom=CAFFEINE, basis='def2-svp', verbose=0)
mf = dft.RKS(mol, xc='wb97m-v')
mf.nlcgrids.atom_grid = (50, 194)
mf.conv_tol = 1e-10
mf.kernel()
td = mf.TDA()
td.nstates = 3
td.kernel()
print(f'SCF E {mf.e_tot:.10f}, TDA excitation energies (eV) ' + ' '.join(f'{e * 27.211386:.6f}' for e in td.e),
      flush=True)
grads = {}
for label, fn in (('this library', f_t_this), ('the other library', f_t_other)):
    CALLS.clear()
    rks_hess._VV10HessData.f_t = logged(fn)
    g = td.Gradients()
    g.cphf_max_cycle = 100
    t0 = time.perf_counter()
    grads[label] = g.kernel(state=1)
    tg = time.perf_counter() - t0
    print(f'gradient of state 1, f_t through {label}: {tg:.1f} s; {len(CALLS)} f_t calls of '
          f'{sorted(set(n for n, t in CALLS))} densities, {sum(t for n, t in CALLS):.1f} s', flush=True)
rks_hess._VV10HessData.f_t = f_t_this
print(f'max |difference| of the gradients {abs(grads["this library"] - grads["the other library"]).max():.2e} '
      f'Eh/Bohr (largest element {abs(grads["this library"]).max():.4f})', flush=True)
