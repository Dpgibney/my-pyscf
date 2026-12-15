'''PySCF: three Hessians of one SCF in one process, through the f_t kernel over each pair once, through the
kernel it replaced (over the ordered pairs; the temporary export VXC_vv10nlc_hessian_eval_f_t_ordered of the
development library, removed before the commit) and through the first again, patched in on _VV10HessData; each f_t
call's number of densities and time logged. Water (RKS) and its cation (UKS), wB97M-V/def2-SVP, VV10 grids (26,110).
Run three times (hess_repeat.out): the Hessians land on one of a few values, through either kernel.

    bench/diag/wb97mv/run.sh 6 3000 hess_repeat.py
'''
import ctypes, time
import numpy
from pyscf import gto, dft
from pyscf.dft.numint import libdft
from pyscf.hessian import rks as rks_hess
from molecules import WATER

CALLS = []
f_t_new = rks_hess._VV10HessData.f_t


def f_t_old(vv, rho_t, gamma_t):
    rho_t = numpy.ascontiguousarray(rho_t, dtype=numpy.double)
    gamma_t = numpy.ascontiguousarray(gamma_t, dtype=numpy.double)
    nt = rho_t.shape[0]
    fr = numpy.empty((nt, vv.ngrids))
    fg = numpy.empty((nt, vv.ngrids))
    a = (vv.coords, vv.weights, vv.rho, vv.omega, vv.kappa, vv.U, vv.W, vv.A, vv.B, vv.C,
         vv.domega_drho, vv.domega_dgamma, vv.dkappa_drho, vv.d2omega_drho2, vv.d2omega_dgamma2,
         vv.d2omega_drho_dgamma, vv.d2kappa_drho2, rho_t, gamma_t)
    libdft.VXC_vv10nlc_hessian_eval_f_t_ordered(
        fr.ctypes.data_as(ctypes.c_void_p), fg.ctypes.data_as(ctypes.c_void_p),
        *[x.ctypes.data_as(ctypes.c_void_p) for x in a], ctypes.c_int(vv.ngrids), ctypes.c_int(nt))
    return fr, fg


def logged(fn):
    def f_t(vv, rho_t, gamma_t):
        t0 = time.perf_counter()
        out = fn(vv, rho_t, gamma_t)
        CALLS.append((len(rho_t), time.perf_counter() - t0))
        return out
    return f_t


for label, charge, spin in (('water, RKS', 0, 0), ('water cation, UKS', 1, 1)):
    mol = gto.M(atom=WATER, basis='def2-svp', charge=charge, spin=spin, verbose=0)
    mf = (dft.RKS if spin == 0 else dft.UKS)(mol, xc='wb97m-v')
    mf.nlcgrids.atom_grid = (26, 110)
    mf.conv_tol = 1e-12
    mf.kernel()
    hess = {}
    for name, fn in (('each pair once', f_t_new), ('ordered pairs', f_t_old), ('each pair once again', f_t_new)):
        CALLS.clear()
        rks_hess._VV10HessData.f_t = logged(fn)
        hobj = mf.Hessian()
        t0 = time.perf_counter()
        hess[name] = hobj.kernel()
        print(f'{label}: Hessian through the kernel {name}: {time.perf_counter() - t0:.1f} s; f_t calls '
              '(densities, s): ' + ', '.join(f'({n}, {t:.2f})' for n, t in CALLS), flush=True)
    rks_hess._VV10HessData.f_t = f_t_new
    h1, h2 = hess['each pair once'], hess['ordered pairs']
    print(f"{label}: the new kernel twice: max |difference| {abs(h1 - hess['each pair once again']).max():.2e}", flush=True)
    print(f'{label}: max |difference| {abs(h1 - h2).max():.2e} Eh/Bohr^2 (largest element {abs(h2).max():.3f})',
          flush=True)
