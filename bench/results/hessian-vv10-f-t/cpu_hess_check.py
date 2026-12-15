'''PySCF: the f_t kernel over each pair once (_VV10HessData.f_t: the pair matrices in dgemm; one density:
f_t_one) against the kernel it replaced (over the ordered pairs; the temporary export
VXC_vv10nlc_hessian_eval_f_t_ordered of the development library, removed before the commit) on the trial densities
of whole Hessians: every f_t call of a Hessian runs both kernels on its densities (the new one's results go on),
the largest difference relative to the largest value of each output. Then whole Hessians of the same SCF through
the old kernel alone and the new one alone, against the first. Water (RKS) and its cation (UKS),
wB97M-V/def2-SVP, VV10 grids (26,110).

The Hessians of one SCF, repeated in one process, land on one of a few values (2.4e-12 and 5.0e-12 Eh/Bohr^2
apart for this RKS, 1.5e-11 for this UKS), through either kernel and with the same f_t calls (hess_repeat.py): the
whole-Hessian differences below are 1e-15 or one of those numbers.

    bench/diag/wb97mv/run.sh 6 3000 cpu_hess_check.py
'''
import ctypes, time
import numpy
from pyscf import gto, dft
from pyscf.dft.numint import libdft
from pyscf.hessian import rks as rks_hess
from molecules import WATER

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


CALLS = []


def f_t_both(vv, rho_t, gamma_t):
    t0 = time.perf_counter()
    out = f_t_new(vv, rho_t, gamma_t)
    t1 = time.perf_counter()
    ref = f_t_old(vv, rho_t, gamma_t)
    t2 = time.perf_counter()
    d = [abs(x - y).max() / abs(y).max() for x, y in zip(out, ref)]
    CALLS.append((len(rho_t), t1 - t0, t2 - t1, d[0], d[1]))
    return out


for label, charge, spin in (('water, RKS', 0, 0), ('water cation, UKS', 1, 1)):
    mol = gto.M(atom=WATER, basis='def2-svp', charge=charge, spin=spin, verbose=0)
    mf = (dft.RKS if spin == 0 else dft.UKS)(mol, xc='wb97m-v')
    mf.nlcgrids.atom_grid = (26, 110)
    mf.conv_tol = 1e-12
    mf.kernel()
    CALLS.clear()
    rks_hess._VV10HessData.f_t = f_t_both
    h_both = mf.Hessian().kernel()
    print(f'{label}: {len(CALLS)} f_t calls of the Hessian, both kernels on their densities:', flush=True)
    for n, tn, to, dr, dg in CALLS:
        print(f'    {n:2d} densities: each pair once {tn:.3f} s, ordered pairs {to:.3f} s; difference f_rho_t '
              f'{dr:.1e}, f_gamma_t {dg:.1e}', flush=True)
    for name, fn in (('the old kernel alone', f_t_old), ('the new kernel alone', f_t_new)):
        rks_hess._VV10HessData.f_t = fn
        h = mf.Hessian().kernel()
        print(f'{label}: the Hessian through {name} against the first: max |difference| '
              f'{abs(h - h_both).max():.2e} Eh/Bohr^2 (largest element {abs(h_both).max():.3f})', flush=True)
    rks_hess._VV10HessData.f_t = f_t_new
