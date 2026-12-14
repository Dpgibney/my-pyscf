'''S of the new CPU kernel (pyscf.grad.tdrks._vv10_f_t_source, VXC_vv10nlc_hessian_eval_f_t_source: one point set,
each pair once) against the f_t kernel on two copies of the points (the code it replaced: the first copy without
trial density and without the derivatives of kappa and omega, so that its sums have the derivatives at the other
point alone), for the HOMO -> LUMO difference density, and the times of both and of the f_t kernel alone.
    bench/diag/wb97mv/run.sh 6 4000 s_kernel_check.py
'''
import ctypes
import time
import numpy
from pyscf import gto, dft, lib
from pyscf.dft.numint import libdft
from pyscf.hessian import rks as rks_hess
from pyscf.grad import tdrks


def two_copies(vv, rho_t, gamma_t):
    n = vv.ngrids
    zero = numpy.zeros(n)

    def two(x, first=None):
        return numpy.ascontiguousarray(numpy.concatenate((x if first is None else first, x)))
    args = (numpy.vstack((vv.coords, vv.coords)), two(vv.weights), two(vv.rho), two(vv.omega), two(vv.kappa),
            two(vv.U), two(vv.W), two(vv.A), two(vv.B), two(vv.C), two(vv.domega_drho, zero),
            two(vv.domega_dgamma, zero), two(vv.dkappa_drho, zero), two(vv.d2omega_drho2),
            two(vv.d2omega_dgamma2), two(vv.d2omega_drho_dgamma), two(vv.d2kappa_drho2), two(rho_t, zero),
            two(gamma_t, zero))
    f_rho_t = numpy.empty(2*n)
    f_gamma_t = numpy.empty(2*n)
    libdft.VXC_vv10nlc_hessian_eval_f_t(
        f_rho_t.ctypes.data_as(ctypes.c_void_p), f_gamma_t.ctypes.data_as(ctypes.c_void_p),
        *[numpy.ascontiguousarray(x).ctypes.data_as(ctypes.c_void_p) for x in args],
        ctypes.c_int(2*n), ctypes.c_int(1))
    return f_rho_t[n:], f_gamma_t[n:], vv.rho * f_rho_t[:n]


for atom, basis, nlcgrids in (('O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', '631g', (26, 110)),
                              ('C 0 0 0; O 0 0 1.2; H 0 0.94 -0.55; H 0 -0.94 -0.55', 'def2-svp', (50, 194))):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = dft.RKS(mol, xc='wb97m-v')
    mf.nlcgrids.atom_grid = nlcgrids
    mf.kernel()
    vv = rks_hess._vv10_hess_data(mf, mol, mf.make_rdm1(), 4000)
    c = mf.mo_coeff
    nocc = mol.nelectron // 2
    dmt = numpy.outer(c[:, nocc], c[:, nocc]) - numpy.outer(c[:, nocc-1], c[:, nocc-1])
    rho1 = rks_hess._vv10_rho(mf._numint, mol, mf.nlcgrids, dmt[None], 1, 4000)[0][:, vv.mask]
    rho_t = rho1[0]
    gamma_t = 2 * numpy.einsum('xg,xg->g', vv.nabla_rho, rho1[1:4])
    t0 = time.perf_counter()
    fr2, fg2, S2 = two_copies(vv, rho_t, gamma_t)
    t1 = time.perf_counter()
    S1 = tdrks._vv10_f_t_source(vv, rho_t, gamma_t)
    t2 = time.perf_counter()
    fr, fg = [x[0] for x in vv.f_t(rho_t[None], gamma_t[None])]
    t3 = time.perf_counter()
    print(f'{basis} {nlcgrids}: {vv.ngrids} points; S max |new - two copies| {abs(S1 - S2).max():.2e} of max |S| '
          f'{abs(S2).max():.2e}; f_t of the second copy against f_t alone: {abs(fr - fr2).max():.2e}, '
          f'{abs(fg - fg2).max():.2e}; times: two copies {t1 - t0:.2f} s, new kernel {t2 - t1:.2f} s, f_t alone '
          f'{t3 - t2:.2f} s ({lib.num_threads()} threads)', flush=True)
