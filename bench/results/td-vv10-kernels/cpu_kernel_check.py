'''PySCF: the TDA gradient through the VV10 kernels over each pair once
(_VV10HessData.f_t_one, with S, and _VV10HessData.pair_motion) against the
kernels they replaced, patched in on _VV10HessData: the f_t kernel of several
densities with S from it on two copies of the points (the fallback of the GPU
code), and the Hessians' kernel of E, U, W, contracted after it. The same SCF
and TDA states for both. Water (RKS) and its cation (UKS), wB97M-V/6-31G, TDA,
first state, VV10 grids (26,110), without and with grid_response.

    bench/diag/wb97mv/run.sh 6 3000 cpu_kernel_check.py
'''
import ctypes
import numpy
from pyscf import gto, dft
from pyscf.dft.numint import libdft
from pyscf.hessian import rks as rks_hess

def f_t_one_before(vv, rho_t, gamma_t):
    f_rho_t, f_gamma_t = [x[0] for x in vv.f_t(rho_t[None], gamma_t[None])]
    # S: the f_t kernel on two copies of the points, the first without trial density and without the derivatives
    # of kappa and omega (its sums then have the derivatives at the other point alone)
    n = vv.ngrids
    zero = numpy.zeros(n)
    def two(x, first=None):
        return numpy.ascontiguousarray(numpy.concatenate((x if first is None else first, x)))
    args = (numpy.vstack((vv.coords, vv.coords)), two(vv.weights), two(vv.rho), two(vv.omega), two(vv.kappa),
            two(vv.U), two(vv.W), two(vv.A), two(vv.B), two(vv.C), two(vv.domega_drho, zero),
            two(vv.domega_dgamma, zero), two(vv.dkappa_drho, zero), two(vv.d2omega_drho2),
            two(vv.d2omega_dgamma2), two(vv.d2omega_drho_dgamma), two(vv.d2kappa_drho2), two(rho_t, zero),
            two(gamma_t, zero))
    fr = numpy.empty(2*n)
    fg = numpy.empty(2*n)
    libdft.VXC_vv10nlc_hessian_eval_f_t(
        fr.ctypes.data_as(ctypes.c_void_p), fg.ctypes.data_as(ctypes.c_void_p),
        *[numpy.ascontiguousarray(x).ctypes.data_as(ctypes.c_void_p) for x in args],
        ctypes.c_int(2*n), ctypes.c_int(1))
    return f_rho_t, f_gamma_t, vv.rho * fr[:n]

def pair_motion_before(vv, natm, al, dk, dw):
    E, U, W = vv.grid_response_pair(natm)
    rw = vv.weights * vv.rho
    return (E.dot(rw * al) + U.dot(rw * dk) + W.dot(rw * dw)).reshape(natm, 3)

def gradient(td, grid_response):
    tdg = td.nuc_grad_method()
    tdg.grid_response = grid_response
    return tdg.kernel()

for label, charge in (('water, RKS', 0), ('water cation, UKS', 1)):
    mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='631g', charge=charge, spin=charge,
                verbose=0)
    mf = (dft.UKS if charge else dft.RKS)(mol, xc='wb97m-v')
    mf.grids.atom_grid = (50, 194)
    mf.nlcgrids.atom_grid = (26, 110)
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA().set(nstates=1, conv_tol=1e-10).run()
    for grid_response in (False, True):
        g_new = gradient(td, grid_response)
        orig = (rks_hess._VV10HessData.f_t_one, rks_hess._VV10HessData.pair_motion)
        rks_hess._VV10HessData.f_t_one = f_t_one_before
        rks_hess._VV10HessData.pair_motion = pair_motion_before
        try:
            g_old = gradient(td, grid_response)
        finally:
            rks_hess._VV10HessData.f_t_one, rks_hess._VV10HessData.pair_motion = orig
        print(f'{label}, grid_response {grid_response}: max |g(new kernels) - g(before)| '
              f'{abs(g_new - g_old).max():.2e} of max |g| {abs(g_new).max():.3e}; sum over the atoms '
              f'{abs(g_new.sum(axis=0)).max():.1e} and {abs(g_old.sum(axis=0)).max():.1e}', flush=True)
