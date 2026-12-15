'''GPU4PySCF: the TDA gradient through the VV10 kernels over each pair once
(VXC_vv10nlc_hess_eval_f_t_one, with S, and VXC_vv10nlc_hess_eval_pair_motion)
against the paths of a compiled library without them (the f_t kernel of several
densities, with S from it on two copies of the points; the Hessians' kernel of
E, U, W, contracted after it), the kernels hidden from libgdft. The same SCF and
TDA states for both. Water (RKS) and its cation (UKS), wB97M-V/6-31G, TDA,
first state, VV10 grids (26,110), without and with grid_response.

Run on node1: .venv-gpu/bin/python gpu_kernel_check.py
'''
from pyscf import gto
from gpu4pyscf import dft
import gpu4pyscf.hessian.rks as rks_hess

NAMES = ('VXC_vv10nlc_hess_eval_f_t_one', 'VXC_vv10nlc_hess_eval_pair_motion')

class WithoutKernels:
    '''libgdft without the kernels over each pair once'''
    def __init__(self, lib):
        self._lib = lib
    def __getattr__(self, key):
        if key in NAMES:
            raise AttributeError(key)
        return getattr(self._lib, key)

def td_state(charge, spin):
    mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='631g',
                charge=charge, spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc='wb97m-v')
    mf.grids.atom_grid = (50, 194)
    mf.nlcgrids.atom_grid = (26, 110)
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA()
    td.nstates = 1
    td.conv_tol = 1e-10
    td.kernel()
    return td

def gradient(td, grid_response):
    tdg = td.nuc_grad_method()
    tdg.grid_response = grid_response
    return tdg.kernel()

lib = rks_hess.libgdft
assert all(hasattr(lib, name) for name in NAMES)
for label, charge, spin in (('water, RKS', 0, 0), ('water cation, UKS', 1, 1)):
    td = td_state(charge, spin)
    for grid_response in (False, True):
        g_new = gradient(td, grid_response)
        rks_hess.libgdft = WithoutKernels(lib)
        try:
            assert not any(hasattr(rks_hess.libgdft, name) for name in NAMES)
            g_old = gradient(td, grid_response)
        finally:
            rks_hess.libgdft = lib
        print(f'{label}, grid_response {grid_response}: max |g(new kernels) - g(before)| '
              f'{abs(g_new - g_old).max():.2e} of max |g| {abs(g_new).max():.3e}; sum over the atoms '
              f'{abs(g_new.sum(axis=0)).max():.1e} and {abs(g_old.sum(axis=0)).max():.1e}', flush=True)
