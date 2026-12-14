'''GPU4PySCF: the TD gradient with grid_response through the S pair kernel
(VXC_vv10nlc_hess_eval_f_t_source) and through the fallback for a compiled
library without it (_vv10_f_t_source_two_copies: the f_t kernel on two copies
of the points), the kernel hidden from libgdft; the same SCF and TDA states
for both. Water (RKS) and its cation (UKS), wB97M-V/6-31G, TDA, first state,
VV10 grids (26,110).

Run on node1: .venv-gpu/bin/python gpu_fallback_check.py
'''
from pyscf import gto
from gpu4pyscf import dft
import gpu4pyscf.hessian.rks as rks_hess

NAME = 'VXC_vv10nlc_hess_eval_f_t_source'

class WithoutKernel:
    '''libgdft without the S pair kernel'''
    def __init__(self, lib):
        self._lib = lib
    def __getattr__(self, key):
        if key == NAME:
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
    td.kernel()
    return td

def gradient(td):
    tdg = td.nuc_grad_method()
    tdg.grid_response = True
    return tdg.kernel()

lib = rks_hess.libgdft
assert hasattr(lib, NAME)
for label, charge, spin in (('water, RKS', 0, 0), ('water cation, UKS', 1, 1)):
    td = td_state(charge, spin)
    g_kernel = gradient(td)
    rks_hess.libgdft = WithoutKernel(lib)
    try:
        assert not hasattr(rks_hess.libgdft, NAME)
        g_two = gradient(td)
    finally:
        rks_hess.libgdft = lib
    print(f'{label}: max |g(kernel) - g(two copies)| {abs(g_kernel - g_two).max():.2e} '
          f'of max |g| {abs(g_kernel).max():.3e}; sum over atoms {abs(g_kernel.sum(axis=0)).max():.1e} '
          f'and {abs(g_two.sum(axis=0)).max():.1e}')
