# bench/diag/wb97mv/run.sh 6 3000 f_t_reuse_check.py
# The grid response of a wB97M-V TDA gradient with the VV10 response f_t taken from the fixed-grid VV10 terms (the
# default now) against f_t computed again in _vv10_grid_response (the fallback, f_t=None), RKS water and UKS cation
from pyscf import gto, dft
from pyscf.grad import tdrks
for charge in (0, 1):
    mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='6-31g', charge=charge, spin=charge,
                verbose=0)
    mf = (dft.UKS if charge else dft.RKS)(mol, xc='wb97m-v')
    mf.grids.atom_grid = (50, 194)
    mf.nlcgrids.atom_grid = (26, 110)
    mf.grids.small_rho_cutoff = 0
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA().set(nstates=1, conv_tol=1e-10).run()
    g = {}
    for mode in ('kept', 'fallback'):
        orig = tdrks._vv10_grid_response
        if mode == 'fallback':
            def patched(td_grad, dmP, max_memory=2000, f_t=None):
                return orig(td_grad, dmP, max_memory)
            tdrks._vv10_grid_response = patched
        try:
            tdg = td.nuc_grad_method()
            tdg.grid_response = True
            g[mode] = tdg.kernel()
        finally:
            tdrks._vv10_grid_response = orig
    print(f'{"UKS cation" if charge else "RKS water"}: max |kept - fallback| '
          f'{abs(g["kept"] - g["fallback"]).max():.2e}; sum over the atoms {abs(g["kept"].sum(axis=0)).max():.1e}',
          flush=True)
