'''ddCOSMO TDA gradients (pyscf.solvent.grad.ddcosmo_tdscf_grad, their own copies of the TD gradients) with and
without grid_response: water in 6-31G (RKS) and its cation (UKS), B3LYP, grids (50,194), no pruning, equilibrium
solvation; the sums over the atoms and O z of the response. PySCF only.
'''
from pyscf import gto, dft

atom = [['O', (0, 0, 0)], ['H', (0, -0.757, 0.587)], ['H', (0, 0.757, 0.587)]]
for charge, spin in ((0, 0), (1, 1)):
    mol = gto.M(atom=atom, basis='631g', charge=charge, spin=spin, verbose=0)
    mf = dft.KS(mol, xc='b3lyp').ddCOSMO()
    mf.grids.atom_grid = (50, 194)
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA(equilibrium_solvation=True)
    td.nstates = 3
    td.kernel()
    g = td.nuc_grad_method()
    g0 = g.kernel(state=1)
    g.grid_response = True
    g1 = g.kernel(state=1)
    print(f'ddCOSMO charge {charge}: sum over the atoms without {abs(g0.sum(0)).max():.2e} with {abs(g1.sum(0)).max():.2e};'
          f' grid response O z {g1[0,2]-g0[0,2]:.3e}', flush=True)
