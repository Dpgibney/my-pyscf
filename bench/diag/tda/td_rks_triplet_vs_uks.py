'''The RKS triplet TDA against UKS for the same state of closed-shell water in 6-31G (grids (75,302), no pruning):
the excitation energies and the gradients of the first triplet (fixed grids), to tell the RKS code from the
functional's surface. PySCF only.

  td_rks_triplet_vs_uks.py [xc (m06l)]
'''
import sys
from pyscf import gto, dft

xc = sys.argv[1] if len(sys.argv) > 1 else 'm06l'
atom = [['O', (0, 0, 0)], ['H', (0, -0.757, 0.587)], ['H', (0, 0.757, 0.587)]]
mol = gto.M(atom=atom, basis='6-31g', verbose=0)
res = {}
for kind in ('rks', 'uks'):
    mf = (dft.RKS if kind == 'rks' else dft.UKS)(mol, xc=xc)
    mf.grids.atom_grid = (75, 302)
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-13
    mf.kernel()
    td = mf.TDA()
    if kind == 'rks':
        td.singlet = False
    td.nstates = 4
    td.conv_tol = 1e-10
    td.kernel()
    g = td.nuc_grad_method()
    g.cphf_conv_tol = 1e-12
    g.cphf_max_cycle = 200
    res[kind] = (td.e[0], g.kernel(state=1))
    print(kind, 'omega', td.e[:4], flush=True)
print('omega difference', res['rks'][0] - res['uks'][0])
print('gradient difference RKS triplet - UKS:')
print(res['rks'][1] - res['uks'][1])
