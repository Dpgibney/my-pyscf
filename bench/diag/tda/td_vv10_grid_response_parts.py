'''The two parts of the VV10 grid response of the TDA gradient (pyscf.grad.tdrks._vv10_grid_response): that of
the ground-state VV10 energy (the response at zero difference density) and that of int v_nlc[rho0] rho_P, for the
first state of water in 6-31G (RKS) and its cation (UKS), grids (50,194), VV10 grids as given, no pruning. PySCF only.

  td_vv10_grid_response_parts.py [xc (wb97x-v)] [nlcgrids (26,110)]
'''
import sys
import numpy as np
from pyscf import gto, dft
from pyscf.grad import tdrks as tdrks_grad

xc = sys.argv[1] if len(sys.argv) > 1 else 'wb97x-v'
nlcgrid = tuple(int(n) for n in sys.argv[2].split(',')) if len(sys.argv) > 2 else (26, 110)
atom = [['O', (0, 0, 0)], ['H', (0, -0.757, 0.587)], ['H', (0, 0.757, 0.587)]]
for charge, spin in ((0, 0), (1, 1)):
    mol = gto.M(atom=atom, basis='6-31g', charge=charge, spin=spin, verbose=0)
    mf = (dft.RKS if spin == 0 else dft.UKS)(mol, xc=xc)
    mf.grids.atom_grid = (50, 194)
    mf.nlcgrids.atom_grid = nlcgrid
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-12
    mf.kernel()
    td = mf.TDA()
    td.nstates = 3
    td.kernel()
    tdg = td.nuc_grad_method()
    # the relaxed difference density of the state: capture dmz1doo from grad_elec
    captured = {}
    orig = tdrks_grad._vv10_grid_response
    def spy(td_grad, dmP, max_memory=2000):
        captured['dmP'] = dmP
        return orig(td_grad, dmP, max_memory)
    tdrks_grad._vv10_grid_response = spy
    tdg.grid_response = True
    tdg.kernel(state=1)
    tdrks_grad._vv10_grid_response = orig
    dmP = captured['dmP']
    full = orig(tdg, dmP)
    gs = orig(tdg, dmP * 0)
    print(f'charge {charge} {xc} nlcgrids {nlcgrid}: VV10 grid response max {abs(full).max():.2e}; '
          f'ground-state part {abs(gs).max():.2e}; the part of int v_nlc rho_P {abs(full-gs).max():.2e}; '
          f'sums over the atoms {abs(full.sum(0)).max():.1e} {abs(gs.sum(0)).max():.1e}')
    print('   L_P part', np.array2string((full - gs).ravel(), precision=3, max_line_width=200))
