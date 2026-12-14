'''The references of GPU4PySCF's grid-response tests (grad/tests/test_tdrks_grad.py, test_tduks_grad.py): the
grid response dg[O,z] of their cases with PySCF, through the helper of PySCF's own tests (water in 6-31G and its
cation, grids (50,194), no pruning) but at the default grids, which the GPU tests use (PySCF's test classes switch
ATOM_SPECIFIC_TREUTLER_GRIDS off).
'''
import os
import importlib.util
spec = importlib.util.spec_from_file_location(
    'tt', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'pyscf', 'pyscf', 'grad',
                       'test', 'test_tdrks_grad.py'))
tt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tt)
from pyscf import dft
print('ATOM_SPECIFIC_TREUTLER_GRIDS', dft.radi.ATOM_SPECIFIC_TREUTLER_GRIDS)
for xc, tda, charge, kw in (('b3lyp', True, 0, {}), ('b3lyp', False, 0, {}), ('b3lyp', True, 1, {}),
                            ('pbe', True, 0, {}), ('tpss', False, 1, {}),
                            ('wb97m-v', True, 0, {'nlcgrids': (14, 50)}), ('wb97m-v', True, 1, {'nlcgrids': (14, 50)})):
    singlet = not (xc == 'pbe')
    g1 = tt._water_td(xc, None, tda, singlet, charge, grid_response=True, **kw)[1]
    g0 = tt._water_td(xc, None, tda, singlet, charge, grid_response=False, **kw)[1]
    print(f'{xc} tda={tda} singlet={singlet} charge={charge} {kw}: dg[O,z] {g1[0,2]-g0[0,2]:.10e}', flush=True)
