'''Scratch: formaldehyde's ground-state minimum at wB97M-V/def2-TZVPD (99,590)/(50,194), then TDA checks there:
the S1 gradient with grid_response against td.conv_tol, mf.set_second_nlcgrids(1) and td.two_level.'''
import sys
import time
import numpy
sys.path.insert(0, '/path/to/geomeTRIC')
from pyscf import gto, dft, lib, grad, tdscf  # noqa: F401
from pyscf.geomopt import geometric_solver

mol = gto.M(atom='''
C  0.000  0.000000  0.000000
O  0.000  0.000000  1.205000
H  0.000  0.935100 -0.579000
H  0.000 -0.935100 -0.579000
''', basis='def2-tzvpd', verbose=4, output='s0_and_td_checks.log')
print('nao', mol.nao)


def make_mf(mol):
    mf = dft.RKS(mol, xc='wb97m-v')
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.two_level = True
    return mf


t0 = time.perf_counter()
mf = make_mf(mol)
conv, mol_eq = geometric_solver.kernel(mf.Gradients().as_scanner(), maxsteps=100, convergence_energy=1e-8,
                                       convergence_grms=1e-5, convergence_gmax=1.5e-5, convergence_drms=4e-5,
                                       convergence_dmax=6e-5)
print('S0 opt converged', conv, '%.1f s' % (time.perf_counter() - t0))
for i in range(mol_eq.natm):
    x, y, z = mol_eq.atom_coord(i, unit='A')
    print('    %-2s %12.6f %12.6f %12.6f' % (mol_eq.atom_symbol(i), x, y, z))
mol_eq.tofile('h2co_s0.xyz')

mf = make_mf(mol_eq)
mf.kernel()
print('E(S0) %.10f' % mf.e_tot)
res = {}
for label, conv_tol, nlc2, two_level in [('ref conv_tol 1e-8', 1e-8, False, False),
                                         ('default conv_tol 1e-5', 1e-5, False, False),
                                         ('conv_tol 1e-5 + nlc2', 1e-5, True, False),
                                         ('conv_tol 1e-5 + nlc2 + two_level', 1e-5, True, True)]:
    mf.second_nlcgrids = None
    if nlc2:
        mf.set_second_nlcgrids(1)
    td = mf.TDA()
    td.nstates = 5
    td.conv_tol = conv_tol
    td.two_level = two_level
    t0 = time.perf_counter()
    td.kernel()
    t1 = time.perf_counter()
    f = td.oscillator_strength()
    tdg = td.Gradients()
    tdg.grid_response = True
    g = tdg.kernel(state=1)
    t2 = time.perf_counter()
    res[label] = (td.e.copy(), g.copy())
    print('%-34s TDA %.1f s, gradient %.1f s; eV %s; f %s' % (
        label, t1 - t0, t2 - t1, ' '.join('%.5f' % e for e in td.e * 27.211386245988),
        ' '.join('%.4f' % x for x in f)))
e0, g0 = res['ref conv_tol 1e-8']
for label, (e, g) in res.items():
    print('%-34s max|dE| %.2e eV, max|dg| %.2e Eh/Bohr' % (label, abs(e - e0).max() * 27.211386245988,
                                                           abs(g - g0).max()))
print('S1 gradient (ref):')
print(g0)
