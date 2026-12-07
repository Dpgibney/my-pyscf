"""Grids with the contracted second derivatives of their weights from the kernel over the triples of atoms
(contract_d2weight_dAdB_by_array) and from hessian/weight_deriv2.py, saved for weights_reference.py (extended
precision, on any machine). Needs a GPU.

    weights_dump.py OUT.npz
        the grid of the unit test test_becke_weight_second_derivative_local (seven atoms and a ghost atom, 9984
        points), for Becke's and Stratmann's switch functions with and without the radii table
    weights_dump.py OUT.npz MOL.xyz SPIN
        of the XC grid (99,590) of a molecule, sorted by atoms as the Hessian sorts it, the block of 4096 points
        where the two differ most (Becke, radii table; saved under all four names that weights_reference.py reads)
"""
import sys
import numpy as np
import cupy as cp
import pyscf
from gpu4pyscf.dft import gen_grid, radi
from gpu4pyscf.hessian import rks as rks_hess
from gpu4pyscf.hessian import weight_deriv2

def test_grid(out_file):
    mol7 = pyscf.M(atom='''
        C 0.0 0.0 0.0
        O 1.22 0.1 0.0
        N -0.7 1.15 0.1
        H -0.5 -0.95 0.05
        H -0.2 1.95 0.3
        H -1.7 1.1 -0.1
        Cl 3.1 -1.7 0.6
        ghost:O 0.9 2.9 0.4
        ''', basis='sto-3g', spin=1, verbose=0)
    out = {}
    for name, adjust, stratmann in (('adj', True, False), ('noadj', False, False), ('adj_str', True, True),
                                    ('noadj_str', False, True)):
        grids = gen_grid.Grids(mol7)
        grids.atom_grid = (20, 50)
        if not adjust:
            grids.radii_adjust = None
        if stratmann:
            grids.becke_scheme = gen_grid.stratmann
        grids.build(sort_grids_of_each_atom=False)
        ngrids = grids.coords.shape[0]
        values = np.random.default_rng(5).standard_normal(ngrids)
        values[::7] = 0
        old = rks_hess.contract_d2weight_dAdB_by_array(mol7, grids, (0, ngrids), cp.asarray(values))
        new = weight_deriv2.contract_d2weight_dAdB(mol7, grids, (0, ngrids), cp.asarray(values),
                                                   rks_hess.D2WEIGHT_BYTES)
        new16 = weight_deriv2.contract_d2weight_dAdB(mol7, grids, (0, ngrids), cp.asarray(values),
                                                     16 * 16 * 8 * mol7.natm)
        out[name + '_coords'] = cp.asnumpy(grids.coords)
        out[name + '_qw'] = cp.asnumpy(grids.quadrature_weights)
        out[name + '_atm_idx'] = cp.asnumpy(grids.atm_idx)
        out[name + '_values'] = values
        out[name + '_old'] = cp.asnumpy(old)
        out[name + '_new'] = cp.asnumpy(new)
        if adjust:
            out['a_factor'] = cp.asnumpy(radi.get_treutler_fac(mol7, grids.atomic_radii))
        print(name, ngrids, 'points; new - old: %.3e of %.3e; chunks of 16 points - one chunk: %.3e' % (
            float(abs(new - old).max()), float(abs(old).max()), float(abs(new16 - new).max())))
    out['atm_coords'] = mol7.atom_coords()
    np.savez(out_file, **out)

def worst_block(out_file, xyz, spin):
    mol = pyscf.M(atom=xyz, basis='sto-3g', spin=spin, verbose=0)
    grids = gen_grid.Grids(mol)
    grids.atom_grid = (99, 590)
    grids.build(sort_grids_of_each_atom=True)
    ng = grids.coords.shape[0]
    values = cp.asarray(np.random.default_rng(1).standard_normal(ng))
    worst = (-1., None)
    tot_new = tot_old = 0
    for g0 in range(0, ng, 4096):
        g1 = min(g0 + 4096, ng)
        old = rks_hess.contract_d2weight_dAdB_by_array(mol, grids, (g0, g1), values[g0:g1])
        new = weight_deriv2.contract_d2weight_dAdB(mol, grids, (g0, g1), values[g0:g1], rks_hess.D2WEIGHT_BYTES)
        tot_old = tot_old + old
        tot_new = tot_new + new
        d = float(abs(new - old).max())
        if d > worst[0]:
            worst = (d, (g0, g1, cp.asnumpy(old), cp.asnumpy(new)))
    print('%d points; whole grid: new - old %.3e of %.3e' % (
        ng, float(abs(tot_new - tot_old).max()), float(abs(tot_old).max())))
    d, (g0, g1, old, new) = worst
    print('the block %d:%d differs most: %.3e of %.3e' % (g0, g1, d, abs(old).max()))
    out = {'atm_coords': mol.atom_coords(), 'a_factor': cp.asnumpy(radi.get_treutler_fac(mol, grids.atomic_radii))}
    for name in ('adj', 'noadj', 'adj_str', 'noadj_str'):   # the reference script reads four; all the same block here
        out[name + '_coords'] = cp.asnumpy(grids.coords[g0:g1])
        out[name + '_qw'] = cp.asnumpy(grids.quadrature_weights[g0:g1])
        out[name + '_atm_idx'] = cp.asnumpy(grids.atm_idx[g0:g1])
        out[name + '_values'] = cp.asnumpy(values[g0:g1])
        out[name + '_old'] = old
        out[name + '_new'] = new
    np.savez(out_file, **out)

if __name__ == '__main__':
    if len(sys.argv) > 2:
        worst_block(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    else:
        test_grid(sys.argv[1])
