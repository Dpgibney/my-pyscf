'''Reference arrays of the XC and VV10 second-derivative terms that the changes of 2026-12-21 touch, from saved
orbitals: --save on the tree before a change (an SCF, unless --orb gives the orbitals; the arrays go to
DIR/CASE.npz), --check after it (the same orbitals, the differences and the times).
Usage: refs.py CASE[,CASE...] --save|--check [--dir scratch/audit/refs] [--orb NPZ] [--terms xc_gr,nlc_d2]
               [--vv10-single 0|1]   (hessian.rks.VV10_SINGLE_PRECISION; default: the tree's)
Cases: see CASES; "radical" and "caffeine" are at the examples' settings (give --orb).'''
import argparse, os, time
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess, uks as uks_hess
import molecules

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
OH = 'O 0 0 0; H 0 0.2 0.95'
# two waters 12 Angstrom apart and a third in between, off the axis: blocks of points that not all AOs reach
FAR = '''O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692
O 12 0.3 0.1173; H 12 1.0572 -0.4692; H 12 -0.4572 -0.4692
O 6 3 0.1; H 6.2 3.7 -0.5; H 5.5 2.4 -0.3'''
CASES = {
    # name: (atom, basis, spin, xc, atom_grid, small_rho_cutoff)
    'water_lda': (WATER, 'def2-tzvpd', 0, 'svwn', (50, 194), 0),
    'water_gga': (WATER, 'def2-tzvpd', 0, 'pbe', (50, 194), 0),
    'water_mgga': (WATER, 'def2-tzvpd', 0, 'tpss', (50, 194), 0),
    'water_wb97mv': (WATER, 'def2-tzvpd', 0, 'wb97m-v', (75, 302), 0),
    'oh_lda': (OH, 'def2-tzvpd', 1, 'svwn', (50, 194), 0),
    'oh_gga': (OH, 'def2-tzvpd', 1, 'pbe', (50, 194), 0),
    'oh_wb97mv': (OH, 'def2-tzvpd', 1, 'wb97m-v', (75, 302), 0),
    'far_gga': (FAR, 'def2-svp', 0, 'pbe', (50, 194), 0),
    'far_wb97mv': (FAR, 'def2-svp', 0, 'wb97m-v', (50, 194), 1e-7),
    'radical': ('bench/results/prune/meophenoxyl_opt.xyz', 'def2-tzvpd', 1, 'wb97m-v', (99, 590), 1e-7),
    'caffeine': (molecules.CAFFEINE, 'def2-tzvpd', 0, 'wb97m-v', (99, 590), 1e-7),
}

p = argparse.ArgumentParser()
p.add_argument('cases'); p.add_argument('--save', action='store_true'); p.add_argument('--check', action='store_true')
p.add_argument('--dir', default='scratch/audit/refs'); p.add_argument('--orb'); p.add_argument('--terms', default='xc_gr,nlc_d2')
p.add_argument('--mem', type=float, default=4000); p.add_argument('--vv10-single', type=int)
a = p.parse_args()
assert a.save != a.check
os.makedirs(a.dir, exist_ok=True)
terms = a.terms.split(',')
if a.vv10_single is not None:
    rks_hess.VV10_SINGLE_PRECISION = bool(a.vv10_single)

for case in a.cases.split(','):
    atom, basis, spin, xc, atom_grid, cutoff = CASES[case]
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    uks = spin != 0
    mf = (dft.UKS if uks else dft.RKS)(mol, xc=xc)
    mf.grids.atom_grid = atom_grid
    mf.nlcgrids.atom_grid = (50, 194)
    mf.small_rho_cutoff = cutoff
    path = os.path.join(a.dir, case + '.npz')
    if a.check:
        ref = dict(numpy.load(path))
        mo_coeff, mo_occ, mo_energy = ref['mo_coeff'], ref['mo_occ'], ref['mo_energy']
    elif a.orb:
        z = numpy.load(a.orb)
        mo_coeff, mo_occ, mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
    else:
        mf.conv_tol = 1e-11
        mf.kernel()
        assert mf.converged
        mo_coeff, mo_occ, mo_energy = mf.mo_coeff, mf.mo_occ, mf.mo_energy
    dm = mf.make_rdm1(mo_coeff, mo_occ)
    mf.grids.reset()
    mf.nlcgrids.reset()
    mf.initialize_grids(mol, dm)
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = mo_coeff, mo_occ, mo_energy
    hobj = mf.Hessian()
    hobj.grid_response = True
    out = {'mo_coeff': mo_coeff, 'mo_occ': mo_occ, 'mo_energy': mo_energy}
    line = [f'{case}: {mol.natm} atoms, {mol.nao} AOs, {"UKS" if uks else "RKS"} {xc}, XC grid {mf.grids.weights.size}']
    for term in terms:
        t = time.perf_counter()
        c = time.process_time()
        if term == 'xc_gr':
            v = rks_hess._get_exc_deriv2_grid_response(hobj, mo_coeff, mo_occ, a.mem, dms=dm if uks else None)
        elif term == 'nlc_d2':
            if not mf.do_nlc():
                continue
            if uks:
                mo_sf, occ_sf = uks_hess._total_density_orbitals(mo_coeff, mo_occ)
                v = rks_hess._get_enlc_deriv2(hobj, mo_sf, occ_sf, a.mem)
            else:
                v = rks_hess._get_enlc_deriv2(hobj, mo_coeff, mo_occ, a.mem)
        else:
            raise ValueError(term)
        t = time.perf_counter() - t
        c = time.process_time() - c
        out[term] = v
        msg = f'{term} {t:.1f} s (CPU/wall {c / max(t, 1e-9):.1f}), max |value| {abs(v).max():.3e}'
        if a.check:
            msg += f', difference {abs(v - ref[term]).max():.1e}'
        line.append(msg)
    print('; '.join(line), flush=True)
    if a.save:
        numpy.savez(path, **out)
