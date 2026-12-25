'''Which small molecules does upstream's issue #3618 touch (the gradient of SMD's non-electrostatic term, see
cds_grad_check.py)? Idealized geometries of common small molecules, each with N random distortions of 0.02 A, the
gradient of two libsolvent.so builds at each. No SCF.

Usage: cds_small_molecules.py OLD_LIB NEW_LIB [--solvent water] [-n 500]
Columns: natm; the share of the distorted geometries at which the two gradients differ; the largest difference of a
component at the idealized geometry and over all of them; at the worst one, the error of both gradients against
differences of the energy (Eh/Bohr). For comparison: geomeTRIC's default convergence criterion for the largest
component of the gradient is 4.5e-4 Eh/Bohr.'''
import argparse
import ctypes
import os
import numpy
from pyscf import gto
from pyscf.solvent import smd

CH3 = '; H 1 1.09 2 {a}; H 1 1.09 2 {a} 3 120; H 1 1.09 2 {a} 3 -120'
M = {
    'CH4': 'C; H 1 1.087; H 1 1.087 2 109.47; H 1 1.087 2 109.47 3 120; H 1 1.087 2 109.47 3 -120',
    'CH3 radical': 'C; H 1 1.078; H 1 1.078 2 120; H 1 1.078 2 120 3 180',
    'CH3F': 'C; F 1 1.383' + CH3.format(a=108.8),
    'CH3Cl': 'C; Cl 1 1.785' + CH3.format(a=108.4),
    'CH3Br': 'C; Br 1 1.934' + CH3.format(a=107.7),
    'CH3OH': 'C; O 1 1.42' + CH3.format(a=109.5) + '; H 2 0.96 1 108.0 3 180',
    'CH3O radical': 'C; O 1 1.37' + CH3.format(a=110.0),
    'CH3SH': 'C; S 1 1.82' + CH3.format(a=109.5) + '; H 2 1.34 1 96.5 3 180',
    'CH3NH2': 'C; N 1 1.47' + CH3.format(a=110.5) + '; H 2 1.01 1 110.3 3 60; H 2 1.01 1 110.3 3 -60',
    'CH3PH2': 'C; P 1 1.86' + CH3.format(a=109.8) + '; H 2 1.42 1 97.0 3 45; H 2 1.42 1 97.0 3 -45',
    'CH3SiH3': 'C; Si 1 1.87' + CH3.format(a=111.0) + ''.join(f'; H 2 1.48 1 110.5 3 {d}' for d in (60, 180, -60)),
    'CH3CN': 'C; C 1 1.46' + CH3.format(a=109.8) + '; X 2 1.0 1 90 3 0; N 2 1.16 6 90 1 180',
    'CH3CHO': 'C; C 1 1.50' + CH3.format(a=110.0) + '; O 2 1.21 1 124.0 3 0; H 2 1.11 1 115.0 3 180',
    'CH3NO2': 'C; N 1 1.49' + CH3.format(a=107.0) + '; O 2 1.22 1 117.4 3 90; O 2 1.22 1 117.4 3 -90',
    'C2H6 staggered': 'C; C 1 1.53' + CH3.format(a=111.2) + ''.join(f'; H 2 1.09 1 111.2 3 {d}' for d in (60, 180, -60)),
    'C2H6 eclipsed': 'C; C 1 1.54' + CH3.format(a=111.6) + ''.join(f'; H 2 1.09 1 111.6 3 {d}' for d in (0, 120, -120)),
    'C2H5 radical': 'C; C 1 1.49' + CH3.format(a=111.5) + '; H 2 1.08 1 120.8 3 90; H 2 1.08 1 120.8 3 -90',
    'C2H5F': 'C; C 1 1.51' + CH3.format(a=110.3) + '; F 2 1.39 1 109.7 3 180; H 2 1.09 1 111.5 3 60; H 2 1.09 1 111.5 3 -60',
    'C2H5OH': 'C; C 1 1.51' + CH3.format(a=110.3) +
              '; O 2 1.43 1 107.8 3 180; H 2 1.09 1 110.3 3 60; H 2 1.09 1 110.3 3 -60; H 6 0.96 2 108.5 1 180',
    'CH3OCH3': 'C; O 1 1.41' + CH3.format(a=109.5) + '; C 2 1.41 1 111.5 3 180' +
               ''.join(f'; H 6 1.09 2 109.5 1 {d}' for d in (180, 60, -60)),
    'CH3SCH3': 'C; S 1 1.80' + CH3.format(a=109.5) + '; C 2 1.80 1 98.9 3 180' +
               ''.join(f'; H 6 1.09 2 109.5 1 {d}' for d in (180, 60, -60)),
    'C3H8': 'C; C 1 1.53' + CH3.format(a=111.0) + '; C 2 1.53 1 112.0 3 180; H 2 1.09 1 109.4 3 60; H 2 1.09 1 109.4 3 -60' +
            ''.join(f'; H 6 1.09 2 111.0 1 {d}' for d in (180, 60, -60)),
    'N2H4': 'N; N 1 1.45; H 1 1.02 2 106; H 1 1.02 2 112 3 118; H 2 1.02 1 106 3 90; H 2 1.02 1 112 5 118',
    'H2O2': 'O; O 1 1.45; H 1 0.96 2 100; H 2 0.96 1 100 3 112',
    'NH3': 'N; H 1 1.012; H 1 1.012 2 106.7; H 1 1.012 2 106.7 3 114.0',
    'H2O dimer': 'O 0 0 0; H 0.96 0 0; H -0.24 0.93 0; O 2.91 0 0; H 3.2 0.45 0.76; H 3.2 0.45 -0.76',
    'C2H4': 'C; C 1 1.33' + '; H 1 1.09 2 121.5; H 1 1.09 2 121.5 3 180; H 2 1.09 1 121.5 3 0; H 2 1.09 1 121.5 3 180',
    'CF4': 'C; F 1 1.32; F 1 1.32 2 109.47; F 1 1.32 2 109.47 3 120; F 1 1.32 2 109.47 3 -120',
    'C2F6': 'C; C 1 1.55; F 1 1.33 2 109.8; F 1 1.33 2 109.8 3 120; F 1 1.33 2 109.8 3 -120' +
            ''.join(f'; F 2 1.33 1 109.8 3 {d}' for d in (60, 180, -60)),
}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('old')
    p.add_argument('new')
    p.add_argument('--solvent', default='water')
    p.add_argument('-n', type=int, default=500)
    a = p.parse_args()
    old, new = (ctypes.CDLL(os.path.abspath(f)) for f in (a.old, a.new))
    print(f'solvent {a.solvent}, {a.n} distortions of 0.02 A each')
    print('molecule          natm  geometries wrong  idealized geometry  worst geometry  there against the energy: old, new')
    for name, atom in M.items():
        # without the dummy atom that the Z-matrix of a linear group needs
        atoms = [at for at in gto.format_atom(atom) if at[0] != 'X']
        mol = gto.Mole(atom=atoms, unit='Bohr', basis='sto-3g', verbose=0)
        mol.spin = None
        mol.build()
        obj = smd.SMD(mol)
        obj.solvent = a.solvent
        x0 = mol.atom_coords()
        rng = numpy.random.default_rng(1)

        def cds(x, lib):
            mol.set_geom_(x, unit='B')
            smd.libsolvent = lib
            return smd.get_cds_legacy(obj)
        d = []
        geoms = [x0 + (rng.normal(scale=.02 / 0.529177, size=x0.shape) if i else 0) for i in range(a.n + 1)]
        for x in geoms:
            d.append(abs(cds(x, old)[1] - cds(x, new)[1]).max())
        d = numpy.array(d)
        # at the worst geometry: both gradients against 5-point differences of the energy (step 1e-4 Bohr)
        x = geoms[d.argmax()]
        fd = numpy.zeros_like(x)
        for i, k in numpy.ndindex(x.shape):
            e = []
            for s in (-2, -1, 1, 2):
                y = x.copy()
                y[i, k] += s * 1e-4
                e.append(cds(y, new)[0])
            fd[i, k] = (e[0] - 8 * e[1] + 8 * e[2] - e[3]) / 12e-4
        err = [abs(cds(x, lib)[1] - fd).max() for lib in (old, new)]
        print(f'{name:16s}  {mol.natm:3d}        {100 * (d[1:] > 0).mean():5.1f} %      {d[0]:.1e}         {d.max():.1e}'
              f'         {err[0]:.1e}   {err[1]:.1e}', flush=True)
