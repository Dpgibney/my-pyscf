'''The gradient of SMD's non-electrostatic term (CDS: surface tensions times solvent-accessible areas) against finite
differences of its energy, for one or two builds of libsolvent.so. The term depends on the geometry alone, so no SCF
is run, and what is found here is the error of the whole SMD gradient, whatever the functional and the basis.

Written for upstream's issue #3618: DAREAL (lib/solvent/mnsol.F) keeps the derivatives of a circle's vertices in
arrays of 3 x natm, but a circle between two spheres can have up to 2 (natm - 2) vertices. With more than natm + 1 the
arrays run into each other and the gradient is wrong; the energy does not use them.

Usage: cds_grad_check.py [--old LIB] [--new LIB] [--count LIB] [--solvent water] [--jobs 8] [--hessian] XYZ|NAME ...
   --old, --new  two libsolvent.so to compare (default for both: the one of the PySCF tree in PYTHONPATH)
   --count       a build with the common block /DBGPHI/ MAXPHI in DAREAL, the largest number of vertices on a circle
   --hessian     the largest change of the term's second derivatives as well (solvent.hessian.smd.get_cds, which
                 takes them as differences of this gradient)
   NAME          a molecule of bench/molecules.py (CAFFEINE, ...)
Columns: natm; the largest number of vertices; the largest component of the term's gradient (new); the largest error
of the old and of the new gradient against 5-point differences (step 1e-4 Bohr); the largest component of the old
gradient's sum over the atoms, which should be zero. Eh/Bohr (Eh/Bohr^2 for the second derivatives).'''
import argparse
import ctypes
import multiprocessing
import os
import sys
import numpy

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from pyscf import gto                           # noqa: E402
from pyscf.solvent import smd                   # noqa: E402
from pyscf.solvent.hessian import smd as smd_hess  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('geom', nargs='+')
for lib_name in ('--old', '--new', '--count'):
    p.add_argument(lib_name)
p.add_argument('--solvent', default='water')
p.add_argument('--jobs', type=int, default=8)
p.add_argument('--hessian', action='store_true')
a = p.parse_args()
TREE = smd.libsolvent


def load(name):
    return TREE if name is None else ctypes.CDLL(os.path.abspath(name))


def model(geom):
    if os.path.exists(geom):
        atom = geom
    else:
        import molecules
        atom = getattr(molecules, geom)
        atom = atom[0] if isinstance(atom, tuple) else atom
    mol = gto.Mole(atom=atom, basis='sto-3g', verbose=0)
    # the term needs the nuclei only: any spin that goes with the number of electrons will do
    mol.spin = None
    mol.build()
    obj = smd.SMD(mol)
    obj.solvent = a.solvent
    return mol, obj


def check(geom):
    mol, obj = model(geom)
    x0 = mol.atom_coords()
    libs = {'old': load(a.old), 'new': load(a.new)}

    def cds(x, lib):
        mol.set_geom_(x, unit='B')
        smd.libsolvent = lib
        return smd.get_cds_legacy(obj)
    e_old, g_old = cds(x0, libs['old'])
    e_new, g_new = cds(x0, libs['new'])
    nphi = -1
    if a.count:
        cnt = load(a.count)
        maxphi = ctypes.c_int.in_dll(cnt, 'dbgphi_')
        maxphi.value = 0
        cds(x0, cnt)
        nphi = maxphi.value
    fd = numpy.zeros_like(x0)
    h = 1e-4
    for i in range(mol.natm):
        for k in range(3):
            e = []
            for s in (-2, -1, 1, 2):
                x = x0.copy()
                x[i, k] += s * h
                e.append(cds(x, libs['new'])[0])
            fd[i, k] = (e[0] - 8 * e[1] + 8 * e[2] - e[3]) / (12 * h)
    dh = numpy.nan
    if a.hessian:
        mol.set_geom_(x0, unit='B')
        hess = []
        for lib in (libs['old'], libs['new']):
            smd.libsolvent = lib
            hess.append(smd_hess.get_cds(obj))
        dh = abs(hess[0] - hess[1]).max()
    return (geom, mol.natm, nphi, abs(e_old - e_new), abs(g_new).max(), abs(g_old - fd).max(), abs(g_new - fd).max(),
            abs(g_old.sum(axis=0)).max(), abs(g_old - g_new).max(), dh)


if __name__ == '__main__':
    print(f'solvent {a.solvent}; old {a.old or "the tree"}, new {a.new or "the tree"}')
    print(f'{"geometry":42s} natm nphi  max|g_CDS|  err old   err new   |sum old|  max|old-new|' +
          ('  max|dH|' if a.hessian else ''))
    with multiprocessing.get_context('fork').Pool(a.jobs) as pool:
        for r in pool.imap(check, a.geom):
            name = r[0].replace('.xyz', '').split('/')
            name = '/'.join(name[-2:]) if name[-1].startswith('wb97mv_ts') else name[-1]
            flag = '  <== wrong' if r[5] > 1e-7 else ''
            print(f'{name:42s} {r[1]:4d} {r[2]:4d}  {r[4]:.2e}  {r[5]:.1e}  {r[6]:.1e}   {r[7]:.1e}    {r[8]:.1e}' +
                  (f'     {r[9]:.1e}' if a.hessian else '') + (f'  dE {r[3]:.1e}' if r[3] else '') + flag, flush=True)
