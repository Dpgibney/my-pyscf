'''Could a geometry near the systems we worked with have hit upstream's issue #3618 (see cds_grad_check.py)? Random
distortions of each, the gradient of SMD's non-electrostatic term from two builds of libsolvent.so, and the number of
vertices on a circle. No SCF.

Usage: cds_distorted.py --old LIB [--new LIB] --count LIB [--jobs 8] [-n 3000] [--sigma .05,.1,.2] NAME=XYZ ...
   --count   a build with count_vertices.patch
   XYZ       a geometry file, or a molecule of bench/molecules.py; above 40 atoms a fifth of the geometries is run
Columns: natm; the width of the distortions (A, per coordinate); geometries; the largest number of vertices; the
geometries with more than natm + 1 of them (where the arrays overrun); those at which the two gradients differ; how
many of these have a sphere inside another one (a hydrogen within 0.5 A of a carbon: the routine leaves a counter
unset there, a separate flaw that both builds have); the largest difference (Eh/Bohr).'''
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

p = argparse.ArgumentParser()
p.add_argument('mol', nargs='+')
p.add_argument('--old', required=True)
p.add_argument('--new')
p.add_argument('--count', required=True)
p.add_argument('--jobs', type=int, default=8)
p.add_argument('-n', type=int, default=3000)
p.add_argument('--sigma', default='.05,.1,.2')
a = p.parse_args()
ANG = 0.529177
TREE = smd.libsolvent


def ptr(v):
    return v.ctypes.data_as(ctypes.c_void_p)


def run(job):
    name, geom, sigma = job
    old, cnt = (ctypes.CDLL(os.path.abspath(f)) for f in (a.old, a.count))
    new = ctypes.CDLL(os.path.abspath(a.new)) if a.new else TREE
    maxphi = ctypes.c_int.in_dll(cnt, 'dbgphi_')
    if not os.path.exists(geom):
        import molecules
        geom = getattr(molecules, geom)
    mol = gto.Mole(atom=geom, basis='sto-3g', verbose=0)
    mol.spin = None
    mol.build()
    obj = smd.SMD(mol)
    obj.solvent = 'water'
    n = a.n if mol.natm < 40 else a.n // 5
    # the radii of the spheres, with the solvent's 0.4 A (Angstrom)
    r = numpy.zeros(mol.natm)
    z = numpy.array(mol.atom_charges(), dtype=numpy.int32)
    new.vdwrad_(ptr(r), ptr(z), ctypes.byref(ctypes.c_int(mol.natm)), ctypes.byref(ctypes.c_double(.4)))
    x0 = mol.atom_coords()
    rng = numpy.random.default_rng(1)
    most = over = differ = inside = 0
    worst = 0.
    for i in range(n):
        x = x0 + rng.normal(scale=sigma / ANG, size=x0.shape)
        mol.set_geom_(x, unit='B')
        g = []
        maxphi.value = 0
        for lib in (old, new, cnt):
            smd.libsolvent = lib
            g.append(smd.get_cds_legacy(obj)[1])
        most = max(most, maxphi.value)
        over += maxphi.value > mol.natm + 1
        d = abs(g[0] - g[1]).max()
        if d > 0:
            differ += 1
            dist = numpy.linalg.norm(x[:, None] - x[None], axis=2) * ANG
            dist[numpy.diag_indices(mol.natm)] = 99
            inside += bool((dist < abs(r[:, None] - r[None])).any())
            worst = max(worst, d)
    return name, mol.natm, sigma, n, most, over, differ, inside, worst


if __name__ == '__main__':
    jobs = [(*m.split('=', 1), float(s)) for m in a.mol for s in a.sigma.split(',')]
    print('system                      natm  sigma  geometries  most vertices  above natm+1  differing  (sphere inside)  max|old-new|')
    with multiprocessing.get_context('fork').Pool(a.jobs) as pool:
        for r in pool.imap(run, jobs):
            print('%-27s %4d   %.2f     %6d        %3d          %5d        %5d        %5d          %.1e' % r, flush=True)
