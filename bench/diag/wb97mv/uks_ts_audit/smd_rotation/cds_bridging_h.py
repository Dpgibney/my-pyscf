'''The second derivatives of SMD's non-electrostatic term (CDS: surface tensions times solvent-accessible areas) for
one atom, at several geometries of one molecule. They depend on the geometry alone, so no SCF is run. PySCF takes
them by finite differences of the analytic CDS gradient (solvent.hessian.smd.get_cds, steps of 1e-4 Bohr).

Written for the hydrogen between the two carbons of CH3 + CH4 at its saddle point: on the C...C axis its sphere is
covered by those of the carbons and the term does not see it move, up to 0.021 A off the axis. There the term's
gradient sets in abruptly: its curvature for the hydrogen's motion across the axis is -0.125 Eh/Bohr^2 at 0.022 A,
-0.037 at 0.025 A and -0.016 at 0.030 A, where the whole gas-phase Hessian has +0.056 for the same motion (the
carbons held). Results: bench/results/sgx-deriv/ch3_ch4_smd_cds.txt.

Usage: cds_bridging_h.py [--atom 0] [--axis 1,2] [--scan] [--offsets] XYZ [XYZ ...]
   --atom     the atom whose block is printed (0-based)
   --axis     two atoms: the block is given along the line through them and in two directions across it
   --scan     for the last geometry: the CDS gradient on the atom as it moves across the axis, to tell a curvature
              of the term from noise in the finite differences
   --offsets  for the first geometry: the atom moved across the line by 0 to 0.05 A, the CDS energy, its gradient
              on the atom and its curvature there (the gradient's difference over 2e-4 Bohr) at each'''
import argparse
import numpy
from pyscf import gto, dft
from pyscf.solvent import smd
from pyscf.solvent.grad import smd as smd_grad
from pyscf.solvent.hessian import smd as smd_hess

p = argparse.ArgumentParser()
p.add_argument('xyz', nargs='+'); p.add_argument('--atom', type=int, default=0); p.add_argument('--axis', default='1,2')
p.add_argument('--solvent', default='water'); p.add_argument('--spin', type=int, default=1)
p.add_argument('--scan', action='store_true'); p.add_argument('--offsets', action='store_true')
a = p.parse_args()
i, j = (int(x) for x in a.axis.split(','))


def model(xyz):
    # the basis and the functional play no part in the CDS term
    mol = gto.M(atom=xyz, basis='sto-3g', spin=a.spin, verbose=0)
    mf = dft.UKS(mol, xc='pbe').SMD()
    mf.with_solvent.solvent = a.solvent
    return mol, mf.with_solvent


def frame(x):
    ax = x[i] - x[j]
    ax /= numpy.linalg.norm(ax)
    p1 = numpy.cross(ax, [0, 1, 0] if abs(ax[1]) < .9 else [1, 0, 0])
    p1 /= numpy.linalg.norm(p1)
    return ax, p1, numpy.cross(ax, p1)


print(f'CDS second derivatives of atom {a.atom} with itself, along the line of atoms {i} and {j} and across it '
      f'(Eh/Bohr^2), solvent {a.solvent}')
for f in a.xyz:
    mol, smdobj = model(f)
    x = mol.atom_coords()
    u, v = x[i] - x[a.atom], x[j] - x[a.atom]
    angle = numpy.degrees(numpy.arccos(u.dot(v) / numpy.linalg.norm(u) / numpy.linalg.norm(v)))
    h = smd_hess.get_cds(smdobj)
    ax, p1, p2 = frame(x)
    hb = h[a.atom, a.atom]
    off = numpy.linalg.norm(numpy.cross(x[a.atom] - x[j], ax)) * 0.529177
    print(f'{f.split("/")[-1]}: angle {i}-{a.atom}-{j} {angle:.2f} deg, atom {a.atom} {off:.4f} A off the line; '
          f'along {ax.dot(hb).dot(ax):+.2e}, across {p1.dot(hb).dot(p1):+.2e} and {p2.dot(hb).dot(p2):+.2e}; '
          f'largest element of the whole matrix {abs(h).max():.2e}')
if a.scan:
    x0 = mol.atom_coords()
    ax, p1, p2 = frame(x0)
    k = numpy.argmax([abs(p1.dot(hb).dot(p1)), abs(p2.dot(hb).dot(p2))])
    d = (p1, p2)[k]
    print(f'{a.xyz[-1].split("/")[-1]}: the CDS gradient on atom {a.atom} along the direction across the line with the '
          'larger curvature, as the atom moves along it:')
    for dx in (-2e-3, -1e-3, -2e-4, -1e-4, 0, 1e-4, 2e-4, 1e-3, 2e-3):
        x = x0.copy()
        x[a.atom] += dx * d
        mol.set_geom_(x, unit='B')
        smdobj.reset(mol)
        print(f'   {dx:+.0e} Bohr: {smd_grad.get_cds(smdobj)[a.atom].dot(d):+.9e} Eh/Bohr')
if a.offsets:
    mol, smdobj = model(a.xyz[0])
    x0 = mol.atom_coords()
    ax, p1, p2 = frame(x0)
    # start on the line itself
    x0[a.atom] = x0[j] + ax * (x0[a.atom] - x0[j]).dot(ax)

    def at(dx):
        x = x0.copy()
        x[a.atom] += dx * p1
        mol.set_geom_(x, unit='B')
        smdobj.reset(mol)
        e, g = smd.get_cds_legacy(smdobj)       # the energy and its analytic gradient, as smd_grad.get_cds
        return e, g[a.atom].dot(p1)
    e0 = at(0.)[0]
    print(f'{a.xyz[0].split("/")[-1]}: atom {a.atom} moved across the line of atoms {i} and {j} from a point on it:')
    print('   offset (A)   E_CDS - E_CDS(0) (Eh)   gradient on the atom (Eh/Bohr)   curvature (Eh/Bohr^2)')
    for off in (0., .005, .010, .015, .018, .020, .021, .022, .023, .025, .030, .040, .050):
        dx = off / 0.529177
        e, g = at(dx)
        print(f'   {off:.3f}        {e - e0:+.3e}               {g:+.3e}                       '
              f'{(at(dx + 1e-4)[1] - at(dx - 1e-4)[1]) / 2e-4:+.2e}')
