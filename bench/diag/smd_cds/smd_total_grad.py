'''Single-point SMD gradients with the present libsolvent.so and with an older build: what the error of the
non-electrostatic term's gradient (issue #3618, see cds_grad_check.py) means for the whole gradient.

One SCF per molecule. The part of the gradient that depends on the density is the same for both builds; the solvent's
part is evaluated with each of them.

Usage: smd_total_grad.py --old LIB [--basis def2-tzvpd] [--solvent water] [--fd NAME,NAME] NAME=XYZ[:SPIN] ...
   NAME=XYZ[:SPIN]  a geometry file, or a molecule of cds_small_molecules.py or of bench/molecules.py; SPIN = 2S
   --fd             for these: the component with the largest change against the difference of the total energies of two
                    more SCFs, 1e-3 Bohr to either side
Model: wB97M-V with RIJCOSX and the two-level SCF, as in the search of examples/wb97mv_ts.py.'''
import argparse
import ctypes
import os
import sys
import time
import numpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..')]
from pyscf import df, dft, gto                  # noqa: E402
from pyscf.solvent import smd                   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('mol', nargs='+')
p.add_argument('--old', required=True)
p.add_argument('--basis', default='def2-tzvpd')
p.add_argument('--solvent', default='water')
p.add_argument('--fd', default='')
a = p.parse_args()
NEW, OLD = smd.libsolvent, ctypes.CDLL(os.path.abspath(a.old))


def atoms_of(src):
    if os.path.exists(src):
        return src
    from cds_small_molecules import M
    if src in M:
        return [at for at in gto.format_atom(M[src]) if at[0] != 'X'], 'Bohr'
    import molecules
    return getattr(molecules, src)


def scf(atom, spin, unit='Angstrom', dm=None):
    mol = gto.M(atom=atom, unit=unit, basis=a.basis, spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc='wb97m-v')
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.small_rho_cutoff = 1e-7
    mf = mf.RIJCOSX(auxbasis=df.aug_etb(mol)).SMD()     # the solvent model last
    mf.with_solvent.solvent = a.solvent
    mf.two_level = True
    mf.with_df.grids_level_energy = None
    mf.kernel(dm)
    return mol, mf


print(f'wB97M-V/{a.basis}, RIJCOSX, SMD {a.solvent}; gradients in Eh/Bohr')
print('molecule                  natm   E (Eh)            max|g|     rms g      max|change|  rms change   seconds')
for item in a.mol:
    name, src = item.split('=')
    src, _, spin = src.partition(':')
    atom = atoms_of(src)
    atom, unit = atom if isinstance(atom, tuple) else (atom, 'Angstrom')
    t0 = time.perf_counter()
    mol, mf = scf(atom, int(spin or 0), unit)
    g = mf.nuc_grad_method()
    smd.libsolvent = NEW
    new = g.kernel()
    dm0 = mf.make_rdm1()
    dm = dm0.sum(axis=0) if dm0.ndim == 3 else dm0
    part_new = mf.with_solvent.grad(dm)
    smd.libsolvent = OLD
    part_old = mf.with_solvent.grad(dm)
    smd.libsolvent = NEW
    d = part_old - part_new
    print(f'{name:24s}  {mol.natm:3d}   {mf.e_tot:.8f}{"" if mf.converged else " NOT CONVERGED"}   {abs(new).max():.2e}   '
          f'{numpy.sqrt((new**2).mean()):.2e}   {abs(d).max():.1e}      {numpy.sqrt((d**2).mean()):.1e}      '
          f'{time.perf_counter() - t0:.0f}', flush=True)
    if name in a.fd.split(','):
        i, k = numpy.unravel_index(abs(d).argmax(), d.shape)
        e = []
        for s in (1e-3, -1e-3):
            x = mol.atom_coords()
            x[i, k] += s
            m = mol.copy()
            m.set_geom_(x, unit='B')
            e.append(scf([(m.atom_symbol(j), x[j]) for j in range(m.natm)], int(spin or 0), 'Bohr', dm0)[1].e_tot)
        fd = (e[0] - e[1]) / 2e-3
        print(f'      atom {i} {"xyz"[k]}: difference of the total energies {fd:.7f}; before the fix '
              f'{new[i, k] + d[i, k]:.7f} ({new[i, k] + d[i, k] - fd:+.1e}), with it {new[i, k]:.7f} ({new[i, k] - fd:+.1e})',
              flush=True)
