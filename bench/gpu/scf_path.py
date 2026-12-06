"""The SCFs of a saddle-point search again (node1): the model of examples/wb97mv_ts_gpu.py (its make_mf) along the
first geometries of a finished search, read from that run's output file (the "New geometry" blocks that the
optimizer writes at verbose 4), as the search runs them: the SCF at the first geometry, then a scanner from one
geometry to the next, each SCF from what the scanner holds. Prints for each SCF its time, the number of the model's
own Fock builds, the cycles of the cheap model's SCF and its builds after that, and the energy; then the totals of
the SCFs after the first two (the start SCF and the scanner's repeat of it). --mfset NAME=VALUE sets an attribute
of the model (two_level_confirm=False, diis_space=16), --scanset one of the scanner (scanner_extrapolation=1, with
bench/gpu/scanner_extrapolation.diff applied to the tree): to compare ways of running the same SCFs without a search
for each.
Usage: scf_path.py --out RUN/wb97mv_ts_gpu.out [--steps 8] [--mol FILE.xyz] [--charge 0] [--spin 0]
                   [--basis def2-tzvpd] [--smd] [--mfset NAME=VALUE ...] [--scanset NAME=VALUE ...] [--label NAME]"""
import argparse
import ast
import os
import re
import sys
import time
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import ts_example  # noqa: E402
import numpy  # noqa: E402
import cupy  # noqa: E402
import gpu4pyscf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--steps', type=int, default=8)
ap.add_argument('--mol', default=None)
ap.add_argument('--charge', type=int, default=0)
ap.add_argument('--spin', type=int, default=0)
ap.add_argument('--basis', default='def2-tzvpd')
ap.add_argument('--smd', action='store_true')
ap.add_argument('--mfset', action='append', default=[])
ap.add_argument('--scanset', action='append', default=[])
ap.add_argument('--label', default='')
args = ap.parse_args()


def geometries(path):
    '''The geometries (Angstrom) of the "New geometry" blocks of an output file'''
    line_re = re.compile(r'^\s*\d+\s+([A-Za-z]+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+AA\b')
    out, cur = [], None
    for line in open(path):
        if line.startswith('New geometry'):
            cur = []
            out.append(cur)
            continue
        if cur is not None:
            m = line_re.match(line)
            if m:
                cur.append((m.group(1), [float(x) for x in m.group(2, 3, 4)]))
            else:
                cur = None
    return [g for g in out if g]


def set_attrs(obj, specs):
    for spec in specs:
        name, value = spec.split('=', 1)
        setattr(obj, name, ast.literal_eval(value))


def sync():
    cupy.cuda.Device().synchronize()


geoms = geometries(args.out)[:args.steps]
head, _ = ts_example.edited(mol=args.mol, charge=args.charge, spin=args.spin, basis=args.basis, smd=args.smd)
ns = ts_example.definitions(head)
mol = ns['mol']
mol.output = None
mol.stdout = open('scf_path.out', 'w')
mol.set_geom_([(s, x) for s, x in geoms[0]], unit='Angstrom')
mf = ns['make_mf'](mol)
set_attrs(mf, args.mfset)
print(f'{os.path.dirname(gpu4pyscf.__file__)}: {args.label} {args.out}, {len(geoms)} geometries, natm {mol.natm}, '
      f'nao {mol.nao}, mfset {args.mfset}, scanset {args.scanset}')


def report(k, obj, t, e):
    counts = getattr(obj, '_two_level_counts', (0, 0))
    print(f'  SCF {k:2d}: {t:6.2f} s  {obj.cycles} of the model, {counts[0]:2d} cycles of the cheap SCF, '
          f'{counts[1]:2d} cheap builds after it  E= {e:.10f}')
    sys.stdout.flush()
    return t, obj.cycles, counts[0], counts[1]


sync()
t0 = time.perf_counter()
e = mf.kernel()
sync()
rows = [report(0, mf, time.perf_counter() - t0, e)]
scanner = mf.as_scanner()
set_attrs(scanner, args.scanset)
energies = []
for k, geom in enumerate(geoms):
    molk = mol.set_geom_([(s, x) for s, x in geom], unit='Angstrom', inplace=False)
    sync()
    t0 = time.perf_counter()
    e = scanner(molk)
    sync()
    rows.append(report(k + 1, scanner, time.perf_counter() - t0, e))
    energies.append(e)
    assert scanner.converged
later = numpy.array(rows[2:])
if len(later):
    print(f'  {len(later)} SCFs after the first two: {later[:, 0].sum():.1f} s ({later[:, 0].mean():.2f} s each), '
          f'{int(later[:, 1].sum())} of the model, {int(later[:, 2].sum())} cycles of the cheap SCF, '
          f'{int(later[:, 3].sum())} cheap builds after it')
numpy.save('energies.npy', numpy.array(energies))
