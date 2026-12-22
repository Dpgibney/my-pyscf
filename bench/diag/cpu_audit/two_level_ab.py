'''The two-level SCF with and without the reuse of the cheap model's builds and the seeded DIIS of the micro
cycles (scf.two_level.REUSE_BUILDS, SEED_DIIS), in one process: wall time, energy, builds.
Usage: two_level_ab.py XYZ|NAME [--spin N] [--model exact|rijcosx] [--solvent water|none]
                       [--modes off,on,off] [--out DIR] [--basis def2-tzvpd] [--xc wb97m-v]
A mode is "off", "on", "reuse" (no seeds) or "seedN".'''
import argparse, gc, os, re, time
import numpy
from pyscf import gto, dft, df, lib
from pyscf.scf import two_level
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--solvent', default='water')
p.add_argument('--model', default='exact'); p.add_argument('--xc', default='wb97m-v')
p.add_argument('--modes', default='off,on'); p.add_argument('--out', default='.')
a = p.parse_args()
atom = getattr(molecules, a.mol.upper(), None) or a.mol
os.makedirs(a.out, exist_ok=True)

def make_mf(mol):
    mf = (dft.UKS if a.spin else dft.RKS)(mol, xc=a.xc)
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.small_rho_cutoff = 1e-7
    if a.model == 'rijcosx':
        mf = mf.RIJCOSX(auxbasis=df.aug_etb(mol))
    if a.solvent != 'none':
        mf = mf.SMD()
        mf.with_solvent.solvent = a.solvent
    mf.two_level = True
    return mf

first = None
for k, mode in enumerate(a.modes.split(',')):
    out = os.path.join(a.out, f'pyscf_{k}_{mode}.out')
    mol = gto.M(atom=atom, basis=a.basis, charge=a.charge, spin=a.spin, verbose=4, output=out)
    if k == 0:
        print(f'{mol.natm} atoms, {mol.nao} AOs, {"UKS" if a.spin else "RKS"} {a.xc}/{a.basis}, solvent {a.solvent}, '
              f'model {a.model}, {lib.num_threads()} threads, max_memory {mol.max_memory} MB', flush=True)
    reuse = mode != 'off'
    seed = 0 if mode in ('off', 'reuse') else (int(mode[4:]) if mode.startswith('seed') else two_level.SEED_DIIS)
    mf = make_mf(mol)
    t = time.perf_counter()
    with lib.temporary_env(two_level, REUSE_BUILDS=reuse, SEED_DIIS=seed):
        e = mf.kernel()
    t = time.perf_counter() - t
    dm = numpy.asarray(mf.make_rdm1())
    mol.stdout.flush()
    text = open(out).read()
    m = re.search(r'two-level SCF: (\d+) Fock builds of the model, (\d+) of the cheap one after its SCF of (\d+) cycles', text)
    cheap = re.search(r'two-level SCF: the cheap model, \d+ cycles\s+=\s+[\d.]+ sec, wall time\s+([\d.]+) sec', text)
    msg = (f'{mode:6s} {t:7.1f} s  E = {e:.12f}  converged {mf.converged}  model builds {m.group(1)}, cheap builds '
           f'{m.group(2)} after {m.group(3)} cycles ({cheap.group(1) if cheap else "?"} s)')
    if first is None:
        first = (e, dm)
    else:
        msg += f'  E - first {e - first[0]:+.2e}, max |dD| {abs(dm - first[1]).max():.1e}'
    print(msg, flush=True)
    mf = dm = None
    gc.collect()
