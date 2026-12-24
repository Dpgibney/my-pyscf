'''The seminumerical K of the RIJCOSX model (the mixed-range build of wB97M-V: c_full K + c_lr K_LR in one pass) by
its grid level and its screening thresholds: the time of a build, and how far its K and the K of a change of the
density are from those of the SCF's own settings (level 1, sgx_tol_pair 1e-9, energy tolerance 1e-13). What a cheap
model of the two-level SCF with a cheaper K would cost and lose: its micro cycles use K of the change of the
density, so the error of that change between occupied and virtual orbitals is what the confirming build then sees.
Usage: k_build_scan.py XYZ|NAME --load PREFIX [--charge 0] [--spin 0] [--basis def2-tzvpd] [--mix 0.02]
           [--settings 1:1e-9:auto,0:1e-9:auto,...]
  --settings   comma-separated LEVEL:PAIR_TOL:ENERGY_TOL (ENERGY_TOL 'auto' = direct_scf_tol 1e-13); the first is the
               reference
  --mix E      the change of the density: every occupied orbital takes E of a random combination of the virtual ones
Nothing in the tree is changed.'''
import argparse, time
import numpy
import pyscf
from pyscf import gto, dft, df, lib
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--load', required=True)
p.add_argument('--mix', type=float, default=0.02); p.add_argument('--out', default='.')
p.add_argument('--settings', default='1:1e-9:auto,0:1e-9:auto,1:1e-8:auto,1:1e-7:auto,1:1e-9:1e-11,1:1e-9:1e-9,'
                                     '1:1e-7:1e-9,0:1e-7:1e-9,2:1e-9:auto')
a = p.parse_args()
T0 = time.perf_counter()


def say(msg):
    print(f'>>> [{time.perf_counter() - T0:7.1f} s, {lib.current_memory()[0] / 1e3:5.1f} GB] {msg}', flush=True)


mol = gto.M(atom=getattr(molecules, a.mol, a.mol), basis=a.basis, charge=a.charge, spin=a.spin, verbose=0)
z = numpy.load(a.load + '.npz')
mo_coeff, mo_occ = z['mo_coeff'], z['mo_occ']
unrestricted = mo_coeff.ndim == 3
cs = mo_coeff if unrestricted else mo_coeff[None]
os_ = mo_occ if unrestricted else mo_occ[None]
s = mol.intor('int1e_ovlp')
rng = numpy.random.default_rng(0)
mixed = []
for c, o in zip(cs, os_):
    occ, vir = c[:, o > 0], c[:, o == 0]
    r = rng.normal(size=(vir.shape[1], occ.shape[1]))
    r *= a.mix / numpy.linalg.norm(r, axis=0)
    cn = occ + vir @ r
    w, v = numpy.linalg.eigh(cn.T @ s @ cn)
    mixed.append((cn @ (v / numpy.sqrt(w)) @ v.T, vir))


def density(orbs, occs):
    return numpy.asarray([(c * o[o > 0]) @ c.T for c, o in zip(orbs, occs)])


dm = density([c[:, o > 0] for c, o in zip(cs, os_)], os_)
dm2 = density([m[0] for m in mixed], os_)
if not unrestricted:
    dm, dm2 = dm[0], dm2[0]
ni = dft.numint.NumInt()
omega, alpha, hyb = ni.rsh_and_hybrid_coeff('wb97m-v', spin=mol.spin)
say(f'pyscf {pyscf.__file__}, {lib.num_threads()} threads; {mol.natm} atoms, {mol.nao} AOs, '
    f'{"UKS" if unrestricted else "RKS"}; K = {hyb} K + {alpha - hyb} K_LR(omega {omega}); the change of the density: '
    f'norm {numpy.linalg.norm(dm2 - dm):.3g}')


def ov_norm(k):
    '''The norm of a K matrix (or a difference of two) between the mixed occupied orbitals and the virtual ones'''
    ks = k if unrestricted else k[None]
    return numpy.sqrt(sum(numpy.linalg.norm(vir.T @ kk @ occ)**2 for kk, (occ, vir) in zip(ks, mixed)))


ref = None
rows = []
for setting in a.settings.split(','):
    level, ptol, etol = setting.split(':')
    mf = (dft.UKS if unrestricted else dft.RKS)(mol, xc='wb97m-v').RIJCOSX(auxbasis=df.aug_etb(mol))
    w = mf.with_df
    w.grids_level_i = w.grids_level_f = int(level)
    w.grids_level_energy = None
    w.sgx_tol_pair = float(ptol)
    if etol != 'auto':
        w.sgx_tol_energy = float(etol)
    mf.build()
    ks, ts = [], []
    for d in (dm, dm2):
        mf._nsteps_direct = 0
        t = time.perf_counter()
        k = mf.get_jk_mixed_range(mol, d, 1, omega, hyb, alpha - hyb, with_j=False)[1]
        ts.append(time.perf_counter() - t)
        ks.append(numpy.asarray(k))
    npts = w.grids.weights.size
    if ref is None:
        ref = ks
    dk = ks[1] - ks[0]
    dref = ref[1] - ref[0]
    rows.append((setting, npts, ts[1], abs(ks[0] - ref[0]).max(), ov_norm(ks[0] - ref[0]), ov_norm(dk - dref),
                 ov_norm(dref)))
    say(f'level {level}, pair tolerance {ptol}, energy tolerance {etol}: {npts} points, K build {ts[0]:.1f} s (the first, '
        f'with its setup) and {ts[1]:.1f} s; K - reference: largest element {rows[-1][3]:.2e}, occupied-virtual norm '
        f'{rows[-1][4]:.2e}; K of the change - reference: occupied-virtual norm {rows[-1][5]:.2e} of {rows[-1][6]:.2e} '
        f'({rows[-1][5] / rows[-1][6]:.1e})')
    mf = w = None
say('summary: setting (level:pair tolerance:energy tolerance), points, seconds per build, K error (occupied-virtual), '
    'error of the K of the change, its ratio to that change')
for r in rows:
    print(f'    {r[0]:18s} {r[1]:8d} {r[2]:7.1f}  {r[4]:.2e}  {r[5]:.2e}  {r[5] / r[6]:.1e}', flush=True)
say(f'total {time.perf_counter() - T0:.0f} s')
