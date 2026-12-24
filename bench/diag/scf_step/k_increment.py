'''The seminumerical K of a change of the density against a full build, by the size of the change and the pair
tolerance: what an incremental build would cost and lose where the SCF builds K in full. Near convergence (the last
change of the energy under 1000 conv_tol, which for the cheap model of the two-level SCF is 1e-4 Eh) the SGX object
builds every K in full (sgx.sgx._SGXHF.with_full_dm), and the micro cycles of the two-level SCF do the same, so the
last cycles of the cheap SCF and all micro cycles pay a full build for a density that has hardly moved. For each
change: the full build of the new density, then the build of the change alone as the SCF's incremental path makes
it (the full density for the screening, sgx_tol_pair lowered to PAIR_TOL), and the difference of K[D] + K[dD] from
the full K[D + dD]: its norm between occupied and virtual orbitals against that of the change of K, and the energy
0.5 tr (K_inc - K_full) (D + dD).
Usage: k_increment.py XYZ|NAME --load PREFIX [--charge 0] [--spin 0] [--basis def2-tzvpd] [--level 1]
           [--mix 6e-3,6e-4,6e-5] [--pair-tols 1e-9,1e-11,1e-13]
  --mix E,...   the changes of the density: every occupied orbital takes E of a random combination of the virtual ones
Nothing in the tree is changed.'''
import argparse, time
import numpy
import pyscf
from pyscf import gto, dft, df, lib
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--load', required=True)
p.add_argument('--level', type=int, default=1); p.add_argument('--out', default='.')
p.add_argument('--mix', default='6e-3,6e-4,6e-5'); p.add_argument('--pair-tols', default='1e-9,1e-11,1e-13')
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


def density(orbs):
    d = numpy.asarray([(c * o[o > 0]) @ c.T for c, o in zip(orbs, os_)])
    return d if unrestricted else d[0]


def mixed_orbitals(e, seed):
    rng = numpy.random.default_rng(seed)
    out = []
    for c, o in zip(cs, os_):
        occ, vir = c[:, o > 0], c[:, o == 0]
        r = rng.normal(size=(vir.shape[1], occ.shape[1]))
        r *= e / numpy.linalg.norm(r, axis=0)
        cn = occ + vir @ r
        w, v = numpy.linalg.eigh(cn.T @ s @ cn)
        out.append(cn @ (v / numpy.sqrt(w)) @ v.T)
    return out


occs = [c[:, o > 0] for c, o in zip(cs, os_)]
virs = [c[:, o == 0] for c, o in zip(cs, os_)]
dm = density(occs)
ni = dft.numint.NumInt()
omega, alpha, hyb = ni.rsh_and_hybrid_coeff('wb97m-v', spin=mol.spin)
mf = (dft.UKS if unrestricted else dft.RKS)(mol, xc='wb97m-v').RIJCOSX(auxbasis=df.aug_etb(mol))
w = mf.with_df
w.grids_level_i = w.grids_level_f = a.level
w.grids_level_energy = None
mf.build()
say(f'pyscf {pyscf.__file__}, {lib.num_threads()} threads; {mol.natm} atoms, {mol.nao} AOs, '
    f'{"UKS" if unrestricted else "RKS"}; K = {hyb} K + {alpha - hyb} K_LR(omega {omega}) on SGX level {a.level}, '
    f'sgx_tol_pair {w.sgx_tol_pair}, direct_scf_tol {mf.direct_scf_tol}')


def kbuild(d, full=None, pair_tol=None):
    '''K of d: a full build, or (full = the density that d is a change towards) the incremental one of the SCF with
    its pair tolerance lowered to pair_tol (get_jk: min(sgx_tol_pair, 0.01 |last change of the energy|))'''
    w._full_dm = full
    mf._sgx_ehist = [0., 100. * pair_tol] if pair_tol is not None else []
    t = time.perf_counter()
    try:
        k = mf.get_jk_mixed_range(mol, d, 1, omega, hyb, alpha - hyb, with_j=False)[1]
    finally:
        w._full_dm = None
        mf._sgx_ehist = []
    return numpy.asarray(k), time.perf_counter() - t


def ov_norm(k, orbs):
    ks = k if unrestricted else k[None]
    return numpy.sqrt(sum(numpy.linalg.norm(v.T @ kk @ o)**2 for kk, o, v in zip(ks, orbs, virs)))


k0, t = kbuild(dm)
say(f'K of the density, with the setup of the first build: {t:.1f} s')
k0, t0 = kbuild(dm)
say(f'K of the density, a full build: {t0:.1f} s')
rows = []
for i, e in enumerate(float(x) for x in a.mix.split(',')):
    orbs = mixed_orbitals(e, i)
    dm2 = density(orbs)
    ddm = dm2 - dm
    kfull, tfull = kbuild(dm2)
    dk = kfull - k0
    nrm = ov_norm(dk, orbs)
    say(f'mix {e:g}: norm of the change of the density {numpy.linalg.norm(ddm):.3g} (largest element '
        f'{abs(ddm).max():.2e}); the full build of the new density {tfull:.1f} s; the change of K between occupied and '
        f'virtual orbitals: norm {nrm:.3e}')
    for ptol in (float(x) for x in a.pair_tols.split(',')):
        kinc, tinc = kbuild(ddm, full=dm2, pair_tol=ptol)
        err = k0 + kinc - kfull
        de = .5 * (err * dm2.swapaxes(-1, -2)).sum()
        if not unrestricted:
            de *= .5
        rows.append((e, ptol, tfull, tinc, ov_norm(err, orbs), nrm, de))
        say(f'    incremental, pair tolerance {ptol:g}: {tinc:.1f} s ({tinc / tfull:.2f} of the full build); K[D] + K[dD] - '
            f'K[D + dD]: occupied-virtual norm {rows[-1][4]:.2e} ({rows[-1][4] / nrm:.1e} of the change), largest element '
            f'{abs(err).max():.2e}, energy {de:+.2e} Eh')
say('summary: mix, pair tolerance, full build (s), incremental (s), ratio, occupied-virtual error, its ratio to the '
    'change of K, energy error (Eh)')
for r in rows:
    print(f'    {r[0]:8g} {r[1]:8g} {r[2]:7.1f} {r[3]:7.1f}  {r[3] / r[2]:.2f}  {r[4]:.2e}  {r[4] / r[5]:.1e}  {r[6]:+.2e}',
          flush=True)
say(f'total {time.perf_counter() - T0:.0f} s')
