"""Caffeine TDA for one state: does the solver return S1? The geometry (bench/molecules.py) has an exact mirror
plane, z = 0: the rings lie in it, and so does one H of each methyl group. For nstates = 1 the guess is one vector,
the lowest gap HOMO->LUMO. Each root's mirror parity is printed: +1 is A', -1 is A''. A solver that adds one
correction per cycle (block = nstates) stays in the guess's irrep, up to noise. If S1 lies in the other irrep,
it returns the lowest root of the guess's irrep as converged. On the laptop at wB97M-V/def2-TZVPD this returned
5.1709 eV for S1 = 4.9989 eV; block 20 reached S1 (212 vectors). --guess K starts from the K lowest gaps instead,
one row for each K; 'default' is the kernel's own guess (td.min_guess gaps where the tree has
it). --solver FILE patches another _lr_eig.py in (see benzene_roots.py).

    bench/diag/wb97mv/run.sh 6 4000 bench/diag/tda/caffeine_s1.py [--basis def2-svp] [--xc wb97m-v] [--gpu]
        [--solver FILE] [--guess 1,5] [--blocks 20,none] [--chk FILE]
"""
import argparse
import importlib.util
import os
import sys
import time
import numpy as np
from pyscf import gto, dft

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from molecules import CAFFEINE  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--basis', default='def2-svp')
parser.add_argument('--xc', default='wb97m-v')
parser.add_argument('--gpu', action='store_true')
parser.add_argument('--solver', help='an _lr_eig.py to use instead of the installed one')
parser.add_argument('--guess', default='1,5',
                    help="guess sizes: the K lowest gaps (and their degenerate partners), or 'default'")
parser.add_argument('--blocks', default='20,none')
parser.add_argument('--nref', type=int, default=6, help='roots of the reference run (block 20, nref-gap guess)')
parser.add_argument('--chk', help='CPU only: the SCF is read from FILE if it exists, written to it if not')
parser.add_argument('--ref-tol', type=float, default=1e-7,
                    help='conv_tol of the reference run (1e-5 for solvers that stall at tighter ones)')
args = parser.parse_args()
H2EV = 27.211386245988
if args.gpu:
    import cupy as cp
    import gpu4pyscf.tdscf.rhf as trhf
    from gpu4pyscf.tdscf import _lr_eig
    asnumpy = lambda x: cp.asnumpy(cp.asarray(x))
else:
    import pyscf.tdscf.rhf as trhf
    from pyscf.tdscf import _lr_eig
    asnumpy = np.asarray
lr = _lr_eig
if args.solver:
    spec = importlib.util.spec_from_file_location('lr_patched', args.solver)
    lr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lr)
trhf.lr_eigh = lr.eigh

mol = gto.M(atom=CAFFEINE, basis=args.basis, verbose=0)
# The mirror z -> -z as a matrix on the AOs, from their values at points around each atom (0.03 to 5 Bohr away)
# and at the points' images
rng = np.random.default_rng(7)
npa = max(80, 4 * mol.nao // mol.natm)
u = rng.normal(size=(mol.natm, npa, 3))
u /= np.linalg.norm(u, axis=2)[..., None]
pts = (mol.atom_coords()[:, None] + u * 10**rng.uniform(-1.5, 0.7, size=(mol.natm, npa, 1))).reshape(-1, 3)
ao = mol.eval_gto('GTOval_sph', pts)
ao_img = mol.eval_gto('GTOval_sph', pts * [1, 1, -1])
R = np.linalg.lstsq(ao, ao_img, rcond=None)[0]
assert abs(R.dot(R) - np.eye(mol.nao)).max() < 1e-6, 'the geometry has no mirror plane z = 0'

mf = dft.RKS(mol, xc=args.xc)
if args.gpu:
    mf = mf.to_gpu().run(conv_tol=1e-10)
elif args.chk and os.path.exists(args.chk):
    from pyscf.scf import chkfile
    mf.__dict__.update(chkfile.load(args.chk, 'scf'))
    mf.converged = True
else:
    mf.run(conv_tol=1e-10)
    if args.chk:
        from pyscf.scf import chkfile
        chkfile.dump_scf(mol, args.chk, mf.e_tot, mf.mo_energy, mf.mo_coeff, mf.mo_occ)
mo = asnumpy(mf.mo_coeff)
mo_e = asnumpy(mf.mo_energy)
occ = asnumpy(mf.mo_occ)
s = mol.intor('int1e_ovlp')
par = np.einsum('pk,pq,qr,rk->k', mo, s, R, mo)
par_dev = abs(abs(par) - 1).max()  # nonzero if orbitals of the two irreps are degenerate and mixed
par = np.sign(par)
po, pv = par[occ == 2], par[occ == 0]
nocc = len(po)
irrep = lambda p: "A'" if p > 0 else "A''"

def x_parity(x):
    x = asnumpy(x).reshape(nocc, -1)
    return float(np.einsum('ia,i,a->', x**2, po, pv) / (x**2).sum())

def counted_td():
    calls, nvec = [0], [0]
    td = mf.TDA()
    vind0 = td.gen_vind
    def gen_vind(*a, _vind0=vind0, **k):
        vind, hdiag = _vind0(*a, **k)
        def counted(x):
            calls[0] += 1
            nvec[0] += len(x)
            return vind(x)
        return counted, hdiag
    td.gen_vind = gen_vind
    return td, calls, nvec

def guess(td, k):
    return td.init_guess(mf, k) if args.gpu else td.get_init_guess(mf, k)

homo = nocc - 1
print(f'caffeine {args.xc}/{args.basis}: {mol.nao} AOs, {nocc} occupied; SCF {mf.e_tot:.10f}; solver '
      f'{args.solver or ("GPU4PySCF" if args.gpu else "PySCF")}; MO parities within {par_dev:.0e} of +-1',
      flush=True)
print('  orbitals (eV, irrep): ' + ', '.join(
    f'{name} {mo_e[k] * H2EV:.3f} {irrep(par[k])}' for name, k in
    [('HOMO-2', homo - 2), ('HOMO-1', homo - 1), ('HOMO', homo), ('LUMO', homo + 1), ('LUMO+1', homo + 2)]),
    flush=True)

lr.MAX_SPACE_INC = 20
td, calls, nvec = counted_td()
td.conv_tol = args.ref_tol
t0 = time.perf_counter()
e_ref = asnumpy(td.kernel(nstates=args.nref)[0])
ref_par = [x_parity(x) for x, y in td.xy]
print(f'  reference, {args.nref} roots at block 20 from a guess of {len(guess(td, args.nref))} vectors '
      f'({calls[0]} calls, {nvec[0]} vectors, {time.perf_counter() - t0:.1f} s, converged '
      f'{bool(np.all(asnumpy(td.converged)))}):', flush=True)
print('    ' + ', '.join(f'{e * H2EV:.4f} {irrep(p)} ({p:+.3f})' for e, p in zip(e_ref, ref_par)), flush=True)
s1 = e_ref[0]

for block in args.blocks.split(','):
    lr.MAX_SPACE_INC = None if block == 'none' else int(block)
    for k in args.guess.split(','):
        td, calls, nvec = counted_td()
        if k == 'default':  # the kernel's own guess (td.min_guess or td.extra_guess, where the tree has it)
            ng = max(1, getattr(td, 'min_guess', 1), td.nstates + getattr(td, 'extra_guess', 0))
            x0 = None
        else:
            ng = int(k)
            x0 = guess(td, ng)
        gpar = [x_parity(x) for x in guess(td, ng)]
        t0 = time.perf_counter()
        e = float(asnumpy(td.kernel(x0=x0, nstates=1)[0])[0])
        dt = time.perf_counter() - t0
        p = x_parity(td.xy[0][0])
        verdict = 'S1' if abs(e - s1) < 1e-6 else f'NOT S1 (S1 {s1 * H2EV:.4f})'
        print(f'  block {block:4s} guess {k} ({len(gpar)} vectors: '
              f'{" ".join(irrep(g) for g in gpar)}): {e * H2EV:.4f} eV {irrep(p)} ({p:+.3f}) {verdict}; '
              f'converged {bool(np.all(asnumpy(td.converged)))}, {calls[0]} calls, {nvec[0]} vectors, '
              f'{dt:.1f} s', flush=True)
