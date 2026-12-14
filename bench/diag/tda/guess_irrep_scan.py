"""Planar molecules (an exact mirror plane) whose HOMO->LUMO may lie in another irrep than S1: per molecule the MO
parities near the gap, the lowest 4 TDA roots (block 20 from six gaps) and nstates = 1 from guesses of K lowest
gaps at each block, each root labelled A'/A''. Uracil (a regular-hexagon ring) and caffeine (bench/molecules.py).
Uracil HF/6-31G gives the test of td.min_guess (tdscf/test/test_tdrhf.py::test_min_guess): from one gap the
solver returns S2. --solver FILE patches an _lr_eig.py into tdscf.rhf (the installed one: give its path).

    bench/diag/wb97mv/run.sh 6 2000 bench/diag/tda/guess_irrep_scan.py --solver FILE [--blocks none,20]
        [--guesses 1,3,5] uracil:631g:hf caffeine:631g:b3lyp ...
"""
import argparse, importlib.util, os, sys, time
import numpy as np
from pyscf import gto, dft, scf
import pyscf.tdscf.rhf as trhf
p = argparse.ArgumentParser()
p.add_argument('--solver', required=True)
p.add_argument('--blocks', default='none')
p.add_argument('--guesses', default='1,3,5')
p.add_argument('cases', nargs='+', help='mol:basis:xc, mol in uracil, caffeine')
args = p.parse_args()
spec = importlib.util.spec_from_file_location('lr_patched', args.solver)
lr = importlib.util.module_from_spec(spec); spec.loader.exec_module(lr)
trhf.lr_eigh = lr.eigh
H2EV = 27.211386245988

def uracil():
    # ring N1 C2 N3 C4 C5 C6 on a regular hexagon (1.39 A), substituents radial, all at z = 0
    ring = ['N', 'C', 'N', 'C', 'C', 'C']
    subs = [('H', 1.01), ('O', 1.22), ('H', 1.01), ('O', 1.22), ('H', 1.08), ('H', 1.08)]
    atoms = []
    for k, (a, (s, d)) in enumerate(zip(ring, subs)):
        t = np.radians(90 - 60 * k)
        u = np.array([np.cos(t), np.sin(t), 0])
        atoms.append((a, 1.39 * u))
        atoms.append((s, (1.39 + d) * u))
    return '; '.join(f'{a} {x:.6f} {y:.6f} {z:.6f}' for a, (x, y, z) in atoms)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from molecules import CAFFEINE
GEOM = {'uracil': uracil(), 'caffeine': CAFFEINE}

for case in args.cases:
    name, basis, xc = case.split(':')
    mol = gto.M(atom=GEOM[name], basis=basis, verbose=0)
    t0 = time.perf_counter()
    mf = (scf.RHF(mol) if xc == 'hf' else dft.RKS(mol, xc=xc)).run(conv_tol=1e-10)
    tscf = time.perf_counter() - t0
    # mirror parity of the MOs: z -> -z on AO values at points around the atoms
    rng = np.random.default_rng(7)
    npa = max(80, 4 * mol.nao // mol.natm)
    u = rng.normal(size=(mol.natm, npa, 3)); u /= np.linalg.norm(u, axis=2)[..., None]
    pts = (mol.atom_coords()[:, None] + u * 10**rng.uniform(-1.5, 0.7, size=(mol.natm, npa, 1))).reshape(-1, 3)
    R = np.linalg.lstsq(mol.eval_gto('GTOval_sph', pts), mol.eval_gto('GTOval_sph', pts * [1, 1, -1]), rcond=None)[0]
    par = np.sign(np.einsum('pk,pq,qr,rk->k', mf.mo_coeff, mol.intor('int1e_ovlp'), R, mf.mo_coeff))
    po, pv = par[mf.mo_occ > 0], par[mf.mo_occ == 0]
    nocc = len(po)
    irr = lambda q: "A'" if q > 0 else "A''"
    xpar = lambda x: float(np.einsum('ia,i,a->', np.asarray(x).reshape(nocc, -1)**2, po, pv))
    h = nocc - 1
    print(f'{name} {xc}/{basis}: {mol.nao} AOs, SCF {tscf:.1f} s; HOMO-2..LUMO+1: ' +
          ' '.join(f'{mf.mo_energy[k]*H2EV:.2f}{irr(par[k])}' for k in range(h - 2, h + 3)), flush=True)
    lr.MAX_SPACE_INC = 20
    td = mf.TDA(); td.conv_tol = 1e-7
    e = td.kernel(nstates=4)[0]
    print('  ref: ' + ', '.join(f'{x*H2EV:.4f} {irr(xpar(v[0]))}' for x, v in zip(e, td.xy)), flush=True)
    for block in args.blocks.split(','):
        lr.MAX_SPACE_INC = None if block == 'none' else int(block)
        for k in (int(g) for g in args.guesses.split(',')):
            td = mf.TDA()
            x0 = td.get_init_guess(mf, k)
            t0 = time.perf_counter()
            e1 = td.kernel(x0=x0, nstates=1)[0][0]
            ok = 'S1' if abs(e1 - e[0]) < 1e-6 else 'NOT S1'
            print(f'  block {block} guess {k} ({len(x0)}: {" ".join(irr(xpar(x)) for x in x0)}): '
                  f'{e1*H2EV:.4f} {irr(xpar(td.xy[0][0]))} {ok}, {time.perf_counter()-t0:.1f} s', flush=True)
