"""Benzene (QUESTDB geometry, as in pyscf/gpu4pyscf#1105) B3LYP, TDA and full TDDFT with 8 states, at Davidson
block 20 and block = nstates (_lr_eig.MAX_SPACE_INC 20 and None), against the full matrix of td.get_ab(): the
roots lost (with multiplicity), calls, trial vectors, time. The guess for 8 states has 10 vectors (the gaps and
their degenerate partners); a solver that follows only nstates Ritz vectors after its first cycle never expands
the bright E1u pair (7.33 eV in def2-SVP), which starts above them. --gpu runs GPU4PySCF; --solver FILE patches
another _lr_eig.py in (e.g. git -C pyscf show 954577c52:pyscf/tdscf/_lr_eig.py > /tmp/lr_old.py).

    bench/diag/wb97mv/run.sh 6 4000 bench/diag/tda/benzene_roots.py [--basis 6-31g] [--gpu] [--solver FILE]
"""
import argparse
import importlib.util
import time
import numpy as np
from pyscf import gto, dft

parser = argparse.ArgumentParser()
parser.add_argument('--basis', default='def2-svp')
parser.add_argument('--nstates', type=int, default=8)
parser.add_argument('--gpu', action='store_true')
parser.add_argument('--solver', help='an _lr_eig.py to use instead of the installed one')
args = parser.parse_args()
H2EV = 27.211386245988
ATOM = """C 0.00000000 1.39250263 0.00000000
C -1.20594266 0.69625132 0.00000000
C -1.20594266 -0.69625132 0.00000000
C 0.00000000 -1.39250263 0.00000000
C 1.20594266 -0.69625132 0.00000000
C 1.20594266 0.69625132 0.00000000
H -2.14171592 1.23652026 0.00000000
H -2.14171592 -1.23652026 0.00000000
H 0.00000000 -2.47304053 0.00000000
H 2.14171592 -1.23652026 0.00000000
H 2.14171592 1.23652026 0.00000000
H 0.00000000 2.47304053 0.00000000"""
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
trhf.real_eig = lr.real_eig

mol = gto.M(atom=ATOM, basis=args.basis, verbose=0)
mf_cpu = dft.RKS(mol, xc='b3lyp').run(conv_tol=1e-10)
a, b = mf_cpu.TDDFT().get_ab()
n = a.shape[0] * a.shape[1]
a = a.reshape(n, n)
b = b.reshape(n, n)
ref = {'TDA': np.linalg.eigvalsh(a)[:args.nstates]}
# RPA of a stable real reference: omega^2 = eig((A-B)^1/2 (A+B) (A-B)^1/2)
w, u = np.linalg.eigh(a - b)
assert w.min() > 0, 'A-B not positive definite'
s = (u * w**.5).dot(u.T)
ref['TDDFT'] = np.linalg.eigvalsh(s.dot(a + b).dot(s))[:args.nstates]**.5
mf = mf_cpu.to_gpu().run(conv_tol=1e-10) if args.gpu else mf_cpu
print(f'benzene B3LYP/{args.basis}: {mol.nao} AOs, {n} excitations; guess for {args.nstates} states: '
      f'{len(mf_cpu.TDA().get_init_guess(mf_cpu, args.nstates))} vectors; solver '
      f'{args.solver or ("GPU4PySCF" if args.gpu else "PySCF")}', flush=True)
for method in ('TDA', 'TDDFT'):
    print(f'{method} full matrix (eV): {np.round(ref[method] * H2EV, 4)}', flush=True)
    for block in (20, None):
        lr.MAX_SPACE_INC = block
        calls, nvec = [0], [0]
        td = getattr(mf, method)()
        vind0 = td.gen_vind
        def gen_vind(*a, _vind0=vind0, **k):
            vind, hdiag = _vind0(*a, **k)
            def counted(x):
                calls[0] += 1
                nvec[0] += len(x)
                return vind(x)
            return counted, hdiag
        td.gen_vind = gen_vind
        t0 = time.perf_counter()
        e = asnumpy(td.kernel(nstates=args.nstates)[0])
        dt = time.perf_counter() - t0
        lost, left = [], list(e)
        for r in ref[method]:  # with multiplicity
            k = int(np.argmin([abs(x - r) for x in left]))
            if abs(left[k] - r) > 1e-6:
                lost.append(round(float(r * H2EV), 4))
            else:
                left.pop(k)
        print(f'   block {str(block):4s}: lost {lost or "none"}, converged {bool(np.all(asnumpy(td.converged)))}, '
              f'{calls[0]} calls, {nvec[0]} vectors, {dt:.1f} s', flush=True)
