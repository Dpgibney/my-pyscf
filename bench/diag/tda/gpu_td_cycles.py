"""GPU4PySCF TDA and full TDDFT of the formaldehyde cation (UKS) and of formaldehyde (RKS, --rks), def2-SVP,
wB97M-V, 5 states: the Davidson's response calls, trial vectors, convergence and time at conv_tol 1e-5 and 1e-7.
GPU4PySCF's Davidson adds nstates vectors per cycle since #704; --space-inc N sets _lr_eig.MAX_SPACE_INC.

    python bench/diag/tda/gpu_td_cycles.py [--rks] [--space-inc N]   (node1, after source scripts/node1-gpu-env.sh perf)
"""
import argparse
import time
import numpy as np
import gpu4pyscf
from pyscf import gto, lib
from gpu4pyscf import dft
from gpu4pyscf.tdscf import _lr_eig

def asnp(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)

p = argparse.ArgumentParser()
p.add_argument('--rks', action='store_true')
p.add_argument('--space-inc', type=int, default=None)
args = p.parse_args()
if args.space_inc is not None:
    _lr_eig.MAX_SPACE_INC = args.space_inc
print('gpu4pyscf from', gpu4pyscf.__file__, 'MAX_SPACE_INC', _lr_eig.MAX_SPACE_INC, flush=True)
spin = 0 if args.rks else 1
mol = gto.M(atom='C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588', charge=spin, spin=spin,
            basis='def2-svp', verbose=0)
mf = (dft.RKS if args.rks else dft.UKS)(mol, xc='wb97m-v')
mf.grids.atom_grid = (99, 590)
mf.nlcgrids.atom_grid = (50, 194)
mf.conv_tol = 1e-10
mf.kernel()
for method in ('TDA', 'TDDFT'):
    for conv_tol in (1e-5, 1e-7):
        td = getattr(mf, method)()
        td.nstates = 5
        td.conv_tol = conv_tol
        ncall = [0, 0]
        vind0, hdiag = td.gen_vind()
        def counted(mf_=None, _v=vind0, _h=hdiag):
            def vind(x):
                ncall[0] += 1
                ncall[1] += len(x)
                return _v(x)
            return vind, _h
        td.gen_vind = counted
        t0 = time.perf_counter()
        td.kernel()
        print(f'{"RKS" if args.rks else "UKS"} {method} conv_tol {conv_tol:g}: {time.perf_counter() - t0:.1f} s, calls {ncall[0]}, vectors {ncall[1]}, '
              f'converged {asnp(td.converged).tolist()}, e (eV) {np.round(asnp(td.e) * 27.211386, 4)}',
              flush=True)
