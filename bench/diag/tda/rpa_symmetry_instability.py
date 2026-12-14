"""Symmetry-adapted full TDHF (_lr_eig.real_eig with x0sym) on an unstable reference: N2/6-31G at 1.2 A, whose
RHF triplet RPA matrix has an imaginary root (RHF -> UHF instability). The run stops with an IndexError: the
subspace solver drops non-positive omega^2, and the symmetry branch fills its arrays as if every sector returned
all its roots. Stable cases (the singlets; the triplets at 1.098 A) run. Without symmetry the solver skips the
imaginary root. PySCF 2.14 and the fork alike.

    bench/diag/wb97mv/run.sh 1 2000 bench/diag/tda/rpa_symmetry_instability.py
"""
import numpy as np
from pyscf import gto
mol = gto.M(atom='N 0 0 0; N 0 0 1.2', basis='631g', symmetry=True, verbose=0)
mf = mol.RHF().run()
for singlet in (False, True):
    td = mf.TDHF()
    td.singlet = singlet
    vind, hdiag = td.gen_vind(mf)
    w = np.linalg.eigvals(vind(np.eye(hdiag.size)).T)
    cplx = w[abs(w.imag) > 1e-8]
    print(f'{"singlet" if singlet else "triplet"}: complex roots {np.round(cplx[cplx.imag > 0], 6)}; '
          f'lowest real positive {np.sort(w.real[(abs(w.imag) < 1e-8) & (w.real > 0)])[:3].round(6)}', flush=True)
    for n in (1, 3):
        td = mf.TDHF()
        td.singlet = singlet
        try:
            print(f'   TDHF nstates {n}: {np.round(td.kernel(nstates=n)[0], 6)}', flush=True)
        except Exception as err:
            print(f'   TDHF nstates {n}: {type(err).__name__}: {err}', flush=True)
mol = gto.M(atom='N 0 0 0; N 0 0 1.098', basis='631g', symmetry=True, verbose=0)
mf = mol.RHF().run()
td = mf.TDHF()
td.singlet = False
vind, hdiag = td.gen_vind(mf)
w = np.linalg.eigvals(vind(np.eye(hdiag.size)).T)
print(f'1.098 A triplet: complex roots {np.count_nonzero(abs(w.imag) > 1e-8) // 2}', flush=True)
try:
    print(f'   TDHF nstates 3: {np.round(td.kernel(nstates=3)[0], 6)}', flush=True)
except Exception as err:
    print(f'   TDHF nstates 3: {type(err).__name__}: {err}', flush=True)
