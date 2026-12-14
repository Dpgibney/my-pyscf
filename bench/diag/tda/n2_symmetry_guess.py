"""N2/6-31G (1.2 A) TDA with nstates = 1 at Davidson block 20 and block = nstates (_lr_eig.MAX_SPACE_INC 20 and
None): the cases of test_tdrhf.py and test_tduhf.py::test_symmetry_init_guess plus one without symmetry, against
the lowest root of the full matrix. In HF the HOMO of N2 is 1pi_u, so the guess for one state is the four
degenerate pi_u -> pi_g excitations (Au, B1u, B1u, Au in D2h). An eigh that cuts its first block to nstates
keeps only the first (Au); corrections keep the irreps of their roots, so the lowest triplet (B1u) is never
reached and the lowest Au one is returned, converged. --solver FILE patches another _lr_eig.py in (e.g. the
fork's before the fix: git -C pyscf show 954577c52:pyscf/tdscf/_lr_eig.py > /tmp/lr_old.py).

    bench/diag/wb97mv/run.sh 1 2000 bench/diag/tda/n2_symmetry_guess.py [--solver FILE]
"""
import argparse
import importlib.util
import numpy as np
from pyscf import gto, symm
import pyscf.tdscf.rhf as trhf
import pyscf.tdscf.uhf as tuhf
from pyscf.tdscf import _lr_eig

parser = argparse.ArgumentParser()
parser.add_argument('--solver', help='an _lr_eig.py to use instead of the installed one')
args = parser.parse_args()
lr = _lr_eig
if args.solver:
    spec = importlib.util.spec_from_file_location('lr_patched', args.solver)
    lr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lr)
for mod in (trhf, tuhf):
    mod.lr_eigh = lr.eigh

def full_matrix_root(td):
    vind, hdiag = td.gen_vind(td._scf)
    w = np.linalg.eigvalsh(vind(np.eye(hdiag.size)))  # TDA: symmetric
    return w[w > 1e-6][0]

cases = []
for sym, label in (('D2h', 'D2h'), (True, 'Dooh'), (False, 'no symmetry')):
    mol = gto.M(atom='N 0 0 0; N 0 0 1.2', basis='631g', symmetry=sym, verbose=0)
    if sym == 'D2h':
        cases.append((f'RHF {label} singlet', mol.RHF().run(), True))
    else:
        cases.append((f'RHF {label} triplet', mol.RHF().run(), False))
    if sym is True:
        cases.append((f'UHF {label}', mol.UHF().run(), None))
for name, mf, singlet in cases:
    td = mf.TDA()
    if singlet is not None:
        td.singlet = singlet
    ref = full_matrix_root(td)
    guess = td.get_init_guess(mf, 1, return_symmetry=True)
    print(f'{name}: lowest root {ref:.10f}; guess for 1 state: {len(guess[0])} vectors'
          + (f', irreps (D2h) {[symm.irrep_id2name("D2h", int(i) % 10) for i in guess[1]]}'
             if guess[1] is not None else ''), flush=True)
    for block in (20, None):
        lr.MAX_SPACE_INC = block
        calls = [0]
        td = mf.TDA()
        if singlet is not None:
            td.singlet = singlet
        vind0 = td.gen_vind
        def gen_vind(*a, _vind0=vind0, **k):
            vind, hdiag = _vind0(*a, **k)
            def counted(x):
                calls[0] += 1
                return vind(x)
            return counted, hdiag
        td.gen_vind = gen_vind
        e = td.kernel(nstates=1)[0][0]
        print(f'   block {str(block):4s}: {e:.10f} {"ok" if abs(e - ref) < 1e-7 else "MISSED"}, converged '
              f'{bool(np.all(td.converged))}, {calls[0]} calls', flush=True)
