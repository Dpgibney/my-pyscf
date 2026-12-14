"""The setup of pbc/tdscf/test/test_uks.py::DiamondPBE0::test_tdhf (UKS PBE0 diamond, 5 states, full TDDFT) with
each solver given: the guess size, the five roots, and the lowest roots of the full matrix (the test's
`diagonalize`). PySCF 2.14 (block 20) returns 4.790434 eV first and misses the lowest state, 4.6853472, with
converged = True; the test asserted those second and third roots. 'stock' runs the installed solver; a FILE patches
another _lr_eig.py into tdscf.rhf and tdscf.uhf at block = nstates (see benzene_roots.py).

    bench/diag/wb97mv/run.sh 4 2000 bench/diag/tda/pbc_diamond_tdhf.py stock [FILE ...]
"""
import importlib.util
import sys
import numpy as np
from pyscf.dft import radi
from pyscf.pbc import gto, scf
import pyscf.tdscf.rhf as trhf
import pyscf.tdscf.uhf as tuhf
from pyscf.data.nist import HARTREE2EV as unitev


def spin_orbital_block(a, symmetric=False):
    a_aa, a_ab, a_bb = a
    nocc_a, nvir_a, nocc_b, nvir_b = a_ab.shape
    a_aa = a_aa.reshape((nocc_a*nvir_a, nocc_a*nvir_a))
    a_ab = a_ab.reshape((nocc_a*nvir_a, nocc_b*nvir_b))
    a_ba = a_ab.T if symmetric else a_ab.conj().T
    a_bb = a_bb.reshape((nocc_b*nvir_b, nocc_b*nvir_b))
    return np.block([[a_aa, a_ab], [a_ba, a_bb]])


def diagonalize(a, b, nroots=6):
    a = spin_orbital_block(a)
    b = spin_orbital_block(b, True)
    e = np.linalg.eig(np.block([[a, b], [-b.conj(), -a.conj()]]))[0]
    e = np.sort(e[e.real > 0].real)
    return e[e > 1e-3][:nroots]


for path in sys.argv[1:]:
    if path != 'stock':
        spec = importlib.util.spec_from_file_location('lr_patched', path)
        lr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lr)
        for m in (trhf, tuhf):
            m.lr_eigh, m.real_eig = lr.eigh, lr.real_eig
        lr.MAX_SPACE_INC = None
    radi.ATOM_SPECIFIC_TREUTLER_GRIDS = False
    cell = gto.Cell()
    cell.verbose = 0
    cell.atom = 'C 0 0 0; C 0.8925000000 0.8925000000 0.8925000000'
    cell.a = '''1.7850000000 1.7850000000 0.0000000000
    0.0000000000 1.7850000000 1.7850000000
    1.7850000000 0.0000000000 1.7850000000'''
    cell.pseudo = 'gth-hf-rev'
    cell.basis = {'C': [[0, (0.8, 1.0)], [1, (1.0, 1.0)]]}
    cell.precision = 1e-10
    cell.build()
    mf = scf.UKS(cell).set(xc='pbe0').rs_density_fit(auxbasis='weigend').run()
    mf.grids.level = 4
    td = mf.TDDFT().set(nstates=5)
    ng = len(td.get_init_guess(mf, 5))
    td.run()
    a, b = td.get_ab()
    print(f'{path}: guess of 5 gaps has {ng} vectors; converged {bool(np.all(td.converged))}')
    print('   roots (eV):  ', np.round(td.e * unitev, 8))
    print('   full matrix: ', np.round(diagonalize(a, b) * unitev, 8), flush=True)
