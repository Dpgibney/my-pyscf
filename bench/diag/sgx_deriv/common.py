'''Shared by the scripts of this directory that start from stored orbitals: the molecule, an SCF object holding the
orbitals (not run), the occupied and virtual orbitals of each spin and the functional's exchange parameters.
ORB_NPZ: mo_coeff, mo_occ of a converged SCF (bench/diag/cpu_audit/audit_profile.py writes orb.npz).'''
import numpy
from pyscf import gto, dft
import molecules


def load(name, orb, spin=0, basis='def2-tzvpd', xc='wb97m-v'):
    atom = getattr(molecules, name.upper(), None) or name
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    z = numpy.load(orb)
    mo, occ = z['mo_coeff'], z['mo_occ']
    mf.mo_coeff, mf.mo_occ = mo, occ
    if mo.ndim == 3:
        mos = [mo[s][:, occ[s] > 0] for s in range(2)]
        vir = [mo[s][:, occ[s] == 0] for s in range(2)]
    else:
        mos = [mo[:, occ > 0]]
        vir = [mo[:, occ == 0]]
    return mol, mf, mos, vir, mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)


def assemble_ek(t2, m):
    '''ek of sgx_hess from its two parts: 2 T2 + M34 + M34^T, the blocks of an atom with itself by translational
    invariance'''
    ek = 2 * t2 + m + m.transpose(1, 0, 3, 2)
    for ia in range(len(ek)):
        ek[ia, ia] = 0
        d = -ek[ia].sum(axis=0)
        ek[ia, ia] = (d + d.T) * .5
    return ek
