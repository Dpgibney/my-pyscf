'''The RI-J Coulomb terms of df.hessian.rij.get_j_deriv from stored orbitals: their time (both, and each by itself)
and their errors against the exact Coulomb terms (made once, kept in REF_NPZ): the second derivatives ej, and the
derivative of J in AOs and between the orbitals.
Usage: rij_terms.py XYZ|NAME ORB_NPZ REF_NPZ [--spin N] [--aux aug_etb|aug_etb_deriv|aug_etb_deriv_light|NAME]'''
import argparse, time
import numpy
from pyscf import df, gto, lib
from pyscf.hessian import rhf as rhf_hess
from pyscf.df.hessian import rij
from common import load

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('orb'); p.add_argument('ref')
p.add_argument('--spin', type=int, default=0); p.add_argument('--aux', default='aug_etb')
a = p.parse_args()
mol, mf, mos, vir, _ = load(a.mol, a.orb, a.spin)
natm, nao = mol.natm, mol.nao
dm = sum(c.dot(c.T) for c in mos) * (1 if a.spin else 2)
if a.aux == 'aug_etb':
    aux = df.aug_etb(mol)
elif a.aux in ('aug_etb_deriv', 'aug_etb_deriv_light'):
    # df.hessian.rij.aug_etb_deriv, the even-tempered basis with the functions of the density's derivative, which
    # HessianBase.sgx_deriv_auxbasis = 'aug_etb' uses; _light: on H to Be only (the elements that df.aug_etb gives d
    # functions at most), df.aug_etb's functions on the others
    aux = rij.aug_etb_deriv(mol)
    if a.aux.endswith('light'):
        plain = df.aug_etb(mol)
        aux = {s: (aux if gto.charge(s) <= 4 else plain)[s] for s in aux}
else:
    aux = a.aux
auxmol = df.addons.make_auxmol(mol, aux)
print(f'{natm} atoms, {nao} AOs, {auxmol.nao} auxiliary functions ({a.aux}), {lib.num_threads()} threads', flush=True)
try:
    r = numpy.load(a.ref)
    ej0, vj0 = r['ej'], r['vj']
except FileNotFoundError:
    t = time.perf_counter()
    ej0 = rhf_hess._partial_hess_2e(mol, dm, [dm], 1, range(natm), with_k=False)[0]
    t1 = time.perf_counter()
    vj0 = numpy.empty((natm, 3, nao, nao))
    aosl = mol.aoslice_by_atom()
    vhfopt = rhf_hess._make_h1_vhfopt(mol, dm, 'j')
    for ia in range(natm):
        shl0, shl1, p0, p1 = aosl[ia]
        v1, v2 = rhf_hess._get_jk(mol, 'int2e_ip1', 3, 's2kl', ['ji->s2kl', -dm[:,p0:p1], 'lk->s1ij', -dm],
                                  shls_slice=(shl0, shl1) + (0, mol.nbas)*3, vhfopt=vhfopt)
        v = v1.copy()
        v[:,p0:p1] += v2
        vj0[ia] = v + v.transpose(0, 2, 1)
    print(f'exact: second derivatives {t1 - t:.1f} s, J matrix derivatives {time.perf_counter() - t1:.1f} s', flush=True)
    numpy.savez(a.ref, ej=ej0, vj=vj0)
offd = ~numpy.eye(natm, dtype=bool)
for label, kw in (('both', {}), ('ej alone', dict(with_vj=False)), ('vj alone', dict(with_ej=False))):
    t = time.perf_counter()
    ej, vj = rij.get_j_deriv(mol, auxmol, dm, **kw)
    print(f'{label}: {time.perf_counter() - t:.1f} s', flush=True)
    if ej is not None:
        e = ej - ej0
        print(f'   ej: max err {abs(e).max():.2e} (off-diagonal blocks {abs(e)[offd].max():.2e}, rms {(e**2).mean()**.5:.2e}); '
              f'max |ej| {abs(ej0).max():.3f}')
    if vj is not None:
        e = (vj - vj0).reshape(-1, nao, nao)
        print(f'   vj: in AOs max err {abs(e).max():.2e}, rms {(e**2).mean()**.5:.2e}; max |vj| {abs(vj0).max():.3f}')
        for sp in range(len(mos)):
            evo = lib.einsum('pa,xpq,qi->xai', vir[sp], e, mos[sp])
            eoo = lib.einsum('pa,xpq,qi->xai', mos[sp], e, mos[sp])
            print(f'   vj between orbitals, spin {sp}: vo max {abs(evo).max():.2e} rms {(evo**2).mean()**.5:.2e}; '
                  f'oo max {abs(eoo).max():.2e}')
