'''The exchange terms of sgx.sgx_hess.get_k_deriv from stored orbitals against the exact ones, for the mixed-range
exchange of the functional: the second derivatives ek, and the derivative of K in AOs and between occupied
(oo) and virtual and occupied (vo) orbitals. The exact terms (the derivatives of the four-index integrals, both
operators) are made once and kept in REF_NPZ.
Usage: k_terms.py XYZ|NAME ORB_NPZ REF_NPZ [--spin N] [--levels 2] [--no-fit]
  --no-fit: without the overlap fitting of the derivative of K (sgx_hess.OVLP_FIT)'''
import argparse, time
import numpy
from pyscf import lib
from pyscf.hessian import rhf as rhf_hess
from pyscf.sgx import sgx_hess
from common import load

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('orb'); p.add_argument('ref')
p.add_argument('--spin', type=int, default=0); p.add_argument('--levels', default='2')
p.add_argument('--no-fit', action='store_true')
a = p.parse_args()
mol, mf, mos, vir, (omega, alpha, hyb) = load(a.mol, a.orb, a.spin)
natm, nao = mol.natm, mol.nao
if a.no_fit:
    sgx_hess.OVLP_FIT = False
s = mol.intor('int1e_ovlp')
print(f'{natm} atoms, {nao} AOs, {lib.num_threads()} threads; overlap fitting {sgx_hess.OVLP_FIT}; smallest eigenvalues '
      f'of the overlap matrix {numpy.linalg.eigvalsh(s)[:3]}; max |C| occupied {max(abs(c).max() for c in mos):.2f}, '
      f'virtual {max(abs(c).max() for c in vir):.1f}', flush=True)
try:
    r = dict(numpy.load(a.ref))
except FileNotFoundError:
    dms = [c.dot(c.T) for c in mos]
    aosl = mol.aoslice_by_atom()
    t = time.perf_counter()
    r = {'dk': numpy.zeros((2, len(dms), natm, 3, nao, nao))}       # [operator, spin, atom, x]
    for io, (key, om) in enumerate((('ek', None), ('ek_lr', omega))):
        with mol.with_range_coulomb(om):
            r[key] = rhf_hess.hess_jk_energy(mol, None, dms, 2)[1]
            vhfopt = rhf_hess._make_h1_vhfopt(mol, dms, 'k')
            for ia in range(natm):
                shl0, shl1, p0, p1 = aosl[ia]
                script = sum((['li->s1kj', -dm[:,p0:p1]] for dm in dms), []) + sum((['jk->s1il', -dm] for dm in dms), [])
                v = rhf_hess._get_jk(mol, 'int2e_ip1', 3, 's2kl', script,
                                     shls_slice=(shl0, shl1) + (0, mol.nbas)*3, vhfopt=vhfopt)
                for sp in range(len(dms)):
                    v1 = v[sp].copy()
                    v1[:,p0:p1] += v[len(dms)+sp]
                    r['dk'][io, sp, ia] = v1 + v1.transpose(0, 2, 1)
    print(f'exact terms: {time.perf_counter() - t:.1f} s', flush=True)
    numpy.savez(a.ref, **r)
ek_ref = hyb * r['ek'] + (alpha - hyb) * r['ek_lr']
dk_ref = hyb * r['dk'][0] + (alpha - hyb) * r['dk'][1]
offd = ~numpy.eye(natm, dtype=bool)
for level in [int(x) for x in a.levels.split(',')]:
    sgx = rhf_hess._sgx_response_scf(mf, level, log_label=None).with_df
    t = time.perf_counter()
    ek, _, kao = sgx_hess.get_k_deriv(sgx, mos, omega, (hyb, alpha - hyb), with_kocc=False, with_ao=True)
    t = time.perf_counter() - t
    e = ek - ek_ref
    print(f'level {level}, {sgx.grids.weights.size} points, {t:.0f} s: ek off-diagonal blocks max err {abs(e)[offd].max():.2e} '
          f'rms {(e[offd]**2).mean()**.5:.2e}; blocks of an atom with itself {abs(e)[~offd].max():.2e}', flush=True)
    for sp in range(len(mos)):
        err = kao[sp] - dk_ref[sp]
        eo = lib.einsum('axpq,qj->axpj', err, mos[sp])
        oo = lib.einsum('pi,axpj->axij', mos[sp], eo)
        vo = lib.einsum('pv,axpj->axvj', vir[sp], eo)
        print(f'   spin {sp}: dK in AOs max err {abs(err).max():.2e} rms {(err**2).mean()**.5:.2e} (max |dK| '
              f'{abs(dk_ref[sp]).max():.3f}); oo max {abs(oo).max():.2e}; vo max {abs(vo).max():.2e} rms '
              f'{(vo**2).mean()**.5:.2e}; vo of the 50 lowest virtuals rms {(vo[:,:,:50]**2).mean()**.5:.2e}', flush=True)
