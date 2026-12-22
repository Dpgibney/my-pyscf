'''What a CPHF preconditioner with the Coulomb coupling would save. cphf.solve_residual makes its trial vectors
from the residuals over the orbital energy differences, r / D with D = e_a - e_i; here they are P^-1 r with
  j      P = D + 4 (ai|bj)                    the Coulomb part of the response operator (RKS), exact integrals
  jri    P = D + 4 sum_P (ai|P)(P|bj)         the same with the integrals of a fitting basis (--auxbasis)
  jq     jri + the reaction field of the solvent, 4 (ai|g) Q (g|bj) with q = Q v of the PCM (--solvent only)
P is built explicitly and factorized (small molecules only): this measures the best case of such a
preconditioner in cycles and trial vectors, not its cost. The solver, its convergence test (the residual over
D) and the response are the tree's: cphf._orthonormal_rows is given other rows. H1 is made once; each variant
solves the equations and gives the CPHF part of the Hessian.
Usage: cphf_precond.py XYZ|NAME [--basis def2-svp] [--solvent none|water] [--xc wb97m-v] [--variants diag,j,jri]
       [--auxbasis aug_etb] [--tol 1e-4] [--grids 3] [--sgx-response]'''
import argparse, time
import numpy, scipy.linalg
from pyscf import gto, dft, df, lib, ao2mo
from pyscf.scf import cphf
from pyscf.hessian import rhf as rhf_hess
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--basis', default='def2-svp'); p.add_argument('--solvent', default='none')
p.add_argument('--xc', default='wb97m-v'); p.add_argument('--variants', default='diag,j,jri')
p.add_argument('--auxbasis', default='aug_etb'); p.add_argument('--tol', type=float, default=1e-4)
p.add_argument('--charge', type=int, default=0); p.add_argument('--sgx-response', action='store_true')
a = p.parse_args()

mol = gto.M(atom=getattr(molecules, a.mol.upper(), None) or a.mol, basis=a.basis, charge=a.charge, verbose=0)
mf = dft.RKS(mol, xc=a.xc)
mf.grids.atom_grid = (99, 590)
mf.nlcgrids.atom_grid = (50, 194)
if a.solvent != 'none':
    mf = mf.SMD()
    mf.with_solvent.solvent = a.solvent
mf.two_level = True
mf.set_second_grids(2)
mf.set_second_nlcgrids(1)
t = time.perf_counter()
mf.kernel()
mo_energy, mo_coeff, mo_occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
co = mo_coeff[:, mo_occ > 0]
cv = mo_coeff[:, mo_occ == 0]
nocc, nvir = co.shape[1], cv.shape[1]
ndim = nocc * nvir
d = (mo_energy[mo_occ == 0][:, None] - mo_energy[mo_occ > 0]).ravel()
print(f'{mol.natm} atoms, {mol.nao} AOs, {nocc} occupied and {nvir} virtual orbitals: {ndim} pairs; '
      f'{a.xc}/{a.basis}, solvent {a.solvent}; SCF {time.perf_counter() - t:.0f} s, E = {mf.e_tot:.10f}, '
      f'gap {d.min():.3f} Eh', flush=True)

hobj = mf.Hessian()
hobj.cphf_residual_tol = a.tol
if a.sgx_response:
    hobj.sgx_response = True
    hobj.sgx_response_auxbasis = 'aug_etb'
atmlst = range(mol.natm)
log = lib.logger.new_logger(hobj, 0)
t = time.perf_counter()
split = rhf_hess._MAKE_H1_SPLIT.get(getattr(hobj.make_h1, '__func__', None))
h1occ = None
if split is None:
    h1ao = hobj.make_h1(mo_coeff, mo_occ, None, atmlst, log)
else:
    h1ao, h1occ = split(hobj, mo_coeff, mo_occ, None, atmlst, log)
print(f'H1: {time.perf_counter() - t:.0f} s', flush=True)


# a random vector, its density as hessian.rhf.gen_vind makes it, and the Coulomb response of it
xr = numpy.random.default_rng(3).standard_normal((nvir, nocc))
dmr = 2 * cv @ xr @ co.T
dmr = dmr + dmr.T
vjr = cv.T @ dft.RKS(mol).get_j(mol, dmr) @ co


def coupling(kind):
    '''The factorized P of a variant'''
    t = time.perf_counter()
    if kind == 'j':
        k = ao2mo.general(mol, (cv, co, cv, co), compact=False)
    else:
        auxmol = df.addons.make_auxmol(mol, df.aug_etb(mol) if a.auxbasis == 'aug_etb' else a.auxbasis)
        j3c = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s1')                 # [nao,nao,naux]
        b = lib.einsum('pa,pqL,qi->aiL', cv, j3c, co).reshape(ndim, -1)
        j3c = None
        low = scipy.linalg.cholesky(auxmol.intor('int2c2e'), lower=True)
        b = scipy.linalg.solve_triangular(low, b.T, lower=True).T                  # [ndim,naux]
        k = lib.dot(b, b.T)
        b = None
    k *= 4
    got = (k @ xr.ravel()).reshape(nvir, nocc)
    print(f'  check of the Coulomb block against mf.get_j: {abs(got - vjr).max():.1e} of {abs(vjr).max():.1e}',
          flush=True)
    if kind == 'jq':
        pcm = mf.with_solvent
        grids = pcm.surface['grid_coords']
        fakemol = gto.fakemol_for_charges(grids, expnt=pcm.surface['charge_exp']**2)
        v = df.incore.aux_e2(mol, fakemol, 'int3c2e', aosym='s1')                  # [nao,nao,ng]
        v = lib.einsum('pa,pqg,qi->aig', cv, v, co).reshape(ndim, -1)
        # PCM._B_dot_x: the potential of a density is -(g|dm), its charges q = sym(K^-1 R) of it and the
        # Fock term -(mu nu|g) q: (mu nu|g) Q (g|dm) with Q = sym(K^-1 R), negative (screening)
        mats = pcm._intermediates
        q = numpy.linalg.solve(numpy.asarray(mats['K']), numpy.asarray(mats['R']))
        q = (q + q.T) * .5
        kq = lib.dot(lib.dot(v, q), v.T) * 4
        v = None
        got = (kq @ xr.ravel()).reshape(nvir, nocc)
        want = cv.T @ pcm._B_dot_x(dmr[None])[0] @ co
        print(f'  check of the reaction-field block against PCM._B_dot_x: {abs(got - want).max():.1e} of '
              f'{abs(want).max():.1e}', flush=True)
        k += kq
        kq = None
    k[numpy.diag_indices(ndim)] += d
    sym = abs(k - k.T).max()
    w = numpy.linalg.eigvalsh(k) if ndim < 4000 else None
    fac = scipy.linalg.lu_factor(k, overwrite_a=True)
    print(f'  {kind}: P of {ndim} pairs in {time.perf_counter() - t:.0f} s (asymmetry {sym:.1e}'
          + (f', eigenvalues {w.min():.3f} to {w.max():.1f}' if w is not None else '') + ')', flush=True)
    return fac


orig = cphf._orthonormal_rows
state = {'fac': None, 'cycles': []}


def rows(t, vs, drop):
    if state['fac'] is not None:
        t = scipy.linalg.lu_solve(state['fac'], (t * d).T).T
        t = numpy.ascontiguousarray(t)
    q, sizes = orig(t, vs, drop)
    state['cycles'].append(len(q))
    return q, sizes


cphf._orthonormal_rows = rows
mocc = co
ref = None
for kind in a.variants.split(','):
    state['fac'] = None if kind == 'diag' else coupling(kind)
    state['cycles'] = []
    t = time.perf_counter()
    mo1, mo_e1 = hobj.solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao, None, atmlst, 4000, log, h1occ=h1occ)
    dt = time.perf_counter() - t
    de2 = rhf_hess._hess_elec_mo1(mol, atmlst, h1ao, mo1, mo_e1, mocc, mo_energy[mo_occ > 0], max_memory=4000,
                                  h1occ=h1occ) * 4
    # hess_elec reads the blocks [i, j <= i]
    de2 = numpy.array([de2[i, j] for i in range(mol.natm) for j in range(i + 1)])
    if ref is None:
        ref = de2
    cyc = state['cycles']
    print(f'{kind:5s} {len(cyc)} cycles after the uncoupled solution, trial vectors {cyc} = {sum(cyc)}, '
          f'{3 * mol.natm + sum(cyc)} responses of a density, {dt:.0f} s; CPHF part of the Hessian against the '
          f'first variant: {abs(de2 - ref).max():.1e} Eh/Bohr^2', flush=True)
    state['fac'] = None
