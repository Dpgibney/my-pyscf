'''The VV10 part of the CPHF response on coarser grids, measured on a converged CPHF solution: for the first-order
orbitals of a Hessian (audit_profile.py --save-cphf) and the orbitals of its SCF (--save), the VV10 response of
all perturbations on the grids of each level, its time, and its difference to that of the reference level in the
measure of the CPHF solver, the norm of the virtual block divided by the orbital energy differences (the
solver stops at cphf_residual_tol = 1e-4). This is the residual that the solution of a CPHF with the VV10
response on the coarser grids has in the equations of the reference: what a two-level CPHF has to correct.
Usage: vv10_levels.py XYZ|NAME --orb NPZ --cphf PREFIX [--spin 0] [--basis def2-tzvpd] [--levels 1,0]
           [--xc-levels 2,1] [--max-memory 12000]
  --levels      the first is the reference (the examples' response grids are level 1); "scf" is mf.nlcgrids
                itself, atom_grid (50,194)
  --xc-levels   the same for the XC kernel's response (the examples' response grids are level 2), from the
                density matrices (NumInt.nr_rks_fxc / nr_uks_fxc)
No SCF is run and nothing but these responses is evaluated (no solvent, no J/K).'''
import argparse, time
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--orb', required=True); p.add_argument('--cphf', required=True)
p.add_argument('--spin', type=int, default=0); p.add_argument('--basis', default='def2-tzvpd')
p.add_argument('--levels', default='1,0'); p.add_argument('--max-memory', type=float, default=12000)
p.add_argument('--xc', default='wb97m-v'); p.add_argument('--xc-levels')
a = p.parse_args()

atom = getattr(molecules, a.mol, a.mol)
mol = gto.M(atom=atom, basis=a.basis, spin=a.spin, verbose=0, max_memory=a.max_memory)
UKS = a.spin != 0
mf = (dft.UKS if UKS else dft.RKS)(mol, xc=a.xc)
mf.nlcgrids.atom_grid = (50, 194)
z = numpy.load(a.orb)
mo_coeff, mo_occ, mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
if not UKS:
    mo_coeff, mo_occ, mo_energy = mo_coeff[None], mo_occ[None], mo_energy[None]
nspin = len(mo_coeff)
mocc = [mo_coeff[s][:,mo_occ[s] > 0] for s in range(nspin)]
nocc = [c.shape[1] for c in mocc]
tags = 'ab' if UKS else ['']
mo1 = [numpy.load(f'{a.cphf}_mo1{t}.npy') for t in tags]      # [natm,3,nao,nocc] of each spin
natm, nao = mo1[0].shape[0], mo1[0].shape[2]
nset = natm * 3
mo1 = [m.reshape(nset, nao, -1) for m in mo1]
print(f'{a.mol}: {natm} atoms, {nao} AOs, occupied {nocc}, {"UKS" if UKS else "RKS"} {a.xc}, {nset} perturbations, '
      f'{lib.num_threads()} threads')

# the orbitals are those of the run that made mo1? Its occupied block is -1/2 of the overlap derivative's
s = mol.intor('int1e_ovlp')
s1a = -mol.intor('int1e_ipovlp', comp=3)
aoslices = mol.aoslice_by_atom()
worst = 0
for sp in range(nspin):
    for ia in (0, natm - 1):
        p0, p1 = aoslices[ia][2:]
        s1ao = numpy.zeros((3, nao, nao))
        s1ao[:,p0:p1] += s1a[:,p0:p1]
        s1ao[:,:,p0:p1] += s1a[:,p0:p1].transpose(0, 2, 1)
        s1oo = lib.einsum('pi,xpq,qj->xij', mocc[sp], s1ao, mocc[sp])
        oo = lib.einsum('pi,pq,xqj->xij', mocc[sp], s, mo1[sp][ia*3:ia*3+3])
        worst = max(worst, abs(oo + s1oo * .5).max())
print(f'occupied block of mo1 against -s1/2 with these orbitals: max difference {worst:.1e}')
assert worst < 1e-6, 'the orbitals are not those of the run that saved the CPHF solution'


def response(level):
    '''(v [nset, sum of nvir*nocc over the spins], seconds, points): the virtual-occupied blocks of the VV10
    response of the perturbations on the grids of level'''
    if level == 'scf':
        mf.second_nlcgrids = None
    else:
        mf.set_second_nlcgrids(int(level))
    grids = rks_hess._vv10_response_grids(mf)
    if grids.coords is None:
        grids.build(with_non0tab=True)
    t = time.perf_counter()
    if UKS:
        # as scf._response_functions' nlc_from_factors: the orbitals of both spins as one set
        q_all = numpy.hstack(mocc)
        a_all = numpy.concatenate(mo1, axis=2)
        vq = numpy.zeros((nset, nao, sum(nocc)))
        out = rks_hess.get_vnlc_resp_mo(mf, mol, q_all, numpy.ones(sum(nocc)), a_all, a.max_memory, vq, ao_out=True)
        assert out is not None
        v = [lib.einsum('pa,kpi->kai', mo_coeff[0], vq[:,:,:nocc[0]]),
             lib.einsum('pa,kpi->kai', mo_coeff[1], vq[:,:,nocc[0]:])]
    else:
        v = [numpy.zeros((nset, mo_coeff[0].shape[1], nocc[0]))]
        # hessian.rhf.gen_vind: the factors times 2 for the double occupancy
        out = rks_hess.get_vnlc_resp_mo(mf, mol, mo_coeff[0], mo_occ[0], mo1[0] * 2, a.max_memory, v[0])
        assert out is not None
    dt = time.perf_counter() - t
    vir = numpy.hstack([v[sp][:,mo_occ[sp] == 0].reshape(nset, -1) for sp in range(nspin)])
    return vir, dt, grids.weights.size


e_ai = numpy.hstack([(mo_energy[sp][mo_occ[sp] == 0][:,None] - mo_energy[sp][mo_occ[sp] > 0]).ravel()
                     for sp in range(nspin)])
levels = a.levels.split(',')
ref = None
for level in levels:
    # twice: the first call of a level builds its grids and the ground-state VV10 data
    v, dt0, npts = response(level)
    v, dt, npts = response(level)
    size = numpy.linalg.norm(v / e_ai, axis=1)
    line = (f'  level {level}: {npts} points, {dt:.1f} s ({dt0:.1f} s the first time), VV10 response / (e_a - e_i): '
            f'largest norm {size.max():.2e}')
    if ref is None:
        ref = v
    else:
        d = numpy.linalg.norm((v - ref) / e_ai, axis=1)
        line += (f'; difference to level {levels[0]}: largest {d.max():.2e}, median {numpy.median(d):.2e}, '
                 f'{numpy.count_nonzero(d > 1e-4)} of {nset} above 1e-4, {numpy.count_nonzero(d > 2.5e-5)} above 2.5e-5')
    print(line, flush=True)


def xc_response(level):
    '''As response(), for the XC kernel on the grids of level'''
    grids = dft.gen_grid.Grids(mol)
    grids.level = int(level)
    grids.build(with_non0tab=True)
    ni = mf._numint
    t = time.perf_counter()
    if UKS:
        dm1 = [numpy.matmul(mo1[sp], mocc[sp].T) for sp in range(2)]
        dm1 = numpy.asarray([d + d.transpose(0, 2, 1) for d in dm1])
        rho0, vxc, fxc = ni.cache_xc_kernel(mol, grids, mf.xc, mo_coeff, mo_occ, 1)
        v1 = ni.nr_uks_fxc(mol, grids, mf.xc, None, dm1, 0, 1, rho0, vxc, fxc, max_memory=a.max_memory * .5)
        v = [lib.einsum('pa,kpq,qi->kai', mo_coeff[sp], v1[sp], mocc[sp]) for sp in range(2)]
    else:
        dm1 = numpy.matmul(mo1[0] * 2, mocc[0].T)
        dm1 = dm1 + dm1.transpose(0, 2, 1)
        rho0, vxc, fxc = ni.cache_xc_kernel(mol, grids, mf.xc, mo_coeff[0], mo_occ[0], 0)
        v1 = ni.nr_rks_fxc(mol, grids, mf.xc, None, dm1, 0, 1, rho0, vxc, fxc, max_memory=a.max_memory * .5)
        v = [lib.einsum('pa,kpq,qi->kai', mo_coeff[0], v1, mocc[0])]
    dt = time.perf_counter() - t
    vir = numpy.hstack([v[sp][:,mo_occ[sp] == 0].reshape(nset, -1) for sp in range(nspin)])
    return vir, dt, grids.weights.size


if a.xc_levels:
    levels = a.xc_levels.split(',')
    ref = None
    for level in levels:
        v, dt, npts = xc_response(level)
        size = numpy.linalg.norm(v / e_ai, axis=1)
        line = (f'  XC level {level}: {npts} points, {dt:.1f} s (from the density matrices), XC response / (e_a - e_i): '
                f'largest norm {size.max():.2e}')
        if ref is None:
            ref = v
        else:
            d = numpy.linalg.norm((v - ref) / e_ai, axis=1)
            line += (f'; difference to level {levels[0]}: largest {d.max():.2e}, median {numpy.median(d):.2e}, '
                     f'{numpy.count_nonzero(d > 1e-4)} of {nset} above 1e-4')
        print(line, flush=True)
