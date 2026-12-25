'''The Hessian terms of the 57-atom doublet's CPHF solved again (audit_profile.py --steps cphf, cphf_terms.npy)
against those of the stored solution of 2026-12-23.

    check_stored_solution.py TERMS.npy OUT.npz [--natoms 4]

A solution's Hessian terms are exact to second order in the residuals only with the correction that the solver returns
beside the orbitals (second_order of hessian.uhf.solve_mo1), and the stored files hold the orbitals alone. So the
operator of the CPHF is applied once to the stored orbitals of the atoms with the largest differences
(ucphf.solve_residual started from them and stopped at once), which gives their correction. Run it through
bench/diag/cpu_audit/prun.sh from the workspace root; about four minutes at 8 threads for 4 atoms.'''
import argparse
import time, numpy
from unittest import mock
from pyscf import gto, dft, lib
from pyscf.scf import ucphf
from pyscf.hessian import rhf as rhf_hess, uhf as uhf_hess
ap = argparse.ArgumentParser()
ap.add_argument('terms')
ap.add_argument('out')
ap.add_argument('--natoms', type=int, default=4)
args = ap.parse_args()
P = 'scratch/big57/e2e/'
mol = gto.M(atom='bench/diag/wb97mv/uks_ts_audit/fmnh_hnco.xyz', basis='def2-tzvp', spin=1, verbose=0)
natm = mol.natm
z = numpy.load(P + 'scf.npz')
mf = dft.UKS(mol, xc='wb97m-v'); mf.max_memory = 12000
mf.grids.atom_grid = (99, 590); mf.nlcgrids.atom_grid = (50, 194); mf.small_rho_cutoff = 1e-7
mf = mf.SMD(); mf.with_solvent.solvent = 'water'
mf.set_second_grids(2); mf.set_second_nlcgrids(1)
mf.mo_coeff, mf.mo_occ, mf.mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
mf.with_solvent.build()
h1ao = [numpy.load(f'{P}cphf_h1ao{t}.npy', mmap_mode='r') for t in 'ab']
h1occ, mo1, e1 = ([numpy.load(f'{P}cphf_{n}{t}.npy') for t in 'ab'] for n in ('h1occ', 'mo1', 'e1'))
class H1:
    def __init__(self, h): self.h = h
    def __getitem__(self, ia): return numpy.array(self.h[ia])
h1ao = [H1(h) for h in h1ao]
occ = [o > 0 for o in mf.mo_occ]
t = time.perf_counter()
ref = sum(rhf_hess._hess_elec_mo1(mol, range(natm), h1ao[s], mo1[s], e1[s], mf.mo_coeff[s][:, occ[s]],
                                  mf.mo_energy[s][occ[s]], max_memory=4000, h1occ=h1occ[s]) for s in range(2)) * 2
new = numpy.load(args.terms)
low = numpy.tril(numpy.ones((natm, natm), dtype=bool))
d = new - ref
print(f'with the new solution\'s own second-order term, against the stored solution without one: max |d| {abs(d)[low].max():.2e} ({time.perf_counter() - t:.0f} s)', flush=True)
size = abs(d).max(axis=(2, 3)) * low
atoms = []
while len(atoms) < args.natoms:
    i, j = numpy.unravel_index(size.argmax(), size.shape)
    atoms += [k for k in dict.fromkeys((int(i), int(j))) if k not in atoms]
    size[i, j] = 0
atoms = sorted(atoms[:args.natoms])
n = len(atoms)
print('atoms', atoms, 'largest difference among their pairs', f'{abs(d[numpy.ix_(atoms, atoms)])[numpy.tril(numpy.ones((n, n), dtype=bool))].max():.2e}', flush=True)
s = mol.intor('int1e_ovlp')
x0 = [lib.einsum('pq,xpi->xqi', s.dot(mf.mo_coeff[k]), mo1[k][atoms].reshape(3 * n, mol.nao, -1)) for k in range(2)]
hobj = mf.Hessian(); hobj.grid_response = True; hobj.sgx_response = True; hobj.sgx_response_auxbasis = 'aug_etb'
solve = ucphf.solve_residual
def from_stored(*a, **kwargs):
    kwargs['tol'] = 1e9             # the operator applied to the stored orbitals once, and the update from it
    return solve(*a, x0=x0, **kwargs)
second = {}
with lib.temporary_env(mf.with_solvent, equilibrium_solvation=True):
    fx = rhf_hess._cphf_response(hobj, uhf_hess.gen_vind, None, mf.mo_coeff, mf.mo_occ, 1e-4)[0]
    t = time.perf_counter()
    with mock.patch.object(ucphf, 'solve_residual', from_stored):
        m1, me1 = uhf_hess.solve_mo1(mf, mf.mo_energy, mf.mo_coeff, mf.mo_occ, h1ao, fx, atoms, residual_tol=1e-4,
                                     h1occ=h1occ, second_order=second, verbose=0)
second = second['de2']
once = sum(rhf_hess._hess_elec_mo1(mol, atoms, h1ao[k], m1[k], me1[k], mf.mo_coeff[k][:, occ[k]],
                                   mf.mo_energy[k][occ[k]], max_memory=4000, h1occ=h1occ[k]) for k in range(2)) * 2
numpy.savez(args.out, atoms=atoms, once=once, second=second)
low = numpy.tril(numpy.ones((n, n), dtype=bool))
sub = numpy.ix_(atoms, atoms)
def line(what, x):
    print(f'{what}: max {abs(x)[low].max():.2e}, rms {numpy.sqrt((x[low]**2).mean()):.1e}', flush=True)
print(f'one evaluation of the model\'s own operator on the stored orbitals of these atoms: {time.perf_counter() - t:.0f} s')
line('the new solution (with its second-order term) against the stored one as it is      ', new[sub] - ref[sub])
line('against the stored one after that evaluation, without its second-order term        ', new[sub] - once)
line('against the stored one after that evaluation, with its second-order term           ', new[sub] - once - second)
line('for comparison, the second-order term of that evaluation                           ', second)
