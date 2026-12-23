'''How local the atom-resolved XC terms of a Hessian are: the weighted kernel potentials of the 3 natm nuclear
perturbations that the XC Fock derivative (hessian.rks/uks._get_vxc_deriv1, with the grid response) hands to its
kernel (numint._FusedXC.dot_ao_mo) for every group of 112 grid points, from saved orbitals. The kernel leaves a
(perturbation, group) out only where its potential is exactly zero. This counts how many it would leave out with a
threshold on the largest value of the potential in the group, or with a distance between the atom and the group,
and what that leaves out of the potential. Nothing is contracted: the kernel and the parts that do not depend on
the perturbations are replaced by no-ops, so the Fock derivative itself is not made.
Usage: xc_locality.py CAFFEINE|XYZ NPZ [--spin N] [--basis def2-tzvpd] [--mem MB] [--cutoff 1e-7]
  NPZ: mo_coeff, mo_occ, mo_energy of the converged SCF (wB97M-V, grids (99,590))'''
import argparse, time
import numpy
from pyscf import gto, dft, lib
from pyscf.dft import numint
from pyscf.grad import rks as rks_grad
from pyscf.hessian import rks as rks_hess, uks as uks_hess
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('npz'); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--mem', type=float, default=4000)
p.add_argument('--cutoff', type=float, default=1e-7)
a = p.parse_args()

GROUP = 112   # BLKSIZE * GEMM_NBLK of lib/dft/nr_numint_gemm.h
TAUS = [0, 1e-16, 1e-14, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-6]
RADII = [6, 9, 12, 16, 20, 25, 30]

atom = molecules.CAFFEINE if a.mol == 'CAFFEINE' else a.mol
mol = gto.M(atom=atom, basis=a.basis, spin=a.spin, verbose=0)
uks = a.spin != 0
mf = (dft.UKS if uks else dft.RKS)(mol, xc='wb97m-v')
mf.grids.atom_grid = (99, 590)
mf.nlcgrids.atom_grid = (50, 194)
mf.small_rho_cutoff = a.cutoff
z = numpy.load(a.npz)
mo_coeff, mo_occ, mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
assert mo_coeff.shape[-2] == mol.nao, (mo_coeff.shape, mol.nao)
dm = mf.make_rdm1(mo_coeff, mo_occ)
mf.grids.reset(); mf.nlcgrids.reset()
mf.initialize_grids(mol, dm)
mf.mo_coeff, mf.mo_occ, mf.mo_energy = mo_coeff, mo_occ, mo_energy
hobj = mf.Hessian()
hobj.grid_response = True
natm, nao = mol.natm, mol.nao
nset = 3 * natm
coords = mf.grids.coords
xyz = mol.atom_coords()
ext = xyz.max(0) - xyz.min(0)
d_at = numpy.linalg.norm(xyz[:, None] - xyz[None], axis=2)
print(f'{a.mol}: {natm} atoms, {nao} AOs, {"UKS" if uks else "RKS"} wB97M-V/{a.basis}, XC grid {coords.shape[0]} points '
      f'(small_rho_cutoff {a.cutoff:g}), {lib.num_threads()} threads; extent {ext.round(1)} Bohr, largest '
      f'interatomic distance {d_at.max():.1f} Bohr', flush=True)

S = {'pairs': 0, 'l1': 0., 'kept': numpy.zeros(len(TAUS)), 'l1_drop': numpy.zeros(len(TAUS)),
     'bound': numpy.zeros((len(TAUS), 2, nset)), 'within': numpy.zeros(len(RADII)), 'l1_beyond': numpy.zeros(len(RADII)),
     'bound_r': numpy.zeros((len(RADII), 2, nset)), 'calls': 0, 'max': 0.}
seen = {}

def record(self, ip0, ip1, wv, xctype, Q, out):
    wv = numpy.asarray(wv)
    m, ncomp, n = wv.shape
    k = seen.get((ip0, ip1), 0)
    seen[(ip0, ip1)] = k + m
    spin, k0 = divmod(k, nset)
    ng = -(-n // GROUP)
    w = numpy.abs(wv)
    pad = ng * GROUP - n
    if pad:
        w = numpy.pad(w, ((0, 0), (0, 0), (0, pad)))
    w = w.reshape(m, ncomp, ng, GROUP)
    gmax = w.max(axis=(1, 3))     # [m,ng]
    gl1 = w.sum(axis=(1, 3))
    c = coords[ip0:ip1]
    cen = numpy.array([c[i*GROUP:(i+1)*GROUP].mean(axis=0) for i in range(ng)])
    sets = k0 + numpy.arange(m)
    dist = numpy.linalg.norm(cen[None] - xyz[sets // 3][:, None], axis=2)
    S['calls'] += 1
    S['pairs'] += gmax.size
    S['l1'] += gl1.sum()
    S['max'] = max(S['max'], gmax.max())
    for i, tau in enumerate(TAUS):
        keep = gmax > tau if tau == 0 else gmax >= tau
        S['kept'][i] += keep.sum()
        drop = numpy.where(keep, 0, gl1)
        S['l1_drop'][i] += drop.sum()
        S['bound'][i, spin, sets] += drop.sum(axis=1)
    for i, r in enumerate(RADII):
        keep = dist <= r
        S['within'][i] += keep.sum()
        drop = numpy.where(keep, 0, gl1)
        S['l1_beyond'][i] += drop.sum()
        S['bound_r'][i, spin, sets] += drop.sum(axis=1)

def nothing(*args, **kwargs):
    return None

for name in dir(numint):
    cls = getattr(numint, name)
    if isinstance(cls, type):
        if 'dot_ao_mo' in vars(cls):
            cls.dot_ao_mo = record
        if 'dot_terms_owner_mo' in vars(cls):
            cls.dot_terms_owner_mo = nothing
for name in ('_gga_grad_sum_', '_tau_grad_dot_', '_d1_dot_'):
    setattr(rks_grad, name, nothing)

t0 = time.perf_counter()
if uks:
    mocc = [mo_coeff[s][:, mo_occ[s] > 0] for s in range(2)]
    occ = tuple(numpy.zeros((natm, 3, nao, mocc[s].shape[1])) for s in range(2))
    uks_hess._get_vxc_deriv1(hobj, mo_coeff, mo_occ, a.mem, occ_out=occ)
else:
    occ = numpy.zeros((natm, 3, nao, int((mo_occ > 0).sum())))
    rks_hess._get_vxc_deriv1(hobj, mo_coeff, mo_occ, a.mem, occ_out=occ)
nspin = 2 if uks else 1
assert all(v == nspin * nset for v in seen.values()), 'the sets of a block did not add up'
print(f'{time.perf_counter() - t0:.0f} s; {S["calls"]} kernel calls, {S["pairs"]:.4g} (perturbation, group) pairs of '
      f'{GROUP} points, largest weighted potential {S["max"]:.2e}', flush=True)
print('threshold on the largest value in the group: pairs kept, share of sum |potential| left out, largest sum over '
      'the left-out points of one perturbation (a bound of the change of a matrix element for AO x MO values up to 1)')
for i, tau in enumerate(TAUS):
    print(f'  {tau:8.0e}   {S["kept"][i] / S["pairs"]:7.4f}   {S["l1_drop"][i] / S["l1"]:9.2e}   {S["bound"][i].max():9.2e}')
print('distance between the atom and the group (Bohr): pairs kept, share left out, the same bound')
for i, r in enumerate(RADII):
    print(f'  {r:8.0f}   {S["within"][i] / S["pairs"]:7.4f}   {S["l1_beyond"][i] / S["l1"]:9.2e}   {S["bound_r"][i].max():9.2e}')
