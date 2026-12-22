'''The VV10 pair sums of the Hessian's response kernel (hessian.rks._VV10HessData.f_t: the pair kernels of each pair
of points applied to all trial densities in dgemm) in single precision: what it would cost in accuracy, and
what sgemm gains over dgemm here. Nothing of the tree is changed: the pair kernels of a sample of points against
all others are rebuilt in numpy from the formulas of lib/dft/nr_numint.c (vv10_f_t_matrix), checked against the
tree's f_t in double precision, then applied in float32 (kernels computed in double and rounded, products in
float32 per tile of columns, sums of the tiles in double: what a single-precision kernel would do).
Usage: vv10_fp32.py ORB_NPZ [--mol CAFFEINE] [--basis def2-tzvpd] [--nt 8] [--rows 512] [--level 1]
  ORB_NPZ    mo_coeff, mo_occ, mo_energy of the molecule (audit_profile.py --save)'''
import argparse, time
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess
import molecules

p = argparse.ArgumentParser()
p.add_argument('orb'); p.add_argument('--mol', default='CAFFEINE'); p.add_argument('--basis', default='def2-tzvpd')
p.add_argument('--nt', type=int, default=8); p.add_argument('--rows', type=int, default=512)
p.add_argument('--level', type=int, default=1); p.add_argument('--tile', type=int, default=256)
a = p.parse_args()

mol = gto.M(atom=getattr(molecules, a.mol.upper(), None) or a.mol, basis=a.basis, verbose=0)
mf = dft.RKS(mol, xc='wb97m-v')
mf.nlcgrids.atom_grid = (50, 194)
mf.set_second_nlcgrids(a.level)
z = numpy.load(a.orb)
mo_coeff, mo_occ, mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
dm0 = mf.make_rdm1(mo_coeff, mo_occ)
grids = rks_hess._vv10_response_grids(mf)
t = time.perf_counter()
vv = rks_hess._vv10_hess_data(mf, mol, dm0, 8000, grids)
n = vv.ngrids
print(f'{mol.natm} atoms, {mol.nao} AOs; VV10 response grid of level {a.level}: {vv.ngrids_full} points, {n} with '
      f'rho >= {rks_hess.NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD:g}; ground-state data {time.perf_counter() - t:.1f} s')

# trial densities as the CPHF's: a Q^T + Q a^T with a = C_vir x, x a random vector over the orbital energy differences
rng = numpy.random.default_rng(7)
mocc = mo_coeff[:, mo_occ > 0]
mvir = mo_coeff[:, mo_occ == 0]
de = mo_energy[mo_occ == 0][:, None] - mo_energy[mo_occ > 0]
dm1 = []
for k in range(a.nt):
    x = rng.standard_normal(de.shape) / de
    x /= numpy.linalg.norm(x)
    aq = mvir @ x @ mocc.T
    dm1.append(aq + aq.T)
rho1 = rks_hess._vv10_rho(mf._numint, mol, grids, numpy.array(dm1), 1, 8000)
rho_t = numpy.ascontiguousarray(rho1[:, 0, vv.mask])
gamma_t = 2 * numpy.einsum('ig,tig->tg', vv.nabla_rho, rho1[:, 1:4, vv.mask])
t = time.perf_counter()
ref_r, ref_g = vv.f_t(rho_t, gamma_t)
t_tree = time.perf_counter() - t
print(f'tree f_t of {a.nt} trial densities: {t_tree:.2f} s')

# the pair kernels of a sample of points i against all points j (vv10_f_t_matrix)
rows = numpy.sort(rng.choice(n, size=min(a.rows, n), replace=False))
xyz = vv.coords
om, ka = vv.omega, vv.kappa
pp = vv.rho * vv.domega_drho
qq = vv.rho * vv.dkappa_drho
uu = vv.rho * vv.domega_dgamma
r2 = ((xyz[rows, None, :] - xyz[None, :, :])**2).sum(axis=2)
gi = r2 * om[rows, None] + ka[rows, None]
gj = r2 * om[None, :] + ka[None, :]
gt = gi + gj
g2 = gi * gj
d = 1. / (g2 * gt)
dd = d * d
h1 = dd * (g2 + gi * gt)
h2 = dd * (g2 + gj * gt)
e = 2 * dd * d * g2 * (g2 + gt * gt)
si = r2 * pp[rows, None] + qq[rows, None]
sj = r2 * pp[None, :] + qq[None, :]
ti = r2 * uu[rows, None]
tj = r2 * uu[None, :]
u2 = sj * e - h2
u1 = si * e - h1
M = {'rr': si * u2 - sj * h1 + d, 'rg': tj * u1, 'gr': ti * u2, 'gg': ti * tj * e}
del r2, gi, gj, gt, g2, d, dd, h1, h2, e, si, sj, ti, tj, u2, u1
W = {'r': (vv.weights * rho_t).T.copy(), 'g': (vv.weights * gamma_t).T.copy()}   # [n, nt]

# the local terms (VXC_vv10nlc_hessian_eval_f_t)
rho = vv.rho
l_rr = (2 * vv.domega_drho * vv.W + 2 * vv.dkappa_drho * vv.U
        + rho * (vv.d2omega_drho2 * vv.W + vv.d2kappa_drho2 * vv.U + vv.dkappa_drho**2 * vv.A
                 + vv.domega_drho**2 * vv.C + 2 * vv.domega_drho * vv.dkappa_drho * vv.B))
l_gr = (vv.domega_dgamma * vv.W
        + rho * (vv.d2omega_drho_dgamma * vv.W + vv.domega_dgamma * (vv.dkappa_drho * vv.B + vv.domega_drho * vv.C)))
l_gg = rho * (vv.d2omega_dgamma2 * vv.W + vv.domega_dgamma**2 * vv.C)


def f_t(dtype):
    '''(pair sums of f_rho, of f_gamma) [nt, rows] with the products in dtype per tile of columns'''
    sr = numpy.zeros((len(rows), a.nt))
    sg = numpy.zeros((len(rows), a.nt))
    for j0 in range(0, n, a.tile):
        j1 = min(n, j0 + a.tile)
        wr = W['r'][j0:j1].astype(dtype)
        wg = W['g'][j0:j1].astype(dtype)
        sr += (M['rr'][:, j0:j1].astype(dtype) @ wr + M['rg'][:, j0:j1].astype(dtype) @ wg).astype(numpy.double)
        sg += (M['gr'][:, j0:j1].astype(dtype) @ wr + M['gg'][:, j0:j1].astype(dtype) @ wg).astype(numpy.double)
    return sr.T, sg.T


def with_local(sr, sg):
    fr = -1.5 * sr + l_rr[rows] * rho_t[:, rows] + l_gr[rows] * gamma_t[:, rows]
    fg = -1.5 * sg + l_gr[rows] * rho_t[:, rows] + l_gg[rows] * gamma_t[:, rows]
    return fr, fg


s64 = f_t(numpy.float64)
s32 = f_t(numpy.float32)
f64 = with_local(*s64)
f32 = with_local(*s32)
for name, x64, x32, ref, s in (('f_rho_t', f64[0], f32[0], ref_r[:, rows], s64[0]),
                               ('f_gamma_t', f64[1], f32[1], ref_g[:, rows], s64[1])):
    scale = abs(ref).max()
    print(f'{name}: max |value| {scale:.3e}, of its pair sums {1.5 * abs(s).max():.3e}; numpy double against the '
          f'tree {abs(x64 - ref).max() / scale:.1e} (relative to the largest value); single precision against '
          f'double: {abs(x32 - x64).max() / scale:.1e} of the largest value, largest relative error of an element '
          f'above 1e-3 of the largest {(abs(x32 - x64) / abs(x64))[abs(x64) > 1e-3 * scale].max():.1e}')

# what the products gain: the shapes of the kernel (a 256-point tile by nt trial densities, both directions)
for nt in (a.nt, 72):
    A64 = rng.standard_normal((256, 256)); B64 = rng.standard_normal((256, nt))
    A32 = A64.astype(numpy.float32); B32 = B64.astype(numpy.float32)
    reps = 4000
    t = time.perf_counter()
    for i in range(reps):
        A64 @ B64
    t64 = time.perf_counter() - t
    t = time.perf_counter()
    for i in range(reps):
        A32 @ B32
    t32 = time.perf_counter() - t
    print(f"numpy's BLAS, (256 x 256) (256 x {nt}) products: double {t64 / reps * 1e6:.1f} us, single "
          f'{t32 / reps * 1e6:.1f} us, ratio {t64 / t32:.2f}')
