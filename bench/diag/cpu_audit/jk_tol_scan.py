'''The screening threshold of the two-electron second derivatives of a wB97M-V Hessian (hessian.rhf.hess_jk_energy,
the bound by two density elements; JK_ENERGY_TOL, 1e-13): the J + full-range K pass and the long-range K pass at
looser thresholds, their times, the change of the blocks ej - hyb ek - (alpha - hyb) ek_lr, and the change of the
frequencies when that change is added to a stored Hessian of the same orbitals.
Usage: jk_tol_scan.py XYZ ORB_NPZ HESSIAN_NPY --spin 1 [--basis def2-tzvpd] [--tols 1e-13,1e-12,1e-11,1e-10]'''
import argparse, time
import numpy
from pyscf import gto, dft, lib
from pyscf.hessian import rhf as rhf_hess, thermo

p = argparse.ArgumentParser()
p.add_argument('xyz'); p.add_argument('orb'); p.add_argument('hess'); p.add_argument('--spin', type=int, default=1)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--tols', default='1e-13,1e-12,1e-11,1e-10')
a = p.parse_args()
assert a.spin != 0, 'written for UKS'
mol = gto.M(atom=a.xyz, basis=a.basis, spin=a.spin, verbose=0)
z = numpy.load(a.orb)
mo, occ = z['mo_coeff'], z['mo_occ']
dms = numpy.array([mo[s][:, occ[s] > 0] @ mo[s][:, occ[s] > 0].T for s in range(2)])
dm0 = dms[0] + dms[1]
omega, alpha, hyb = dft.UKS(mol, xc='wb97m-v')._numint.rsh_and_hybrid_coeff('wb97m-v', spin=mol.spin)
h0 = numpy.load(a.hess)
f0 = thermo.harmonic_analysis(mol, h0)['freq_wavenumber']
print(f'{mol.natm} atoms, {mol.nao} AOs, {lib.num_threads()} threads; omega {omega}, alpha {alpha}, hyb {hyb}; '
      f'lowest frequencies of the stored Hessian {numpy.round(f0[:3].real, 1)}', flush=True)
assert rhf_hess.JK_ENERGY_DD_SCREEN

res = {}
for tol in [float(x) for x in a.tols.split(',')]:
    s1, s2 = [], []
    t = time.perf_counter()
    ej, ek = rhf_hess.hess_jk_energy(mol, dm0, dms, 2, tol=tol, stats=s1)
    t1 = time.perf_counter()
    with mol.with_range_coulomb(omega):
        ek_lr = rhf_hess.hess_jk_energy(mol, None, dms, 2, tol=tol, stats=s2)[1]
    t2 = time.perf_counter()
    res[tol] = (ej, ek, ek_lr, t1 - t, t2 - t1)
    print(f'tol {tol:.0e}: J + K {t1 - t:6.1f} s ({s1[0]:.3e} orbits), long-range K {t2 - t1:6.1f} s ({s2[0]:.3e} orbits)',
          flush=True)

tols = sorted(res, reverse=False)
ref = res[min(res)]

def blocks(r1, r2):
    '''the blocks with the first pass of r1 and the long-range pass of r2'''
    return r1[0] - hyb * r1[1] - (alpha - hyb) * r2[2]

d_ref = blocks(ref, ref)
print('first pass / long-range pass: time of the two, largest change of a block (J alone, K alone, long-range K alone), '
      'largest and mean change of a frequency (cm^-1)')
for t1 in sorted(res):
    for t2 in sorted(res):
        if t2 < t1:
            continue    # the exchange-only pass never tighter than the first
        d = blocks(res[t1], res[t2]) - d_ref
        h = h0 + d
        f = thermo.harmonic_analysis(mol, h)['freq_wavenumber']
        df = abs(f - f0)
        print(f'  {t1:.0e} / {t2:.0e}: {res[t1][3] + res[t2][4]:6.1f} s, {abs(d).max():.1e} '
              f'({abs(res[t1][0] - ref[0]).max():.1e}, {abs(res[t1][1] - ref[1]).max():.1e}, '
              f'{abs(res[t2][2] - ref[2]).max():.1e}), {df.max():.1e} {df.mean():.1e}; asymmetry of the change '
              f'{abs(d - d.transpose(1, 0, 3, 2)).max():.1e}', flush=True)
