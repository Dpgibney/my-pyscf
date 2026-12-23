'''The second-derivative exchange term ek of sgx.sgx_hess by its two parts, T2 (both derivatives on the analytic
pair) and M34 (one on the grid pair), each on SGX grids of several levels, from stored orbitals: how each part
converges with the level, and every combination against the exact term (REF_NPZ of k_terms.py) and by the change
of the frequencies that its error alone makes on a stored Hessian of the same orbitals (the exact one).
The module returns only their sum: it is run here from its source with two lines added that keep the parts.
Usage: ek_levels.py XYZ|NAME ORB_NPZ REF_NPZ HESSIAN_NPY [--spin N] [--levels 0,1,2,3]'''
import argparse, time, types
import numpy
from pyscf.hessian import rhf as rhf_hess, thermo
from pyscf.sgx import sgx_hess as _orig
from common import load, assemble_ek

src = open(_orig.__file__).read()
anchor = "        m = m34.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)\n"
assert src.count(anchor) == 1
sgx_hess = types.ModuleType('sgx_hess_parts')
sgx_hess.__file__ = _orig.__file__
exec(compile(src.replace(anchor, anchor + "        global LAST\n        LAST = (t2.copy(), m.copy())\n"),
             _orig.__file__, 'exec'), sgx_hess.__dict__)

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('orb'); p.add_argument('ref'); p.add_argument('hessian')
p.add_argument('--spin', type=int, default=0); p.add_argument('--levels', default='0,1,2,3')
a = p.parse_args()
levels = [int(x) for x in a.levels.split(',')]
mol, mf, mos, vir, (omega, alpha, hyb) = load(a.mol, a.orb, a.spin)
r = numpy.load(a.ref)
ek_ref = hyb * r['ek'] + (alpha - hyb) * r['ek_lr']
natm = mol.natm
offd = ~numpy.eye(natm, dtype=bool)
h0 = numpy.load(a.hessian)
f0 = thermo.harmonic_analysis(mol, h0, imaginary_freq=False)['freq_wavenumber']
fac = 1 if a.spin else 2        # the Hessian has -ek of the two spins; a restricted ek is that of one
parts = {}
for level in levels:
    sgx = rhf_hess._sgx_response_scf(mf, level, log_label=None).with_df
    t = time.perf_counter()
    sgx_hess.get_k_deriv(sgx, mos, omega, (hyb, alpha - hyb), with_kocc=False)
    parts[level] = sgx_hess.LAST
    print(f'level {level}: {sgx.grids.weights.size} points, {time.perf_counter() - t:.1f} s', flush=True)
top = levels[-1]
sym = {l: parts[l][1] + parts[l][1].transpose(1, 0, 3, 2) for l in levels}
print(f'T2, largest difference from level {top}: ' +
      ', '.join(f'level {l} {abs(parts[l][0] - parts[top][0])[offd].max():.2e}' for l in levels[:-1]))
print(f'M34 + M34^T, largest difference from level {top}: ' +
      ', '.join(f'level {l} {abs(sym[l] - sym[top])[offd].max():.2e}' for l in levels[:-1]))


def antisymmetric(t2, m):
    '''the sum over the other atoms that gives the block of an atom with itself: its antisymmetric part, which the
    module drops'''
    ek = 2 * t2 + m + m.transpose(1, 0, 3, 2)
    worst = 0
    for ia in range(natm):
        ek[ia, ia] = 0
        d = -ek[ia].sum(axis=0)
        worst = max(worst, abs(d - d.T).max() * .5)
    return worst


print('the block of an atom with itself from the sum over the other atoms, its antisymmetric part: ' +
      ', '.join(f'level {l} {antisymmetric(*parts[l]):.2e}' for l in levels))
for lt in levels:
    for lm in levels:
        ek = assemble_ek(parts[lt][0], parts[lm][1])
        f = thermo.harmonic_analysis(mol, h0 - fac * (ek - ek_ref), imaginary_freq=False)['freq_wavenumber']
        k = abs(f - f0).argmax()
        e = ek - ek_ref
        print(f'T2 on level {lt}, M34 on level {lm}: ek off-diagonal blocks max err {abs(e)[offd].max():.2e} rms '
              f'{(e[offd]**2).mean()**.5:.2e}; of an atom with itself {abs(e)[~offd].max():.2e}; frequencies: max '
              f'{abs(f - f0).max():.3f} cm-1 (mode at {f0[k]:.0f}), rms {((f - f0)**2).mean()**.5:.3f}', flush=True)
