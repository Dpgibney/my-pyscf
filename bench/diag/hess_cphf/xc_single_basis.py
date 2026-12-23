'''The rounding error of the single-precision XC response (the keywords single and single_sets of NumInt's
rks_fxc_mo) against the conditioning of the basis: for small molecules in bases with more and more nearly linearly
dependent AOs, the response of first-order orbitals with random virtual-occupied blocks over the orbital energy
differences (as a CPHF solver's trial vectors) against double precision:
- as they are, with every AO row rounded and with the rows of numint.single_precision_rows in double precision
  (the bound A): what the rows alone do for vectors whose AO coefficients are large;
- with numint.single_precision_sets too, as the response functions call the kernel: how many of them it leaves to
  the double-precision kernel, and the error of the others;
- with their weight on the orbitals of large AO coefficients reduced until the norm of the AO coefficients is
  --ratio times that of the orbital coefficients (what single_precision_sets admits at the most is 3 A): the error
  at the edge of what is taken in single precision.
The error is the norm of the virtual-occupied block over the orbital energy differences, the measure of the
solver's residuals, as a fraction of that of the response; the largest over the vectors.
Usage: xc_single_basis.py [CASE,...] [--amp 16] [--ratio 45] [--nset 12]
Cases: see CASES (molecule, basis); PBE on grids (75,302) with density fitting for the SCF, whose orbitals alone
matter here.'''
import argparse, time
import numpy
from pyscf import gto, dft, lib
from pyscf.dft import numint

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
DIMER = WATER + '; O 0.3 0.4 3.0; H 0.9 -0.2 3.4; H -0.5 0.1 3.5'
BENZENE = '; '.join(f'{el} {r * numpy.cos(i * numpy.pi / 3):.6f} {r * numpy.sin(i * numpy.pi / 3):.6f} 0'
                    for el, r in (('C', 1.3915), ('H', 2.4715)) for i in range(6))
# "atz+": aug-cc-pVTZ with one more primitive of each angular momentum, at the smallest exponent over 2.5
CASES = {
    'water_tzvp': (WATER, 'def2-tzvp'),
    'water_tzvpd': (WATER, 'def2-tzvpd'),
    'water_atz': (WATER, 'aug-cc-pvtz'),
    'water_atz+': (WATER, 'atz+'),
    'water_aqz': (WATER, 'aug-cc-pvqz'),
    'dimer_tzvpd': (DIMER, 'def2-tzvpd'),
    'dimer_atz': (DIMER, 'aug-cc-pvtz'),
    'dimer_atz+': (DIMER, 'atz+'),
    'benzene_tzvpd': (BENZENE, 'def2-tzvpd'),
    'benzene_atz': (BENZENE, 'aug-cc-pvtz'),
    'benzene_atz+': (BENZENE, 'atz+'),
}


def more_diffuse(name, elements, ratio=2.5):
    out = {}
    for el in elements:
        shells = gto.basis.load(name, el)
        smallest = {}
        for shell in shells:
            exps = [row[0] for row in shell[1:] if isinstance(row, (list, tuple))]
            smallest[shell[0]] = min(smallest.get(shell[0], 1e99), min(exps))
        out[el] = shells + [[l, [e / ratio, 1.]] for l, e in sorted(smallest.items())]
    return out


p = argparse.ArgumentParser()
p.add_argument('cases', nargs='?', default=','.join(CASES)); p.add_argument('--amp', type=float, default=16)
p.add_argument('--ratio', type=float, default=45)
p.add_argument('--nset', type=int, default=12); p.add_argument('--xc', default='pbe')
a = p.parse_args()
print(f'{lib.num_threads()} threads, {a.xc}, {a.nset} random first-order orbitals, A = {a.amp:g}; errors as fractions '
      'of the response, largest over the vectors')
print('%-14s %5s %9s %9s | %-41s | %-27s | %s' % (
    'case', 'AOs', 'min eig S', 'rms |P_i|', 'as they are: |AO|/|MO|, all rounded, rows', 'with single_sets: kept, error',
    f'|AO|/|MO| reduced to {a.ratio:g}: rows double, kept, error'))
for case in a.cases.split(','):
    atom, basis = CASES[case]
    if basis == 'atz+':
        basis = more_diffuse('aug-cc-pvtz', sorted({x.split()[0] for x in atom.split(';')}))
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = dft.RKS(mol, xc=a.xc).density_fit()
    mf.grids.atom_grid = (75, 302)
    mf.conv_tol = 1e-10
    mf.kernel()
    if not mf.converged:
        print('%-14s SCF not converged' % case, flush=True)
        continue
    mo, occ, e = mf.mo_coeff, mf.mo_occ, mf.mo_energy
    nao, nmo = mo.shape
    mocc = numpy.asarray(mo[:,occ > 0], order='C')
    nocc = mocc.shape[1]
    vir = occ == 0
    e_ai = e[vir][:,None] - e[~vir]
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    fxc = ni.cache_xc_kernel(mol, mf.grids, mf.xc, mo, occ, 0)[2]
    fused = numint._fused_xc_mo(ni, mol, mf.grids, xctype, 4000, spin=0)
    rows = numint.single_precision_rows(mo, a.amp)
    numpy.random.seed(5)
    x0 = numpy.zeros((a.nset, nmo, nocc))
    x0[:,vir] = (numpy.random.rand(a.nset, vir.sum(), nocc) - .5) / e_ai
    # the norm of the AO coefficients of each orbital: 1 and more
    cnorm = numpy.linalg.norm(mo, axis=0)

    def vectors(scale):
        '''x0 with the weight 1 / (1 + (cnorm/scale)^2) on each orbital, its factors, and the norm of the AO
        coefficients over that of the orbital coefficients for all of them together'''
        x = x0 if scale is None else x0 / (1 + (cnorm[:,None] / scale)**2)
        fac = lib.einsum('pa,kai->kpi', mo, x)
        return x, fac, numpy.linalg.norm(fac) / numpy.linalg.norm(x)

    def errors(x, fac, single, sets=None):
        def response(single, sets=None):
            v = numpy.zeros((a.nset, nmo, nocc))
            fused.rks_fxc_mo(ni, xctype, fxc, fac * 2, mocc, mo, mocc, v, single=single, single_sets=sets)
            return v
        measure = lambda v: numpy.linalg.norm((v[:,vir] / e_ai).reshape(a.nset, -1), axis=1)
        ref = response(None)
        err = measure(response(single, sets) - ref) / measure(ref)
        return err.max() if sets is None else (err[sets].max() if sets.any() else 0.)

    x, fac, ratio = vectors(None)
    sets = numint.single_precision_sets(fac, x, a.amp)
    col1 = '%6.1f  %.1e  %4d of %-4d %.1e' % (ratio, errors(x, fac, True), rows.sum(), nao, errors(x, fac, rows))
    col2 = '%2d of %-2d  %.1e' % (sets.sum(), a.nset, errors(x, fac, rows, sets))
    col3 = 'no such weights'
    if ratio > a.ratio:
        lo, hi = 1e-3, 1e6
        for it in range(60):
            mid = numpy.sqrt(lo * hi)
            if vectors(mid)[2] > a.ratio:
                hi = mid
            else:
                lo = mid
        x, fac, ratio1 = vectors(lo)
        sets = numint.single_precision_sets(fac, x, a.amp)
        col3 = '%5.1f  %2d of %-2d  %.1e' % (ratio1, sets.sum(), a.nset, errors(x, fac, rows, sets))
    s_min = numpy.linalg.eigvalsh(mf.get_ovlp())[0]
    print('%-14s %5d %9.1e %9.1f | %-41s | %-27s | %s' % (case, nao, s_min, numpy.sqrt((mo**2).sum(axis=1).mean()),
                                                         col1, col2, col3), flush=True)
