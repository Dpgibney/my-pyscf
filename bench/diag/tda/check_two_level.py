"""td.two_level against the plain guess: TDA and full TDDFT, RKS and UKS, gas phase and SMD water (non-equilibrium),
singlets and triplets, wB97M-V with grids (99,590) and VV10 (50,194). For each case the excitation energies of both
(they must agree to the convergence of the Davidson), the calls and trial vectors of the exact model's response, and
the times. A model fitted already (density_fit, RIJCOSX) has a cheaper model only in its grids.

    bench/diag/wb97mv/run.sh 6 8000 bench/diag/tda/check_two_level.py [--basis def2-svp] [--nstates 5] [CASE ...]

CASE: rks-tda, rks-rpa, rks-tda-triplet, uks-tda, uks-rpa, rks-tda-smd, uks-tda-smd, rks-rpa-smd, rks-tda-df,
rks-tda-rijcosx (default: all)
"""
import argparse
import time

import numpy as np
import pyscf
from pyscf import dft, gto
from pyscf.tdscf import rhf as td_rhf

print('pyscf from', pyscf.__file__, flush=True)
ALL = ['rks-tda', 'rks-rpa', 'rks-tda-triplet', 'uks-tda', 'uks-rpa', 'rks-tda-smd', 'uks-tda-smd',
       'rks-rpa-smd', 'rks-tda-df', 'rks-tda-rijcosx']
p = argparse.ArgumentParser()
p.add_argument('cases', nargs='*', default=ALL)
p.add_argument('--basis', default='def2-svp')
p.add_argument('--nstates', type=int, default=5)
p.add_argument('--conv-tol', type=float, default=1e-6)
args = p.parse_args()

ATOM = 'C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588'
HARTREE2EV = 27.211386245988

def scf_of(case):
    uks = case.startswith('uks')
    mol = gto.M(atom=ATOM, basis=args.basis, charge=1 if uks else 0, spin=1 if uks else 0, verbose=0)
    mf = (dft.UKS if uks else dft.RKS)(mol, xc='wb97m-v')
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.conv_tol = 1e-10
    if case.endswith('-df'):
        mf = mf.density_fit()
    if case.endswith('-rijcosx'):
        mf = mf.RIJCOSX()
    if '-smd' in case:
        mf = mf.SMD()
        mf.with_solvent.solvent = 'water'
    return mf.run()

def td_of(mf, case):
    td = mf.TDDFT() if '-rpa' in case else mf.TDA()
    td.nstates = args.nstates
    td.conv_tol = args.conv_tol
    if 'triplet' in case:
        td.singlet = False
    return td

def counted(td):
    '''td with its vind calls counted, the cheap model's apart (the guess resets the count at its end)'''
    calls = [0, 0]
    cls = type(td)
    orig = cls.gen_vind
    def gen_vind(self, mf=None):
        vind, hdiag = orig(self, mf)
        def f(zs):
            calls[0] += 1
            calls[1] += len(np.asarray(zs).reshape(-1, hdiag.size))
            return vind(zs)
        return f, hdiag
    return calls, cls, cls.__dict__.get('gen_vind'), gen_vind

worst = 0
for case in args.cases:
    mf = scf_of(case)
    res = {}
    for two_level in (False, True):
        td = td_of(mf, case)
        td.two_level = two_level
        calls, cls, own, gen_vind = counted(td)
        cls.gen_vind = gen_vind
        cheap = [None]
        orig_guess = td_rhf.TDBase._two_level_guess
        def guess(self, tda=True, _o=orig_guess):
            t = time.perf_counter()
            x0 = _o(self, tda)
            cheap[0] = (calls[0], calls[1], time.perf_counter() - t)
            calls[0] = calls[1] = 0
            return x0
        td_rhf.TDBase._two_level_guess = guess
        t0 = time.perf_counter()
        try:
            td.kernel()
        finally:
            td_rhf.TDBase._two_level_guess = orig_guess
            if own is None:
                del cls.gen_vind
            else:
                cls.gen_vind = own
        res[two_level] = (np.asarray(td.e), list(td.converged), tuple(calls), cheap[0],
                          time.perf_counter() - t0)
    e0, conv0, calls0, _, t_plain = res[False]
    e1, conv1, calls1, ch, t_two = res[True]
    diff = abs(e1 - e0).max() * HARTREE2EV
    worst = max(worst, diff)
    cheap_txt = (f'cheap {ch[0]} calls/{ch[1]} vectors {ch[2]:.1f} s + ' if ch is not None
                 else 'no cheaper model, ')
    print(f'{case:16s} max|dE| {diff:.1e} eV | plain {calls0[0]} calls/{calls0[1]} vectors {t_plain:.1f} s | '
          f'two-level {cheap_txt}exact {calls1[0]} calls/{calls1[1]} vectors, {t_two:.1f} s in all | '
          f'converged {all(conv0)} {all(conv1)}', flush=True)
    print(f'{"":16s} eV ' + ' '.join(f'{x:.6f}' for x in e1 * HARTREE2EV), flush=True)
print(f'worst max|dE| {worst:.1e} eV', flush=True)
