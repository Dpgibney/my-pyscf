"""TDA (or, with --rpa, full TDDFT) at wB97M-V/def2-TZVPD: one SCF, then variants of the excited-state
calculation, with the time of every term of the response calls (J+K, long-range K, XC on the AO-matrix
path, XC from the factors, VV10, solvent) and the number of Davidson calls and trial vectors.

    bench/diag/wb97mv/run.sh 6 12000 bench/diag/tda/tda_audit.py MOL [--basis B] [--nstates N] [--smd]
        [--rpa] [--chk FILE] [--variants v1,v2,...] [--two-level] [--tl-conv-tol T]

MOL: formaldehyde, caffeine or an atom string. --chk: the SCF is read from FILE if it exists, written to
it otherwise. Each variant writes its TD log (verbose 4) to the current directory.
variants: base (exclude_nlc), nlc (VV10 in the kernel), triplet, sg2 (XC kernel on second_grids level 2),
          fix, fixnlc (solvated: the prototype of the forwarding of vind_lowrank, in the tree since; on a
          tree with it, the same as base), tl (the prototype of the two-level TDA: the cheap model's TD by
          hand), tlopt (td.two_level = True, two_level_conv_tol from --tl-conv-tol).
A variant takes the Davidson block size after a colon, e.g. base:none (block = nstates), base:20
(_lr_eig.MAX_SPACE_INC = 20); without one, the tree's default.
"""
import argparse
import os
import time

import numpy as np
import pyscf
from pyscf import dft, gto, lib, scf
from pyscf.dft import numint
from pyscf.lib import logger

print('pyscf from', pyscf.__file__, flush=True)
from molecules import CAFFEINE  # noqa: E402  (bench/ is on the path of run.sh)

GEOMS = {
    'formaldehyde': 'C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588',
    'caffeine': CAFFEINE,
}

p = argparse.ArgumentParser()
p.add_argument('mol')
p.add_argument('--basis', default='def2-tzvpd')
p.add_argument('--nstates', type=int, default=5)
p.add_argument('--smd', action='store_true')
p.add_argument('--variants', default='base')
p.add_argument('--two-level', action='store_true')
p.add_argument('--conv-tol', type=float, default=1e-10)
p.add_argument('--space-inc', default=None)
p.add_argument('--chk', default=None)
p.add_argument('--rpa', action='store_true', help='full TDDFT (RPA) instead of TDA')
p.add_argument('--tl-conv-tol', type=float, default=None,
               help='two_level_conv_tol of the tlopt variant (default: the tree\'s)')
args = p.parse_args()

atom = GEOMS.get(args.mol, args.mol)
mol = gto.M(atom=atom, basis=args.basis, verbose=4, output=None)
mol.verbose = 0
print(f'{args.mol}: natm {mol.natm} nao {mol.nao} nelec {mol.nelectron}', flush=True)

# ---- timers ------------------------------------------------------------------------------------
T = {}
N = {}
def add(key, dt, n=1):
    T[key] = T.get(key, 0.) + dt
    N[key] = N.get(key, 0) + n

def ndm(dm, nao):
    dm = np.asarray(dm)
    return 1 if dm.ndim == 2 else dm.size // nao**2

orig_get_jk = scf.hf.RHF.get_jk
def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
    t0 = time.perf_counter()
    out = orig_get_jk(self, mol, dm, hermi, with_j, with_k, omega)
    what = ('J' if with_j else '') + ('K' if with_k else '') + ('' if not omega else f'(w={omega:g})')
    add('jk ' + what, time.perf_counter() - t0, ndm(dm, self.mol.nao))
    return out
scf.hf.RHF.get_jk = get_jk

orig_st = numint.NumInt.nr_rks_fxc_st
def nr_rks_fxc_st(self, mol, grids, xc_code, dm0, dms_alpha, *a, **k):
    t0 = time.perf_counter()
    out = orig_st(self, mol, grids, xc_code, dm0, dms_alpha, *a, **k)
    add('xc dm path', time.perf_counter() - t0, ndm(dms_alpha, mol.nao))
    return out
numint.NumInt.nr_rks_fxc_st = nr_rks_fxc_st

orig_mo = numint._FusedXC.rks_fxc_mo
def rks_fxc_mo(self, ni, xctype, fxc, A, *a, **k):
    t0 = time.perf_counter()
    out = orig_mo(self, ni, xctype, fxc, A, *a, **k)
    add('xc factored', time.perf_counter() - t0, len(A))
    return out
numint._FusedXC.rks_fxc_mo = rks_fxc_mo

from pyscf.hessian import rks as hess_rks  # noqa: E402
orig_nlc = hess_rks.get_vnlc_resp1
def get_vnlc_resp1(mf, mol, dm0, dm1s, *a, **k):
    t0 = time.perf_counter()
    out = orig_nlc(mf, mol, dm0, dm1s, *a, **k)
    add('vv10', time.perf_counter() - t0, ndm(dm1s, mol.nao))
    return out
hess_rks.get_vnlc_resp1 = get_vnlc_resp1

orig_kernel = numint.NumInt.cache_xc_kernel
def cache_xc_kernel(self, *a, **k):
    t0 = time.perf_counter()
    out = orig_kernel(self, *a, **k)
    add('xc kernel setup', time.perf_counter() - t0)
    return out
numint.NumInt.cache_xc_kernel = cache_xc_kernel

from pyscf.solvent import pcm, _attach_solvent  # noqa: E402
orig_bx = pcm.PCM._B_dot_x
def _B_dot_x(self, dms):
    t0 = time.perf_counter()
    out = orig_bx(self, dms)
    add('solvent B.x', time.perf_counter() - t0, ndm(dms, dms.shape[-1]))
    return out
pcm.PCM._B_dot_x = _B_dot_x

# the candidate fix: TDSCFWithSolvent.gen_response forwarding the gas-phase vind_lowrank
orig_td_gen_response = _attach_solvent.TDSCFWithSolvent.gen_response
def gen_response_fixed(self, *args, **kwargs):
    vind = self._scf.undo_solvent().gen_response(*args, with_nlc=not self.exclude_nlc, **kwargs)
    with_solvent = (self._scf.with_solvent if self.with_solvent.equilibrium_solvation
                    else self.with_solvent)
    is_uhf = isinstance(self._scf, scf.uhf.UHF)
    singlet = kwargs.get('singlet', True)
    singlet = singlet or singlet is None
    def solvent_v(dm1):
        if is_uhf:
            return with_solvent._B_dot_x(dm1[0]+dm1[1])
        if singlet:
            return with_solvent._B_dot_x(dm1)
        return None
    def vind_with_solvent(dm1):
        v = vind(dm1)
        s = solvent_v(dm1)
        if s is not None:
            v += s
        return v
    vl = getattr(vind, 'vind_lowrank', None)
    if vl is not None:
        def vind_lowrank(dm1, *a):
            v1, w = vl(dm1, *a)
            s = solvent_v(dm1)
            if s is not None:
                v1 += s
            return v1, w
        vind_with_solvent.vind_lowrank = vind_lowrank
    return vind_with_solvent

def report(label, t_total):
    keys = sorted(T)
    acc = sum(T[k] for k in keys if k not in ('xc kernel setup',))
    print(f'  {label}: total {t_total:.1f} s', flush=True)
    for k in keys:
        print(f'    {k:24s} {T[k]:8.1f} s  {N[k]:5d} dms/calls', flush=True)
    print(f'    {"rest (Davidson, MO)":24s} {t_total - acc - T.get("xc kernel setup", 0):8.1f} s',
          flush=True)

# ---- SCF ---------------------------------------------------------------------------------------
mf = dft.RKS(mol, xc='wb97m-v')
mf.grids.atom_grid = (99, 590)
mf.nlcgrids.atom_grid = (50, 194)
mf.conv_tol = args.conv_tol
if args.smd:
    mf = mf.SMD()
    mf.with_solvent.solvent = 'water'
if args.two_level:
    mf.two_level = True
t0 = time.perf_counter()
if args.chk and os.path.exists(args.chk):
    from pyscf.lib import chkfile
    d = chkfile.load(args.chk, 'scf')
    mf.mo_coeff, mf.mo_occ, mf.mo_energy, mf.e_tot = d['mo_coeff'], d['mo_occ'], d['mo_energy'], d['e_tot']
    mf.converged = True
    if args.smd:
        mf.with_solvent.build()
        dm = mf.make_rdm1()
        mf.with_solvent.e, mf.with_solvent.v = mf.with_solvent.kernel(dm)
else:
    mf.chkfile = args.chk
    mf.kernel()
print(f'SCF {mf.e_tot:.10f} converged {mf.converged} {time.perf_counter()-t0:.1f} s', flush=True)
T.clear(); N.clear()

from pyscf.tdscf import _lr_eig  # noqa: E402
if args.space_inc is not None:
    _lr_eig.MAX_SPACE_INC = None if args.space_inc == 'none' else int(args.space_inc)
print('MAX_SPACE_INC', _lr_eig.MAX_SPACE_INC, flush=True)
results = {}
default_si = _lr_eig.MAX_SPACE_INC
for token in args.variants.split(','):
    v, _, si = token.partition(':')
    _lr_eig.MAX_SPACE_INC = default_si if not si else (None if si == 'none' else int(si))
    td = mf.TDDFT() if args.rpa else mf.TDA()
    td.nstates = args.nstates
    td.verbose = 4
    td.stdout = open(f'{"rpa" if args.rpa else "tda"}_{args.mol}_{"smd" if args.smd else "gas"}_{v}_{si or "d"}.log', 'w')
    if v in ('nlc', 'fixnlc'):
        td.exclude_nlc = False
    if v == 'triplet':
        td.singlet = False
    if v == 'sg2':
        mf.set_second_grids(2)
    fixed = v in ('fix', 'fixnlc')
    _attach_solvent.TDSCFWithSolvent.gen_response = (gen_response_fixed if fixed
                                                     else orig_td_gen_response)
    vresp = td.gen_response(singlet=td.singlet, hermi=0)
    print(f'[{token}] MAX_SPACE_INC {_lr_eig.MAX_SPACE_INC}', flush=True)
    print(f'[{v}] response function has vind_lowrank: {hasattr(vresp, "vind_lowrank")}', flush=True)
    vresp = None
    T.clear(); N.clear()
    ncall = [0, 0]
    cls = type(td)
    own_gen_vind = cls.__dict__.get('gen_vind')
    orig_gen_vind = cls.gen_vind
    def gen_vind(self, mf=None, _o=orig_gen_vind):
        vind, hdiag = _o(self, mf)
        def counted(zs):
            ncall[0] += 1
            ncall[1] += len(np.asarray(zs).reshape(-1, hdiag.size))
            return vind(zs)
        return counted, hdiag
    cls.gen_vind = gen_vind
    t_cheap = [0.]
    if v == 'tlopt':
        from pyscf.tdscf import rhf as td_rhf
        td.two_level = True
        if args.tl_conv_tol is not None:
            td.two_level_conv_tol = args.tl_conv_tol
        orig_guess = td_rhf.TDBase._two_level_guess
        def two_level_guess(self, tda=True, _o=orig_guess, _tok=token):
            t = time.perf_counter()
            T.clear(); N.clear()
            x0 = _o(self, tda)
            t_cheap[0] = time.perf_counter() - t
            print(f'[{_tok}] cheap phase: vind calls {ncall[0]}, trial vectors {ncall[1]}', flush=True)
            report(_tok + ' cheap phase', t_cheap[0])
            T.clear(); N.clear(); ncall[0] = ncall[1] = 0
            return x0
        td_rhf.TDBase._two_level_guess = two_level_guess
    t0 = time.perf_counter()
    if v == 'tl':
        # two-level TDA: the Davidson on the cheap model of the two-level SCF (RIJCOSX with aug_etb,
        # coarse grids) with the same orbitals, then the exact Davidson from its vectors
        from pyscf.scf import two_level
        cheap = two_level.cheap_scf(mf)
        cheap.build()
        cheap.with_df.build(level=cheap.with_df.grids_level_f)
        print(f'[{token}] cheap model: SGX level {cheap.with_df.grids_level_f}, grids {cheap.grids.atom_grid} level {cheap.grids.level}, dfj {cheap.with_df.dfj}', flush=True)
        tdc = cheap.TDDFT() if args.rpa else cheap.TDA()
        tdc.nstates = args.nstates
        tdc.conv_tol = 1e-4
        tdc.verbose = 4
        tdc.stdout = td.stdout
        ec, xyc = tdc.kernel()
        tc = time.perf_counter() - t0
        print(f'[{token}] cheap TDA {tc:.1f} s, converged {tdc.converged}: '
              + ' '.join(f'{x:.6f}' for x in ec * 27.211386245988), flush=True)
        report(token + ' cheap phase', tc)
        T.clear(); N.clear(); ncall[0] = ncall[1] = 0
        t0 = time.perf_counter()
        if args.rpa:
            e, xy = td.kernel(x0=np.array([np.hstack((x.ravel(), y.ravel())) for x, y in xyc]))
        else:
            e, xy = td.kernel(x0=[x.ravel() for x, _ in xyc])
    else:
        e, xy = td.kernel()
    dt = time.perf_counter() - t0
    if own_gen_vind is None:
        del cls.gen_vind
    else:
        cls.gen_vind = own_gen_vind
    if v == 'tlopt':
        td_rhf.TDBase._two_level_guess = orig_guess
        print(f'[{token}] total {dt:.1f} s, of which the cheap phase {t_cheap[0]:.1f} s', flush=True)
    results[token] = e
    print(f'[{v}] converged {td.converged} vind calls {ncall[0]}, trial vectors {ncall[1]}', flush=True)
    print(f'[{v}] excitation energies (eV): ' + ' '.join(f'{x:.8f}' for x in e * 27.211386245988),
          flush=True)
    report(token + (' exact phase' if v == 'tlopt' else ''), dt - t_cheap[0])
    if v == 'sg2':
        mf.second_grids = None
    _attach_solvent.TDSCFWithSolvent.gen_response = orig_td_gen_response

base = results.get('base', results.get('fix'))
for v, e in results.items():
    if base is not None and e is not base and len(e) == len(base):
        print(f'{v} - base (meV): ' + ' '.join(f'{x:+.4f}' for x in (e - base) * 27211.386245988),
              flush=True)
