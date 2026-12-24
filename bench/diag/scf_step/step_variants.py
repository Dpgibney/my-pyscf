'''A step of a geometry search, by variants of its SCF: the wB97M-V SCF of the examples (grids (99,590) and (50,194),
small_rho_cutoff 1e-7, SMD water, two_level) at one geometry, started from the orbitals of another as PySCF's scanners
start every step, and optionally the gradient. The variants are prototypes: scf.two_level.kernel is replaced by the
copy below (the tree's own code with the switches of OPT), nothing in the tree is changed.
Usage: step_variants.py XYZ|NAME --load PREFIX [--charge 0] [--spin 0] [--basis def2-tzvpd] [--solvent water|none]
           [--model rijcosx|exact] [--displace S --seed N] [--variants base,ref,ref+reuse] [--grad] [--conv-tol T]
           [--save PREFIX]
  --load PREFIX   the orbitals of the geometry before (PREFIX.npz: mo_coeff, mo_occ)
  --displace S    the SCF at XYZ displaced by normal(scale=S Bohr) of default_rng(seed) on every coordinate (the
                  orbitals of --load are those of XYZ itself then); without it at XYZ itself
  --variants      comma-separated, each a '+'-joined set of
      base        the tree's two-level SCF
      ref         reference first: no SCF of the cheap model, the first build is the model's own at the start density
      reuse       a reference takes J, K and the solvent term from the cheap model's build of the same density where
                  the two share the SGX object (a model that is fitted already); the same numbers, not built twice
      lowdin      the start density from the old occupied orbitals, orthonormalized in the overlap of the new geometry
      noe2        without the energy on SGX's larger grid at the end (with_df.grids_level_energy = None)
      plain       no two-level scheme: the model's own SCF with DIIS
      tight       the micro cycles to a tenth of their thresholds (a check of what the confirming build finds)
      increm      a model with exact J and K: its second and later references as incremental builds on the reference
                  before (J and K of the change of the density, screened by it as in direct SCF; XC in full)
      d0          DIIS from the first Fock matrix on (diis_start_cycle 0; meant for 'lowdin', whose start density
                  is that of orthonormal orbitals, so that its Fock matrix is a point of the SCF like any other)
      k0          the cheap model's K on SGX's initial grid (level 0) in every build, its SCF and the micro cycles
                  (a fitted model gets a cheap model with an SGX object of its own: no J and K shared at a reference)
      nol0        the cheap SCF on SGX's final grid from its first cycle (no cycles on the initial grid, no switch)
      rst         the DIIS of the cheap SCF emptied at the switch of the SGX grid
      loose       the micro cycles stop at a change of the predicted energy below conv_tol (MICRO_ETOL 1 for .1)
      g06         the micro cycles stop at an orbital gradient below 0.6 conv_tol_grad (MICRO_GTOL .6 for .3)
      fs          the cheap model's solvent term through its RI-J fit: the potential of the fitted density at the
                  surface and the Fock term of the fitted charges, by passes of the J engine (of their own here,
                  'fitted solvent passes' in the parts; an implementation would merge them with J's). The micro
                  cycles then shift the solvent term like the rest of the potential, and a reference builds its own
      cg          the cheap SCF stops by its orbital gradient: sqrt(100 conv_tol), the threshold the tree's rule
                  gives it, with the energy criterion released to 1e4 conv_tol
      cf4         the cheap SCF converged to 1e4 conv_tol in the energy (two_level_conv_factor 1e4 for 100)
      sw          SGX changes to its final grid at |ddm| < 0.3 (grids_switch_thrd 0.03); not used in the record
      conf0       no confirming build: converged when the micro cycles are (the energy is the predicted one of the
                  last micro cycle, the orbitals those of its Fock matrix); what an opt-in for search steps would do
  --grad          the gradient of each variant too (its largest difference from the first variant's is printed)
  --save PREFIX   the first variant's orbitals (npz)
Each variant is a fresh model in the same process, one after the other.'''
import argparse, time, functools, threading, copy
import numpy
import pyscf
from pyscf import gto, dft, df, lib, scf, grad, sgx, solvent  # noqa: F401
from pyscf.lib import logger
from pyscf.scf import hf, two_level, chkfile
from pyscf.scf import diis as scf_diis
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--solvent', default='water')
p.add_argument('--model', default='rijcosx'); p.add_argument('--load', required=True)
p.add_argument('--displace', type=float); p.add_argument('--seed', type=int, default=0)
p.add_argument('--variants', default='base,ref,ref+reuse'); p.add_argument('--grad', action='store_true')
p.add_argument('--conv-tol', type=float); p.add_argument('--save'); p.add_argument('--out', default='.')
p.add_argument('--xc', default='wb97m-v'); p.add_argument('--verbose', type=int, default=4)
a = p.parse_args()
logger.TIMER_LEVEL = 4
T0 = time.perf_counter()
MAIN = threading.get_ident()


def say(msg):
    print(f'>>> [{time.perf_counter() - T0:7.1f} s, {lib.current_memory()[0] / 1e3:5.1f} GB] {msg}', flush=True)


# ---- the two-level kernel of the tree with switches
OPT = {'ref': False, 'reuse': False, 'tight': False, 'increm': False, 'd0': False, 'rst': False, 'loose': False,
       'conf0': False, 'cf4': False, 'g06': False, 'fs': False, 'cg': False}
COUNT = {}


def kernel(mf, conv_tol=1e-10, conv_tol_grad=None, dump_chk=True, dm0=None,
           callback=None, conv_check=True, **kwargs):
    '''scf.two_level.kernel (perf-2026-12-23b) with OPT: 'ref' (given dm0: no cheap SCF, the first reference at
    dm0) and 'reuse' (a reference takes J, K and the solvent term of the cheap build of the same density when the
    cheap model shares the SGX object)'''
    tl = two_level
    if mf.max_cycle <= 0:
        return hf.kernel(mf, conv_tol, conv_tol_grad, dump_chk, dm0, callback, conv_check, **kwargs)
    cheap = mf.two_level_scf
    if cheap is None:
        cheap = tl.cheap_scf(mf)
    if cheap is None:
        return hf.kernel(mf, conv_tol, conv_tol_grad, dump_chk, dm0, callback, conv_check, **kwargs)

    cput0 = (logger.process_clock(), logger.perf_counter())
    log = logger.new_logger(mf)
    if conv_tol_grad is None:
        conv_tol_grad = numpy.sqrt(conv_tol)
        log.info('Set gradient conv threshold to %g', conv_tol_grad)
    mol = mf.mol
    ref_first = OPT['ref'] and dm0 is not None
    shared = getattr(mf, 'with_df', None) is not None and getattr(cheap, 'with_df', None) is mf.with_df
    cheap.conv_tol = conv_tol * (1e4 if (OPT['cf4'] or OPT['cg']) else mf.two_level_conv_factor)
    # 'cg': the cheap SCF stops by its orbital gradient, at the threshold the tree's rule gives it today
    # (sqrt(100 conv_tol)), with the energy criterion released to 1e4 conv_tol
    cheap.conv_tol_grad = numpy.sqrt(conv_tol * mf.two_level_conv_factor) if OPT['cg'] else None
    recorded = None
    if ref_first:
        # no SCF of the cheap model: what its kernel would have set up, and the start density as the reference
        if shared:
            cheap._nsteps_direct = 0
            cheap._in_scf = False
            cheap._sgx_ehist = []
        else:
            cheap.build(mol)
        cheap.cycles = 0
        dm = numpy.asarray(dm0)
        mo_energy = mo_coeff = mo_occ = None
        cput1 = cput0
    else:
        with_df = getattr(cheap, 'with_df', None)
        level_energy = getattr(with_df, 'grids_level_energy', None)
        if level_energy is not None:
            with_df.grids_level_energy = None
        if tl.REUSE_BUILDS or tl.SEED_DIIS > 0:
            recorded = tl._CheapCycles(cheap, min(tl.SEED_DIIS, mf.diis_space - 1), tl.SEED_MEMORY * mf.max_memory)
            cheap.callback = recorded
        cb_inner = cheap.callback
        if OPT['rst']:
            seen = {'level': None}

            def cb_reset(envs):
                lev = getattr(getattr(getattr(cheap, 'with_df', None), 'grids', None), 'level', None)
                d = envs.get('mf_diis')
                if seen['level'] is not None and lev != seen['level'] and d is not None:
                    d._bookkeep = []
                    d._head = 0
                    d._H = None
                    d._xprev = None
                    d._err_vec_touched = False
                    d._buffer = {}
                    COUNT['diis_resets'] = COUNT.get('diis_resets', 0) + 1
                    log.info('  DIIS of the cheap SCF emptied at the switch of the SGX grid (level %s -> %s)',
                             seen['level'], lev)
                seen['level'] = lev
                if callable(cb_inner):
                    cb_inner(envs)
            cheap.callback = cb_reset
        diis_start_saved = cheap.diis_start_cycle
        if OPT['d0']:
            cheap.diis_start_cycle = 0
        try:
            cheap.kernel(dm0=dm0)
        finally:
            cheap.diis_start_cycle = diis_start_saved
            if level_energy is not None:
                with_df.grids_level_energy = level_energy
            cheap.callback = recorded.callback if recorded is not None else None
        if not cheap.converged:
            log.warn('two-level SCF: the cheap model did not converge')
        dm = cheap.make_rdm1()
        mo_energy, mo_coeff, mo_occ = cheap.mo_energy, cheap.mo_coeff, cheap.mo_occ
        cput1 = log.timer('two-level SCF: the cheap model, %d cycles' % cheap.cycles, *cput0)

    s1e = mf.get_ovlp(mol)
    h1e = mf.get_hcore(mol)
    x_orth = mf.check_linear_dependency(s1e, log)
    if dump_chk and mf.chkfile:
        chkfile.save_mol(mol, mf.chkfile)
    mf.pre_kernel(locals())
    for obj in (cheap, mf):
        sgxo = getattr(obj, 'with_df', None)
        level = getattr(sgxo, 'grids_level_f', None)
        if level is not None and getattr(getattr(sgxo, 'grids', None), 'level', level) != level:
            log.info('two-level SCF: SGX grid of level %d from here', level)
            sgxo.build(level=level)
        if hasattr(obj, '_in_scf'):
            obj._in_scf = False
    vx_next, seeds = None, []
    if recorded is not None:
        vx_next, seeds = recorded.at_reference(dm)
        recorded = None
        if not tl.REUSE_BUILDS:
            vx_next = None

    def gnorm(fock):
        return numpy.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock))

    def reference(dm, vx, dm_last=None, vref_last=None):
        '''The model's potential of dm; with OPT['reuse'] J, K and the solvent term from vx, the cheap model's
        potential of the same density, where the two share the SGX object; with OPT['increm'] an incremental
        build on the reference before (dm_last, vref_last) for a model with exact J and K'''
        ws = getattr(mf, 'with_solvent', None)
        if (OPT['increm'] and vref_last is not None and getattr(mf, 'with_df', None) is None
                and getattr(vref_last, 'vj', None) is not None and mf._eri is None and mf.direct_scf):
            COUNT['incremental'] = COUNT.get('incremental', 0) + 1
            return mf.get_veff(mol, dm, dm_last=dm_last, vhf_last=vref_last)
        if not (OPT['reuse'] and shared and vx is not None and getattr(vx, 'vj', None) is not None
                and cheap._eri is None and cheap.direct_scf and getattr(cheap, 'xc', None) == getattr(mf, 'xc', None)):
            return tl._veff(mf, mol, dm)
        COUNT['reused'] = COUNT.get('reused', 0) + 1
        if hasattr(mf, '_nsteps_direct'):
            mf._nsteps_direct = 0
        frozen = None
        if ws is not None and getattr(vx, 'v_solvent', None) is not None and not OPT['fs']:
            frozen = ws.frozen
            ws.e, ws.v = vx.e_solvent, vx.v_solvent
            ws.frozen = True
        try:
            return mf.get_veff(mol, dm, dm_last=dm, vhf_last=vx)
        finally:
            if frozen is not None:
                ws.frozen = frozen

    scf_conv = False
    e_pred = None
    e_tot = 0
    ncheap = 0
    mf.cycles = 0
    etol = conv_tol * (1. if OPT['loose'] else tl.MICRO_ETOL) * (.1 if OPT['tight'] else 1)
    gtol = conv_tol_grad * (.6 if OPT['g06'] else tl.MICRO_GTOL) * (.1 if OPT['tight'] else 1)
    dm_ref = vref = None
    for cycle in range(mf.max_cycle):
        vref = reference(dm, vx_next, dm_ref, vref)
        e_tot = mf.energy_tot(dm, h1e, vref)
        fock = mf.get_fock(h1e, s1e, vref, dm)
        mf.cycles = cycle + 1
        if mo_coeff is None:
            norm_gorb = e_left = numpy.inf
            log.info('reference %d  E= %.15g  (the start density)', cycle+1, e_tot)
        else:
            norm_gorb = gnorm(fock)
            e_left = tl._energy_left(norm_gorb, mo_energy, mo_occ) if tl.SECOND_ORDER_TEST else numpy.inf
            if e_pred is None:
                log.info('reference %d  E= %.15g  |g|= %4.3g  (2 |g|^2/gap= %4.3g)', cycle+1, e_tot, norm_gorb, e_left)
            else:
                log.info('reference %d  E= %.15g  E - predicted= %4.3g  |g|= %4.3g  '
                         '(2 |g|^2/gap= %4.3g, %d cheap builds)', cycle+1, e_tot, e_tot-e_pred,
                         norm_gorb, e_left, ncheap)
        COUNT.setdefault('refs', []).append((float(e_tot), float(norm_gorb),
                                             None if e_pred is None else float(e_tot - e_pred), ncheap))
        if norm_gorb < conv_tol_grad and (
                e_left < conv_tol or (e_pred is not None and abs(e_tot-e_pred) < conv_tol)):
            scf_conv = True
        if dump_chk and mf.chkfile and mo_coeff is not None:
            mf.dump_chk(locals())
        if callable(callback):
            callback(locals())
        cput1 = log.timer('reference %d' % (cycle+1), *cput1)
        if scf_conv:
            break

        if vx_next is not None:
            vx = vx_next
        else:
            vx = tl._veff_at_reference(cheap, mf, mol, dm, vref)
            ncheap += 1
        ex_ref = cheap.energy_tot(dm, h1e, vx)
        dm_ref = dm
        vref_a = numpy.asarray(vref)
        vx_ref = numpy.asarray(vx)
        dv = vref_a - vx_ref
        vs_model = getattr(vref, 'v_solvent', None) if OPT['fs'] else None
        vs_cheap = getattr(vx, 'v_solvent', None) if OPT['fs'] else None
        if vs_model is not None and vs_cheap is not None:
            dv = dv + (vs_model - vs_cheap)

        def shifted(v, vx_cur, vs_model=vs_model, vs_cheap=vs_cheap):
            if vs_model is None or vs_cheap is None:
                return tl._tagged(v, vx_cur)
            return lib.tag_array(v, e_solvent=vx_cur.e_solvent, v_solvent=vs_model + (vx_cur.v_solvent - vs_cheap))

        mf_diis = scf_diis.SCF_DIIS(mf, None)
        mf_diis.space = mf.diis_space
        mf_diis.rollback = mf.diis_space_rollback
        mf_diis.damp = mf.diis_damp
        mf_diis.Corth = x_orth
        diis_start = 0 if (OPT['d0'] and ref_first and cycle == 0) else None
        if seeds:
            for dm_k, vx_k in seeds:
                v = shifted(vref_a + (numpy.asarray(vx_k) - vx_ref), vx_k)
                mf.get_fock(h1e, s1e, v, dm_k, 0, mf_diis, diis_start_cycle=0)
            diis_start = 0
            seeds = v = None
        e_micro = e_tot
        vhf = shifted(vref_a, vx)
        for micro in range(mf.two_level_micro_cycles):
            f = mf.get_fock(h1e, s1e, vhf, dm, micro, mf_diis, diis_start_cycle=diis_start)
            mo_energy, mo_coeff = mf.eig(f, s1e, x=x_orth)
            mo_occ = mf.get_occ(mo_energy, mo_coeff)
            dm = mf.make_rdm1(mo_coeff, mo_occ)
            vx = tl._veff(cheap, mol, dm)
            ncheap += 1
            vhf = shifted(vref_a + (numpy.asarray(vx) - vx_ref), vx)
            e_last = e_micro
            e_micro = (e_tot + cheap.energy_tot(dm, h1e, vx) - ex_ref
                       + (dv * (numpy.asarray(dm) - dm_ref).swapaxes(-1, -2)).sum().real)
            g = gnorm(mf.get_fock(h1e, s1e, vhf, dm))
            log.info('  micro %d  E(predicted)= %.15g  delta_E= %4.3g  |g|= %4.3g', micro+1, e_micro, e_micro-e_last, g)
            if abs(e_micro-e_last) < etol and g < gtol:
                break
        e_pred = e_micro
        vx_next = vx if tl.REUSE_BUILDS else None
        cput1 = log.timer('micro cycles of reference %d' % (cycle+1), *cput1)
        if OPT['conf0'] and abs(e_micro-e_last) < etol and g < gtol:
            # unconfirmed: the predicted energy and the micro cycles' own Fock matrix
            scf_conv = True
            COUNT['unconfirmed'] = (float(e_micro), float(g))
            e_tot = e_micro
            fock = mf.get_fock(h1e, s1e, vhf, dm)
            vref = vhf
            log.info('two-level SCF: no confirming build, E(predicted)= %.15g  |g|(micro)= %4.3g', e_micro, g)
            break

    if scf_conv and conv_check:
        mo_energy, mo_coeff = mf.eig(fock, s1e, x=x_orth)
        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        if dump_chk and mf.chkfile:
            mf.dump_chk(locals())
    log.info('two-level SCF: %d Fock builds of the model, %d of the cheap one after its SCF '
             'of %d cycles', mf.cycles, ncheap, cheap.cycles)
    COUNT['model'], COUNT['cheap'], COUNT['cheap_scf'] = mf.cycles, ncheap, cheap.cycles
    log.timer('two-level scf_cycle', *cput0)
    vhf = vref if scf_conv else None
    mf.post_kernel(locals())
    return scf_conv, e_tot, mo_energy, mo_coeff, mo_occ


two_level.kernel = kernel

# ---- timers of the parts of a build
TIMES = {}


def timed(fn, label):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if threading.get_ident() != MAIN:
            return fn(*args, **kwargs)
        t = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            rec = TIMES.setdefault(label, [0, 0.])
            rec[0] += 1
            rec[1] += time.perf_counter() - t
    return wrapper


from pyscf.dft import numint  # noqa: E402
from pyscf.df import df_jk  # noqa: E402
from pyscf.sgx import sgx as sgx_mod, sgx_jk  # noqa: E402
from pyscf.sgx.grad import rhf as sgx_grad  # noqa: E402
from pyscf.solvent import pcm as pcm_mod  # noqa: E402
for obj, name, label in [
        (sgx_jk, 'get_k_only', 'K'), (sgx_mod._SGXHF, '_sgx_energy_on_grid', 'E on the larger SGX grid'),
        (numint.NumInt, 'nr_rks', 'XC'), (numint.NumInt, 'nr_uks', 'XC'), (numint.NumInt, 'nr_nlc_vxc', 'VV10'),
        (df_jk, 'get_j', 'RI-J'), (pcm_mod, '_int1e_grids_dot', 'solvent passes'), (hf.SCF, 'get_jk', 'exact J/K'),
        (sgx_mod.SGX, 'build', 'SGX build'), (sgx_grad, 'get_k_grad_only', 'grad K')]:
    fn = vars(obj).get(name) if isinstance(obj, type) else getattr(obj, name, None)
    if fn is not None:
        setattr(obj, name, timed(fn, label))


def make_mf(mol, rijcosx):
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=a.xc)
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.small_rho_cutoff = 1e-7
    if rijcosx:
        mf = mf.RIJCOSX(auxbasis=df.aug_etb(mol))
    if a.solvent != 'none':
        mf = mf.SMD()
        mf.with_solvent.solvent = a.solvent
    mf.two_level = True
    if a.conv_tol:
        mf.conv_tol = a.conv_tol
    return mf


atom = getattr(molecules, a.mol, a.mol)
mol0 = gto.M(atom=atom, basis=a.basis, charge=a.charge, spin=a.spin, verbose=0)
mol = mol0
if a.displace:
    x = mol0.atom_coords() + numpy.random.default_rng(a.seed).normal(scale=a.displace, size=(mol0.natm, 3))
    mol = mol0.set_geom_(x, unit='Bohr', inplace=False)
mol.verbose = a.verbose
mol.output = a.out + '/pyscf.out'
mol.build()
z = numpy.load(a.load + '.npz')
mo_coeff0, mo_occ0 = z['mo_coeff'], z['mo_occ']
say(f'pyscf {pyscf.__file__}, {lib.num_threads()} threads, max_memory {lib.param.MAX_MEMORY} MB; {mol.natm} atoms, '
    f'{mol.nao} AOs, {"UKS" if mol.spin else "RKS"} {a.xc}/{a.basis}, solvent {a.solvent}, model {a.model}; the '
    f'orbitals of {a.load}.npz' + (f', displaced by {a.displace} Bohr (seed {a.seed})' if a.displace else ''))


def fitted_solvent(ws, cheap):
    '''A solvent object for the cheap model: that of the model, ws, with its two passes over the surface integrals
    (the potential of the density at the surface points, the Fock term of the surface charges) through the RI-J fit
    of the cheap model: v_s = sum_Q c_Q (Q|s) with the fit c of the density, and V = -sum_P (ab|P) d_P with
    d = (P|Q)^-1 sum_s (Q|s) q_s. The surface and its matrices are those of ws.'''
    import scipy.linalg
    state = {}

    def engine(surface):
        dfobj = cheap.with_df
        if dfobj.auxmol is None:
            dfobj.auxmol = df.addons.make_auxmol(cheap.mol, dfobj.auxbasis)
        eng = df_jk._rij_engine_data(dfobj, cheap.mol, dfobj.auxmol, 1e-13)
        dfobj._rij_engine = eng
        if state.get('eng') is not eng:
            t = time.perf_counter()
            fake = gto.fakemol_for_charges(surface['grid_coords'], surface['charge_exp']**2)
            state['M'] = gto.mole.intor_cross('int2c2e', eng.auxmol, fake)   # (Q|s)
            state['eng'] = eng
            TIMES['(Q|s) of the fitted solvent term'] = (1, time.perf_counter() - t)
        return eng, state['M']

    def solve(eng, b):
        if eng.j2c_type == 'cd':
            return scipy.linalg.cho_solve(eng.j2c, b)
        return scipy.linalg.solve(eng.j2c, b)

    class _Fitted(type(ws)):
        def _get_vind(self, dms):
            if not ws._intermediates:
                ws.build()
            self._intermediates, self.surface, self.v_grids_n = ws._intermediates, ws.surface, ws.v_grids_n
            return super()._get_vind(dms)

        def _get_v(self, dms):
            t = time.perf_counter()
            eng, M = engine(self.surface)
            nao = dms.shape[-1]
            dms = dms.reshape(-1, nao, nao)
            out = numpy.empty((len(dms), M.shape[1]))
            for i, d in enumerate(dms):
                d = (d + d.T) * .5
                if eng.c2s_ao is not None:
                    d = lib.ddot(eng.c2s_ao, lib.ddot(d, eng.c2s_ao.T))
                gam = eng.drv(1, numpy.empty(eng.aux_loc[-1]), numpy.ascontiguousarray(d), None, eng.qaux)
                out[i] = solve(eng, gam) @ M
            n, w = TIMES.get('fitted solvent passes', (0, 0.))
            TIMES['fitted solvent passes'] = (n + 1, w + time.perf_counter() - t)
            return out

        def _get_vmat(self, q):
            t = time.perf_counter()
            eng, M = engine(self.surface)
            q = q.reshape(-1, M.shape[1])
            nao_cart = eng.ao_loc[-1]
            loc = eng.aux_loc
            out = []
            for qq in q:
                rho = numpy.ascontiguousarray(solve(eng, M @ qq))
                cmax = numpy.array([abs(rho[i0:i1]).max() for i0, i1 in zip(loc[:-1], loc[1:])])
                v = eng.drv(2, numpy.empty((nao_cart, nao_cart)), None, rho, eng.qaux * cmax)
                if eng.c2s_ao is not None:
                    v = lib.ddot(eng.c2s_ao.T, lib.ddot(v, eng.c2s_ao))
                out.append(v)
            n, w = TIMES.get('fitted solvent passes', (0, 0.))
            TIMES['fitted solvent passes'] = (n + 1, w + time.perf_counter() - t)
            return -numpy.asarray(out)

    obj = copy.copy(ws)
    obj.__class__ = _Fitted
    return obj


def lowdin_dm(mf):
    '''The density of the old occupied orbitals, orthonormalized in the overlap of this geometry'''
    s = mf.get_ovlp()

    def one(c, occ):
        c = c[:, occ > 0]
        w, v = numpy.linalg.eigh(c.T @ s @ c)
        c = c @ (v / numpy.sqrt(w)) @ v.T
        return (c * occ[occ > 0]) @ c.T
    if mo_coeff0.ndim == 3:
        return numpy.asarray([one(c, o) for c, o in zip(mo_coeff0, mo_occ0)])
    return one(mo_coeff0, mo_occ0)


results = []
g_first = None
for variant in a.variants.split(','):
    flags = set(variant.split('+'))
    unknown = flags - {'base', 'ref', 'reuse', 'lowdin', 'noe2', 'plain', 'tight', 'increm', 'd0', 'k0', 'nol0', 'rst',
                       'loose', 'conf0', 'cf4', 'g06', 'sw', 'fs', 'cg'}
    assert not unknown, unknown
    OPT.update({k: k in flags for k in OPT})
    COUNT.clear()
    TIMES.clear()
    mf = make_mf(mol, a.model == 'rijcosx')
    if 'plain' in flags:
        mf.two_level = False
    if 'noe2' in flags and getattr(mf, 'with_df', None) is not None:
        mf.with_df.grids_level_energy = None
    if ('k0' in flags or 'nol0' in flags or 'sw' in flags or 'fs' in flags) and mf.two_level:
        cheap = two_level.cheap_scf(mf)
        w = cheap.with_df
        if 'fs' in flags and getattr(mf, 'with_solvent', None) is not None:
            cheap.with_solvent = fitted_solvent(mf.with_solvent, cheap)
        if 'sw' in flags:
            w.grids_switch_thrd = 0.3   # shared with a fitted model, whose own cycles do not use it here
        if 'nol0' in flags:
            w.grids_level_i = w.grids_level_f   # shared with a fitted model: its own cycles, were there any
        if 'k0' in flags:
            if w is getattr(mf, 'with_df', None):
                # an SGX object of its own, on the initial grid for good
                w = copy.copy(w)
                w._rsh_df = {}
                w.grids = None
                w._opt = None
                w._pjs_data = None
                w._overlap_correction_matrix = None
                w._sgx_block_cond = None
                w._full_dm = None
                w.grids_level_energy = None
                cheap.with_df = w
            w.grids_level_f = w.grids_level_i
        mf.two_level_scf = cheap
    dm0 = lowdin_dm(mf) if 'lowdin' in flags else mf.make_rdm1(mo_coeff0, mo_occ0)
    t = time.perf_counter()
    mf.kernel(dm0=dm0)
    dt = time.perf_counter() - t
    parts = '; '.join(f'{k} {n} calls {w:.1f} s' for k, (n, w) in sorted(TIMES.items(), key=lambda kv: -kv[1][1]))
    refs = COUNT.get('refs', [])
    say(f'[{variant}] SCF {dt:.1f} s, E = {mf.e_tot:.10f}, converged {mf.converged}; builds: model '
        f'{COUNT.get("model", getattr(mf, "cycles", "?"))}, cheap {COUNT.get("cheap", "-")} after a cheap SCF of '
        f'{COUNT.get("cheap_scf", "-")} cycles' + (f', {COUNT["reused"]} references with J/K reused' if 'reused' in COUNT else '')
        + (f', {COUNT["incremental"]} incremental references' if 'incremental' in COUNT else ''))
    for i, (e, g, de, nc) in enumerate(refs):
        say(f'    reference {i + 1}: E = {e:.12f}, |g| = {g:.3g}, E - predicted = {de if de is None else format(de, ".3g")}'
            f', cheap builds so far {nc}')
    say(f'    parts: {parts}')
    row = {'variant': variant, 'scf': dt, 'e': float(mf.e_tot), 'conv': bool(mf.converged), 'count': dict(COUNT),
           'parts': {k: list(v) for k, v in TIMES.items()}}
    if a.save and not results:
        numpy.savez(a.save + '.npz', mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, mo_energy=mf.mo_energy, e_tot=mf.e_tot)
    if a.grad:
        TIMES.clear()
        t = time.perf_counter()
        g = mf.Gradients().kernel()
        dtg = time.perf_counter() - t
        if g_first is None:
            g_first = g
        say(f'[{variant}] gradient {dtg:.1f} s, max |g| {abs(g).max():.3e}, largest difference from the first '
            f'variant\'s {abs(g - g_first).max():.2e} Eh/Bohr')
        row['grad'] = dtg
        row['dg'] = float(abs(g - g_first).max())
    results.append(row)
    mf = None

say('summary (E against the first variant):')
for r in results:
    c = r['count']
    print(f'    {r["variant"]:22s} SCF {r["scf"]:7.1f} s ({r["scf"] / results[0]["scf"]:.2f})  dE {r["e"] - results[0]["e"]:+.2e}  '
          f'model {c.get("model", "-")}, cheap {c.get("cheap", "-")} + {c.get("cheap_scf", "-")} cycles  '
          f'K {r["parts"].get("K", [0, 0])[0]} calls' + (f'  gradient {r["grad"]:.1f} s, dg {r["dg"]:.1e}' if 'grad' in r else ''),
          flush=True)
say(f'total {time.perf_counter() - T0:.0f} s')
