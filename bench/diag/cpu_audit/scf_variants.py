'''The two-level SCF (pyscf/scf/two_level.py) after its first Fock build of the model, by variant. The cheap
model's SCF and the first reference (the model's potential of the cheap model's density) are run once and shared;
each variant then runs the micro cycles and the further references from that state, with the tree's own code path
("tree": every option off) or with
  reuse     the cheap model's potential at a reference is not built again: at the first reference it is the last
            build of the cheap SCF (if that was a full build on the final SGX grid), later the last micro build
  push      the reference itself enters the micro cycles' DIIS (the tree starts DIIS at the second micro cycle)
  seedN     push, after the last N iterates of the cheap SCF on its final SGX grid with their Fock matrices
            shifted by V[D_ref] - V_cheap[D_ref] (the micro cycles' Fock matrix at those densities, no build)
  incr      the micro builds take J and K of D - D_ref (get_veff's incremental path) at the fixed pair threshold
  incrT     the same with the pair threshold T (e.g. incr1e-11)
Options are joined by "+": tree reuse reuse+seed8 reuse+seed8+incr.
Usage: scf_variants.py XYZ|NAME [--basis def2-tzvpd] [--solvent water|none] [--model exact|rijcosx] [--factor 100]
           [--rho-cutoff 1e-7] [--out DIR] VARIANT...
  --factor   two_level_conv_factor of the cheap SCF (cheap conv_tol = conv_tol * factor); several, separated by
             commas, run every variant after each
'''
import argparse, time, contextlib, os, json
import numpy
import pyscf
from pyscf import gto, dft, df, lib
from pyscf.lib import logger
from pyscf.scf import two_level
from pyscf.scf import diis as scf_diis
from pyscf.sgx import sgx_jk
import molecules

logger.TIMER_LEVEL = 4
p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('variants', nargs='+')
p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--solvent', default='water')
p.add_argument('--model', default='exact'); p.add_argument('--factor', default='100')
p.add_argument('--rho-cutoff', type=float, default=1e-7); p.add_argument('--out', default='.')
p.add_argument('--xc', default='wb97m-v'); p.add_argument('--max-ref', type=int, default=4)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
T0 = time.perf_counter()
KTIMES = []


def say(msg):
    print(f'>>> [{time.perf_counter() - T0:7.1f} s, {lib.current_memory()[0] / 1e3:5.1f} GB] {msg}', flush=True)


def _timed_k(fn):
    def wrapper(*args, **kwargs):
        t = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            KTIMES.append(time.perf_counter() - t)
    return wrapper


sgx_jk.get_k_only = _timed_k(sgx_jk.get_k_only)

atom = getattr(molecules, a.mol.upper(), None) or a.mol
mol = gto.M(atom=atom, basis=a.basis, charge=a.charge, spin=a.spin, verbose=4,
            output=os.path.join(a.out, 'pyscf.out'))
UKS = a.spin != 0


def make_mf(mol):
    mf = (dft.UKS if UKS else dft.RKS)(mol, xc=a.xc)
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    if a.rho_cutoff:
        mf.small_rho_cutoff = a.rho_cutoff
    if a.model == 'rijcosx':
        mf = mf.RIJCOSX(auxbasis=df.aug_etb(mol))
    if a.solvent != 'none':
        mf = mf.SMD()
        mf.with_solvent.solvent = a.solvent
    mf.two_level = True
    return mf


class State:
    pass


def cheap_and_reference(mf, factor):
    '''The cheap model's SCF, keeping its iterates, and the model's potential of its density'''
    st = State()
    st.mf = mf
    conv_tol = mf.conv_tol
    cheap = st.cheap = two_level.cheap_scf(mf)
    cheap.conv_tol = conv_tol * factor
    cheap.conv_tol_grad = None
    with_df = cheap.with_df
    level_energy = getattr(with_df, 'grids_level_energy', None)
    if level_energy is not None:
        with_df.grids_level_energy = None
    st.hist = hist = []
    last = {}
    orig = cheap.with_full_dm

    @contextlib.contextmanager
    def spy(dm, dm_last):
        with orig(dm, dm_last) as will_reset:
            last['full'] = bool(will_reset)
            yield will_reset
    cheap.with_full_dm = spy

    def keep(envs):
        hist.append(dict(cycle=envs['cycle'] + 1, dm=envs['dm'], fock=envs['fock'], vhf=envs['vhf'],
                         full=last.get('full'), level=cheap.with_df.grids.level, e=envs['e_tot'],
                         g=envs['norm_gorb']))
        del hist[:-12]
    cheap.callback = keep
    t = time.perf_counter()
    try:
        cheap.kernel()
    finally:
        if level_energy is not None:
            with_df.grids_level_energy = level_energy
    st.t_cheap = time.perf_counter() - t
    del cheap.with_full_dm
    st.dm = hist[-1]['dm']
    assert abs(cheap.make_rdm1() - st.dm).max() < 1e-12
    st.mo = cheap.mo_energy, cheap.mo_coeff, cheap.mo_occ
    say(f'cheap SCF (factor {factor:g}): {st.t_cheap:.1f} s, {cheap.cycles} cycles, converged {cheap.converged}; '
        'cycle, SGX level, full build, |g|: '
        + '  '.join(f"{h['cycle']}:{h['level']}{'F' if h['full'] else 'i'} {h['g']:.1e}" for h in hist))
    mol = mf.mol
    st.s1e = mf.get_ovlp(mol)
    st.h1e = mf.get_hcore(mol)
    st.x_orth = mf.check_linear_dependency(st.s1e, logger.new_logger(mf))
    mf.pre_kernel(locals())
    for obj in (cheap, mf):
        sgx = getattr(obj, 'with_df', None)
        level = getattr(sgx, 'grids_level_f', None)
        if level is not None and getattr(getattr(sgx, 'grids', None), 'level', level) != level:
            say(f'SGX grid of level {level} from here')
            sgx.build(level=level)
        if hasattr(obj, '_in_scf'):
            obj._in_scf = False
    st.level_f = getattr(cheap.with_df, 'grids_level_f', None)
    t = time.perf_counter()
    st.vref = two_level._veff(mf, mol, st.dm)
    st.t_ref = time.perf_counter() - t
    st.e_ref = mf.energy_tot(st.dm, st.h1e, st.vref)
    say(f'reference 1: {st.t_ref:.1f} s, E = {st.e_ref:.12f}')
    return st


def micro_and_references(st, name):
    opts = name.split('+')
    reuse = 'reuse' in opts
    seed = max([int(o[4:]) for o in opts if o.startswith('seed')] + [0])
    push = 'push' in opts or seed > 0
    incr = [o for o in opts if o.startswith('incr')]
    pair_tol = None
    if incr:
        pair_tol = float(incr[0][4:]) if incr[0][4:] else 0
    mf, cheap, mol = st.mf, st.cheap, st.mf.mol
    h1e, s1e, x_orth = st.h1e, st.s1e, st.x_orth
    conv_tol = mf.conv_tol
    conv_tol_grad = numpy.sqrt(conv_tol)
    dm = st.dm
    mo_energy, mo_coeff, mo_occ = st.mo
    vref = st.vref
    e_tot = st.e_ref
    e_pred = None
    vx_last = None
    ncheap = nmicro = 0
    t_cheap = t_model = 0
    k0 = len(KTIMES)
    lines = []
    T = time.perf_counter()

    def gnorm(fock):
        return numpy.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock))

    for cycle in range(a.max_ref):
        fock = mf.get_fock(h1e, s1e, vref, dm)
        norm_gorb = gnorm(fock)
        e_left = two_level._energy_left(norm_gorb, mo_energy, mo_occ)
        lines.append(f'    reference {cycle+1}  E= {e_tot:.12f}  |g|= {norm_gorb:.3g}  2|g|^2/gap= {e_left:.3g}'
                     + ('' if e_pred is None else f'  E - predicted= {e_tot - e_pred:.3g}'))
        if norm_gorb < conv_tol_grad and (
                e_left < conv_tol or (e_pred is not None and abs(e_tot - e_pred) < conv_tol)):
            break
        t = time.perf_counter()
        h = st.hist[-1]
        if reuse and cycle == 0 and h['full'] and h['level'] == st.level_f:
            vx = h['vhf']
        elif reuse and cycle > 0:
            vx = vx_last
        else:
            vx = two_level._veff_at_reference(cheap, mf, mol, dm, vref)
            ncheap += 1
        ex_ref = cheap.energy_tot(dm, h1e, vx)
        dm_ref = dm
        vx_ref_tagged = vx
        vref_a = numpy.asarray(vref)
        vx_ref = numpy.asarray(vx)
        dv = vref_a - vx_ref
        mf_diis = scf_diis.SCF_DIIS(mf, None)
        mf_diis.space = mf.diis_space
        mf_diis.rollback = mf.diis_space_rollback
        mf_diis.damp = mf.diis_damp
        mf_diis.Corth = x_orth
        if seed and cycle == 0:
            seeds = [h for h in st.hist[:-1] if h['level'] == st.level_f][-seed:]
            for h in seeds:
                mf_diis.update(s1e, h['dm'], h['fock'] + dv)
            lines.append(f'    DIIS seeded with the cheap SCF\'s cycles {[h["cycle"] for h in seeds]}')
        e_micro = e_tot
        vhf = two_level._tagged(vref_a, vx)
        for micro in range(mf.two_level_micro_cycles):
            f = mf.get_fock(h1e, s1e, vhf, dm, micro + (1 if push else 0), mf_diis)
            mo_energy, mo_coeff = mf.eig(f, s1e, x=x_orth)
            mo_occ = mf.get_occ(mo_energy, mo_coeff)
            dm = mf.make_rdm1(mo_coeff, mo_occ)
            tb = time.perf_counter()
            if pair_tol is None:
                vx = two_level._veff(cheap, mol, dm)
            else:
                cheap._nsteps_direct = 1
                cheap._sgx_near_convergence = lambda: False
                cheap._sgx_ehist = [0., 100 * pair_tol] if pair_tol else []
                vx = cheap.get_veff(mol, dm, dm_last=dm_ref, vhf_last=vx_ref_tagged)
            tb = time.perf_counter() - tb
            ncheap += 1
            nmicro += 1
            vhf = two_level._tagged(vref_a + (numpy.asarray(vx) - vx_ref), vx)
            e_last = e_micro
            e_micro = (e_tot + cheap.energy_tot(dm, h1e, vx) - ex_ref
                       + (dv * (numpy.asarray(dm) - dm_ref).swapaxes(-1, -2)).sum().real)
            g = gnorm(mf.get_fock(h1e, s1e, vhf, dm))
            lines.append(f'      micro {micro+1}  E(pred)= {e_micro:.12f}  dE= {e_micro - e_last:9.2e}  |g|= {g:.2e}  '
                         f'|D - D_ref|= {numpy.linalg.norm(numpy.asarray(dm) - dm_ref):.2e}  build {tb:.2f} s, '
                         f'K {KTIMES[-1]:.2f} s')
            if abs(e_micro - e_last) < conv_tol * two_level.MICRO_ETOL and g < conv_tol_grad * two_level.MICRO_GTOL:
                break
        if pair_tol is not None:
            del cheap._sgx_near_convergence
            cheap._sgx_ehist = []
        vx_last = vx
        e_pred = e_micro
        t_cheap += time.perf_counter() - t
        t = time.perf_counter()
        vref = two_level._veff(mf, mol, dm)
        t_model += time.perf_counter() - t
        e_tot = mf.energy_tot(dm, h1e, vref)
    else:
        lines.append('    NOT converged')
    res = dict(variant=name, references=cycle + 1, cheap_builds=ncheap, micro_cycles=nmicro, t_cheap=t_cheap,
               t_model=t_model, e_tot=e_tot, g=norm_gorb, e_left=e_left, k_times=KTIMES[k0:],
               wall=time.perf_counter() - T)
    say(f'{name}: {cycle+1} references, {nmicro} micro cycles, {ncheap} cheap builds in {t_cheap:.1f} s, '
        f'further model builds {t_model:.1f} s; E = {e_tot:.12f}, |g| = {norm_gorb:.2e}')
    print('\n'.join(lines), flush=True)
    res['dm'] = dm
    return res


say(f'pyscf {pyscf.__file__}, {lib.num_threads()} threads, max_memory {mol.max_memory} MB; {mol.natm} atoms, '
    f'{mol.nao} AOs, {"UKS" if UKS else "RKS"} {a.xc}/{a.basis}, solvent {a.solvent}, model {a.model}')
mf = make_mf(mol)
mf.dump_flags()
mf.build(mol)
results = []
for factor in [float(x) for x in a.factor.split(',')]:
    st = cheap_and_reference(mf, factor)
    first = None
    for name in a.variants:
        r = micro_and_references(st, name)
        dm = r.pop('dm')
        if first is None:
            first = (r['e_tot'], dm)
        r.update(factor=factor, t_cheap_scf=st.t_cheap, t_ref1=st.t_ref, de=r['e_tot'] - first[0],
                 ddm=float(abs(numpy.asarray(dm) - first[1]).max()))
        say(f'    against the first variant: E {r["de"]:+.2e} Eh, max |dD| {r["ddm"]:.1e}; in all '
            f'{st.t_cheap + st.t_ref + r["t_cheap"] + r["t_model"]:.1f} s')
        results.append(r)
json.dump(results, open(os.path.join(a.out, 'variants.json'), 'w'), indent=1)
say(f'total {time.perf_counter() - T0:.0f} s')
