'''The wB97M-V single point, gradient and analytical Hessian of the examples (grids (99,590) and (50,194), SMD water,
the two-level SCF, small_rho_cutoff 1e-7, response grids 2/1, grid_response), by their parts: the functions named in
PARTS are wrapped, and each one's wall time and process CPU time are summed, inclusive and exclusive of the wrapped
functions it calls. CPU/wall near the thread count is a threaded kernel, near 1 serial Python or numpy.
Usage: audit_profile.py XYZ|NAME [--charge 0] [--spin 0] [--basis def2-tzvpd] [--solvent water|none]
           [--steps scf,grad,hess] [--model exact|rijcosx] [--sgx-response] [--response-auxbasis aug_etb]
           [--no-grid-response] [--rho-cutoff 1e-7] [--plain] [--save PREFIX] [--load PREFIX] [--out DIR]
           [--displace S --seed N]   (the geometry displaced by normal(scale=S Bohr) of default_rng(N) on every
                               coordinate: with --load, one step of a geometry search from the orbitals of the
                               geometry before)
           [--no-e2]           (a RIJCOSX model without its energy on SGX's larger grid at the end,
                               with_df.grids_level_energy = None, as examples/wb97mv_ts.py sets its search model)
           [--set NAME=VALUE,...]   (switches of the two-level SCF, each applied where the tree has it:
                               MICRO_ETOL, MICRO_GTOL, MICRO_E2TOL (a number or none), MICRO_PRED_REL (a
                               number, 0 or inf), REUSE_BUILDS of scf.two_level; solvent_fit for
                               mf.two_level_solvent_fit)
           [--release-store]   (drop the SCF's stored ERIs before the gradient and the Hessian)
           [--sgx-deriv LEVEL] [--deriv-auxbasis aug_etb]   (HessianBase.sgx_deriv on that grid level, and
                               its Coulomb terms by RI-J in that basis)
           [--cphf-xc-single on|off] [--xc-amplification A]   (HessianBase.cphf_xc_single, and the bound of
                               numint.single_precision_rows on the rows it rounds)
           [--save-cphf PREFIX]   (the CPHF equations of the Hessian and their solution, PREFIX_*.npy: the
                               Fock derivatives h1ao, h1occ and the first-order orbitals mo1, e1 of each spin,
                               for bench/diag/hess_cphf/)
           [--steps cphf --load PREFIX --load-cphf PREFIX [--resident MB,MB]]   (those equations alone;
                               --resident: with arrays held beside them so that so much is resident where the
                               Hessian's solve_mo1 starts and where it sizes its blocks of atoms)
  NAME            a molecule of bench/molecules.py (CAFFEINE, ...)
  --model         exact: exact J and K (the model of the Hessian); rijcosx: mf.RIJCOSX(aug_etb) (single point and
                  gradient only: it has no analytical Hessian)
  --save/--load   the SCF's orbitals (npz); --load starts the SCF from their density
  --out DIR       pyscf.out (PySCF's output at verbose 4 with its timers), events.jsonl (every wrapped call of
                  0.2 s or more with its CLOCK_MONOTONIC interval, for `perf report --time`) and parts.json
The lines marked ">>>" give the elapsed time, CLOCK_MONOTONIC and the resident memory.'''
import argparse, time, functools, json, os, threading
import numpy
import pyscf
from pyscf import gto, dft, df, lib, scf, grad, hessian, sgx, solvent  # noqa: F401
from pyscf.lib import logger
import molecules

logger.TIMER_LEVEL = 4      # PySCF's timer lines at verbose 4
p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--solvent', default='water')
p.add_argument('--steps', default='scf,grad,hess'); p.add_argument('--model', default='exact')
p.add_argument('--sgx-response', action='store_true'); p.add_argument('--response-auxbasis')
p.add_argument('--no-grid-response', action='store_true'); p.add_argument('--rho-cutoff', type=float, default=1e-7)
p.add_argument('--plain', action='store_true'); p.add_argument('--save'); p.add_argument('--load')
p.add_argument('--out', default='.'); p.add_argument('--xc', default='wb97m-v')
p.add_argument('--conv-tol', type=float); p.add_argument('--hess-out')
p.add_argument('--release-store', action='store_true')
p.add_argument('--sgx-deriv', type=int); p.add_argument('--deriv-auxbasis')
p.add_argument('--save-cphf'); p.add_argument('--load-cphf')
p.add_argument('--cphf-two-level', choices=('on', 'off')); p.add_argument('--cheap-tol', type=float)
p.add_argument('--cphf-xc-single', choices=('on', 'off')); p.add_argument('--xc-amplification', type=float)
p.add_argument('--cphf-tol', type=float); p.add_argument('--cheap-floor', type=float)
p.add_argument('--displace', type=float); p.add_argument('--seed', type=int, default=0)
p.add_argument('--no-e2', action='store_true'); p.add_argument('--set', dest='switches', default='')
p.add_argument('--resident')
a = p.parse_args()
steps = a.steps.split(',')
os.makedirs(a.out, exist_ok=True)
T0 = time.perf_counter()
EVENTS = open(os.path.join(a.out, 'events.jsonl'), 'w')
TIMES = {}      # label -> [calls, wall, cpu, wall of the wrapped calls inside, their cpu]
ALL = {}        # phase -> a copy of TIMES at its end
LOCAL = threading.local()
MAIN = threading.get_ident()


def say(msg):
    print(f'>>> [{time.perf_counter() - T0:7.1f} s, mono {time.monotonic():.3f}, '
          f'{lib.current_memory()[0] / 1e3:5.1f} GB] {msg}', flush=True)


def timed(fn, label, labeler=None):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if threading.get_ident() != MAIN:   # a pool's thread: its time belongs to the call that started the pool
            return fn(*args, **kwargs)
        name = label if labeler is None else labeler(label, args, kwargs)
        stack = LOCAL.__dict__.setdefault('stack', [])
        frame = [0., 0.]
        stack.append(frame)
        m0, t, c = time.monotonic(), time.perf_counter(), time.process_time()
        try:
            return fn(*args, **kwargs)
        finally:
            dt, dc = time.perf_counter() - t, time.process_time() - c
            stack.pop()
            if stack:
                stack[-1][0] += dt
                stack[-1][1] += dc
            rec = TIMES.setdefault(name, [0, 0., 0., 0., 0.])
            rec[0] += 1; rec[1] += dt; rec[2] += dc; rec[3] += frame[0]; rec[4] += frame[1]
            if dt >= .2:
                EVENTS.write(json.dumps({'label': name, 'depth': len(stack), 't0': m0, 't1': m0 + dt,
                                         'cpu': dc}) + '\n')
    wrapper._audit_wrapped = True
    return wrapper


WRAPPED = []


def wrap(obj, name, label=None, labeler=None):
    fn = vars(obj).get(name) if isinstance(obj, type) else getattr(obj, name, None)
    if fn is None or getattr(fn, '_audit_wrapped', False) or isinstance(fn, (staticmethod, classmethod, property)):
        if fn is None:
            print(f'    (not wrapped, no such name: {getattr(obj, "__name__", obj)}.{name})')
        return
    label = label or name
    setattr(obj, name, timed(fn, label, labeler))
    WRAPPED.append(label)


def table(phase, wall):
    rows = sorted(TIMES.items(), key=lambda kv: -(kv[1][1] - kv[1][3]))
    say(f'parts of {phase} ({wall:.1f} s): calls, wall inclusive, wall exclusive of the wrapped parts inside, its '
        f'share, CPU/wall of the exclusive part')
    tot = 0.
    for label, (n, w, c, wi, ci) in rows:
        ex, cex = w - wi, c - ci
        tot += ex
        if ex >= .002 * wall or w >= .01 * wall:
            print(f'    {n:6d} {w:9.1f} {ex:9.1f} {100 * ex / wall:5.1f}%  {cex / ex if ex > 1e-3 else 0:5.2f}  {label}',
                  flush=True)
    print(f'    {"":6s} {"":9s} {wall - tot:9.1f} {100 * (wall - tot) / wall:5.1f}%         (not in a wrapped part)',
          flush=True)
    ALL[phase] = {'wall': wall, 'parts': {k: list(v) for k, v in TIMES.items()}}
    TIMES.clear()
    with open(os.path.join(a.out, 'parts.json'), 'w') as f:
        json.dump(ALL, f, indent=1)


def by_omega(label, args, kwargs):
    '''get_jk(mol, dm, hermi, with_j, with_k, omega): which of J and K, which range, how many densities'''
    names = ('mol', 'dm', 'hermi', 'with_j', 'with_k', 'omega')
    kw = dict(zip(names, args[1:]))
    kw.update(kwargs)
    j, k = kw.get('with_j', True), kw.get('with_k', True)
    dm = kw.get('dm')
    n = 1 if dm is None or numpy.ndim(dm) == 2 else len(dm)
    return (f'{label} {"J" * bool(j)}{"K" * bool(k)}{" LR" if kw.get("omega") else ""}'
            f'{" (many densities)" if n > 2 else ""}')


def by_model(label, args, kwargs):
    return f'{label}: {"the model" if getattr(args[0], "two_level", False) else "the cheap model"}'


from pyscf.scf import hf, uhf, two_level, cphf, ucphf, _response_functions, _vhf  # noqa: E402
from pyscf.scf import diis as scf_diis  # noqa: E402
from pyscf.dft import numint, gen_grid, rks as rks_mod  # noqa: E402
from pyscf.df import df_jk  # noqa: E402
from pyscf.df.grad import rhf as df_grad  # noqa: E402
from pyscf.sgx import sgx as sgx_mod, sgx_jk, sgx_hess  # noqa: E402
from pyscf.df.hessian import rij as rij_hess  # noqa: E402
from pyscf.sgx.grad import rhf as sgx_grad  # noqa: E402
from pyscf.grad import rhf as rhf_grad, rks as rks_grad, uks as uks_grad  # noqa: E402
from pyscf.hessian import rhf as rhf_hess, uhf as uhf_hess, rks as rks_hess, uks as uks_hess, thermo  # noqa: E402
from pyscf.solvent import pcm as pcm_mod, smd as smd_mod, _attach_solvent  # noqa: E402
from pyscf.solvent.grad import pcm as pcm_grad, smd as smd_grad  # noqa: E402
from pyscf.solvent.hessian import pcm as pcm_hess, smd as smd_hess  # noqa: E402

PARTS = [
    # --- the SCF
    (two_level, '_veff', 'two-level build', by_model), (two_level, '_veff_at_reference', 'two-level build at a reference'),
    (hf.SCF, 'get_jk', 'exact get_jk', by_omega), (hf.SCF, 'eig', 'eig'), (uhf.UHF, 'eig', 'eig'),
    (hf.SCF, 'get_fock', 'get_fock (DIIS)'), (uhf.UHF, 'get_fock', 'get_fock (DIIS)'),
    (hf.SCF, 'get_hcore', 'get_hcore'), (hf.SCF, 'get_ovlp', 'get_ovlp'), (hf.SCF, 'get_init_guess', 'initial guess'),
    (hf.SCF, 'get_grad', 'SCF orbital gradient'), (uhf.UHF, 'get_grad', 'SCF orbital gradient'),
    (sgx_mod._SGXHF, 'get_jk', 'sgx get_jk', by_omega), (sgx_mod.SGX, 'get_jk', 'SGX.get_jk (object)'),
    (sgx_mod.SGX, 'build', 'SGX.build'), (sgx_mod._SGXHF, '_sgx_energy_on_grid', 'sgx energy on the larger grid'),
    (sgx_jk, 'get_k_only', 'sgx_jk.get_k_only'), (sgx_jk, 'get_jk_favork', 'sgx_jk.get_jk_favork'),
    (sgx_jk, 'get_jk_favorj', 'sgx_jk.get_jk_favorj'), (sgx_jk, '_get_k_only_many', 'sgx_jk._get_k_only_many'),
    (sgx_jk, 'get_k_mo', 'sgx_jk.get_k_mo'), (sgx_jk.SGXData, 'build', 'SGXData.build'),
    (df_jk, 'get_j', 'RI-J (df_jk.get_j)'), (df_jk, 'get_jk', 'df_jk.get_jk'),
    (df_jk._RIJEngineData, '__init__', 'RI-J engine data'),
    (numint.NumInt, 'nr_rks', 'XC nr_rks'), (numint.NumInt, 'nr_uks', 'XC nr_uks'),
    (numint.NumInt, 'nr_nlc_vxc', 'VV10 nr_nlc_vxc'), (gen_grid.Grids, 'build', 'grids build'),
    (rks_mod, 'prune_small_rho_grids_', 'grids pruning'),
    (pcm_mod.PCM, 'build', 'solvent surface build'), (smd_mod.SMD, 'build', 'solvent surface build'),
    (pcm_mod.PCM, '_get_vind', 'solvent _get_vind'), (pcm_mod.PCM, '_get_v', 'solvent _get_v (density -> potential)'),
    (pcm_mod.PCM, '_get_vmat', 'solvent _get_vmat (charges -> Fock)'), (pcm_mod.PCM, '_get_q', 'solvent _get_q'),
    (pcm_mod, '_make_K', 'solvent _make_K'), (pcm_mod, 'get_D_S', 'solvent get_D_S'),
    (smd_mod, 'get_cds_legacy', 'solvent CDS'),
    # --- the gradient
    (rhf_grad, 'jk_energy_per_atom', 'grad jk_energy_per_atom', lambda lab, args, kw: lab + (
        ' LR' if kw.get('omega') else '')),
    (rks_grad, '_get_vxc_de', 'grad XC+VV10 on the grid'), (uks_grad, '_get_vxc_de', 'grad XC+VV10 on the grid'),
    (rks_grad, 'get_vxc_dm', 'grad XC'), (rks_grad, 'get_nlc_vxc_dm', 'grad VV10'),
    (rks_grad, 'get_vxc', 'grad XC (matrices)'), (rks_grad, 'get_nlc_vxc', 'grad VV10 (matrices)'),
    (rhf_grad.GradientsBase, 'hcore_generator', 'grad hcore_generator'),
    (rhf_grad.GradientsBase, 'get_ovlp', 'grad get_ovlp'),
    (pcm_grad, 'grad_qv', 'solvent grad_qv'), (pcm_grad, 'grad_solver', 'solvent grad_solver'),
    (smd_grad, 'grad_solver', 'solvent grad_solver'), (pcm_grad, 'grad_nuc', 'solvent grad_nuc'),
    (sgx_grad, 'get_jk_grad', 'sgx grad get_jk_grad'), (sgx_grad, 'get_k_grad_only', 'sgx grad K'),
    (df_grad, 'get_j', 'RI-J gradient'), (df_grad, '_get_j_engine', 'RI-J gradient (engine)'),
    # --- the Hessian: the energy's second derivative at fixed orbitals
    (sgx_hess, 'get_k_deriv', 'sgx_deriv: exchange terms'), (rij_hess, 'get_j_deriv', 'sgx_deriv: RI-J Coulomb terms'),
    (rhf_hess, 'hess_jk_energy', 'hess_jk_energy', lambda lab, args, kw: lab + (' LR' if kw.get('omega') else '')),
    (rhf_hess, '_hcore_deriv2_dm_', 'hess hcore second derivatives'),
    (uks_hess, '_get_vxc_diag', 'XC d2: diagonal'), (uks_hess, '_get_vxc_deriv2_dm', 'XC d2: pair terms'),
    (rks_hess, '_get_vxc_diag', 'XC d2: diagonal'), (rks_hess, '_get_vxc_deriv2_dm', 'XC d2: pair terms'),
    (rks_hess, '_get_exc_deriv2_grid_response', 'XC d2: grid response'), (rks_hess, '_get_enlc_deriv2', 'VV10 d2'),
    (rks_hess, '_get_exc_deriv2', 'XC d2: one pass, with the grid response'),
    (rks_hess, '_vv10_grid_response_terms', 'VV10 d2: grid response terms'),
    (rks_hess, '_becke_weight_derivs', 'Becke weight derivatives'),
    (rks_hess._VV10HessData, 'weight1_pair', 'vv10.weight1_pair'),
    (rks_hess._VV10HessData, 'grid_response_pair', 'vv10.grid_response_pair'),
    (rks_hess._VV10HessData, '__init__', 'vv10 data'),
    # the Fock matrix derivatives
    (uks_hess, '_get_vxc_deriv1', 'XC Fock derivative'), (rks_hess, '_get_vxc_deriv1', 'XC Fock derivative'),
    (rks_hess, '_get_vnlc_deriv1', 'VV10 Fock derivative'),
    (uks_hess, '_get_jk', 'J/K Fock derivative'), (uhf_hess, '_get_jk', 'J/K Fock derivative'),
    (rhf_hess, '_get_jk', 'J/K Fock derivative'),
    # the CPHF equations
    (ucphf, 'solve_residual', 'CPHF solve_residual'), (cphf, 'solve_residual', 'CPHF solve_residual'),
    (ucphf, 'solve_two_level', 'CPHF solve_two_level'), (cphf, 'solve_two_level', 'CPHF solve_two_level'),
    (rks_hess.Hessian, 'gen_vind_two_level', 'two-level CPHF: its response functions'),
    (uks_hess.Hessian, 'gen_vind_two_level', 'two-level CPHF: its response functions'),
    (rks_hess, 'get_vnlc_resp', 'VV10 response (AO)'), (rks_hess, 'get_vnlc_resp_mo', 'VV10 response'),
    (numint.NumInt, 'nr_uks_fxc', 'XC response (AO)'), (numint.NumInt, 'nr_rks_fxc', 'XC response (AO)'),
    (numint.NumInt, 'cache_xc_kernel', 'XC kernel on the response grid'),
    (rhf_hess, '_hess_elec_mo1', 'hess_elec: CPHF terms'),
    (uks_hess.Hessian, 'partial_hess_elec', 'partial_hess_elec'), (rks_hess.Hessian, 'partial_hess_elec', 'partial_hess_elec'),
    (uks_hess.Hessian, 'solve_mo1', 'solve_mo1'), (rks_hess.Hessian, 'solve_mo1', 'solve_mo1'),
    (rhf_hess.HessianBase, 'hess_nuc', 'hess_nuc'),
    # the solvent's terms
    (pcm_hess, 'analytical_grad_vmat', "solvent Fock derivative"), (pcm_hess, 'analytical_hess_nuc', 'solvent hess_nuc'),
    (pcm_hess, 'analytical_hess_qv', 'solvent hess_qv'), (pcm_hess, 'analytical_hess_solver', 'solvent hess_solver'),
    (smd_hess, 'get_cds', 'solvent CDS Hessian'), (pcm_mod.PCM, '_B_dot_x', 'solvent response (_B_dot_x)'),
    (pcm_mod, '_int1e_grids_dot', 'solvent _int1e_grids_dot'), (pcm_mod, '_int1e_grids_deriv', 'solvent _int1e_grids_deriv'),
    (two_level, '_veff_at_cheap_build', 'two-level build at a reference'),
]
_fitted = getattr(pcm_mod, 'FittedSurfaceTerms', None)   # the cheap model's solvent term through its RI-J fit
if _fitted is not None:
    PARTS += [(_fitted, 'prepare', 'fitted solvent: set-up'), (_fitted, '_get_vind', 'fitted solvent: passes of its own'),
              (_fitted, 'fitted_densities', 'fitted solvent: charges within the J build')]
for part in PARTS:
    wrap(*part)
for name in dir(numint):        # the fused kernels of the XC terms
    cls = getattr(numint, name)
    if isinstance(cls, type) and name.startswith('_Fused'):
        for meth in ('uks_fxc_mo', 'rks_fxc_mo', 'nr_rks', 'nr_uks', 'get_vxc_grad_q', 'get_vxc_grad_q_uks',
                     'dot_terms', 'dot_terms_q', 'dot_terms_owner_mo'):
            if meth in vars(cls):
                wrap(cls, meth, 'fused ' + meth)

# the J and K of the CPHF response under sgx_response (module function: looked up at each call)
_sgx_scf = rhf_hess._sgx_response_scf


def _sgx_response_scf(*args, **kwargs):
    mf = _sgx_scf(*args, **kwargs)
    for name in ('get_jk', 'get_j', 'get_k'):
        setattr(mf, name, timed(getattr(mf, name), 'response ' + name))
    return mf


rhf_hess._sgx_response_scf = _sgx_response_scf

atom = getattr(molecules, a.mol.upper(), None) or a.mol
out = os.path.join(a.out, 'pyscf.out')
mol = gto.M(atom=atom, basis=a.basis, charge=a.charge, spin=a.spin, verbose=4, output=out)
if a.displace:
    x = mol.atom_coords() + numpy.random.default_rng(a.seed).normal(scale=a.displace, size=(mol.natm, 3))
    mol.set_geom_(x, unit='Bohr')
UKS = a.spin != 0
SWITCHES = []
for item in filter(None, a.switches.split(',')):
    name, value = item.split('=')
    value = None if value.lower() == 'none' else float(value)
    if name == 'solvent_fit':
        SWITCHES.append((name, bool(value)))
    elif hasattr(two_level, name):
        if value is not None and getattr(two_level, name) is not None:
            value = type(getattr(two_level, name))(value)
        setattr(two_level, name, value)
        print(f'    scf.two_level.{name} = {getattr(two_level, name)}')
    else:
        print(f'    (not set, this tree has no scf.two_level.{name})')


def make_mf(mol, rijcosx=False):
    '''make_mf of examples/wb97mv_ts.py, with the solvent'''
    mf = (dft.UKS if UKS else dft.RKS)(mol, xc=a.xc)
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    if a.rho_cutoff:
        mf.small_rho_cutoff = a.rho_cutoff
    if rijcosx:
        mf = mf.RIJCOSX(auxbasis=df.aug_etb(mol))
        if a.no_e2:
            mf.with_df.grids_level_energy = None
    if a.solvent != 'none':
        mf = mf.SMD()
        mf.with_solvent.solvent = a.solvent
    mf.two_level = not a.plain
    for name, value in SWITCHES:
        if name == 'solvent_fit' and hasattr(mf, 'two_level_solvent_fit'):
            mf.two_level_solvent_fit = value
            print(f'    mf.two_level_solvent_fit = {value}')
    mf.set_second_grids(2)
    mf.set_second_nlcgrids(1)
    if a.conv_tol:
        mf.conv_tol = a.conv_tol
    return mf


say(f'pyscf {pyscf.__file__}, {lib.num_threads()} threads, max_memory {mol.max_memory} MB; {mol.natm} atoms, '
    f'{mol.nao} AOs, {mol.nelec} electrons, {"UKS" if UKS else "RKS"} {a.xc}/{a.basis}, solvent {a.solvent}, '
    f'model {a.model}, small_rho_cutoff {a.rho_cutoff}'
    + (f', displaced by {a.displace} Bohr (seed {a.seed})' if a.displace else '')
    + (', no energy on the larger SGX grid' if a.no_e2 and a.model == 'rijcosx' else ''))
mf = make_mf(mol, a.model == 'rijcosx')
dm0 = None
if a.load:
    z = numpy.load(a.load + '.npz')
    dm0 = mf.make_rdm1(z['mo_coeff'], z['mo_occ'])
if steps == ['cphf']:
    # the orbitals of --load as they are, no SCF: the CPHF equations take nothing else from one
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = z['mo_coeff'], z['mo_occ'], z['mo_energy']
    mf.e_tot, mf.converged = float(z['e_tot']), True
    if a.solvent != 'none':
        mf.with_solvent.build()
    say(f'the orbitals of {a.load}.npz, no SCF (E = {mf.e_tot:.10f})')
else:
    t = time.perf_counter()
    mf.kernel(dm0=dm0)
    dt = time.perf_counter() - t
    say(f'SCF ({a.model}): {dt:.1f} s, E = {mf.e_tot:.10f}, converged {mf.converged}, {getattr(mf, "cycles", "?")} '
        f'{"cycles" if a.plain else "Fock builds of the model"}; XC grid {mf.grids.weights.size} points, VV10 grid '
        f'{mf.nlcgrids.weights.size}'
        + (f', {mf.with_solvent.surface["grid_coords"].shape[0]} surface points' if a.solvent != 'none' else ''))
    table('the SCF', dt)
if a.save:
    numpy.savez(a.save + '.npz', mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ, mo_energy=mf.mo_energy, e_tot=mf.e_tot)
if a.release_store:
    # the semi-direct ERIs of the SCF's exact J/K (SCF.semi_direct), which stay allocated after the SCF
    import gc
    before = lib.current_memory()[0]
    held = 0
    for vhfopt in getattr(mf, '_opt', {}).values():
        sd = getattr(vhfopt, '__dict__', {}).pop('semi_direct_eri', None)
        if sd is not None:
            held += sd.nbytes
        del sd
    mf.semi_direct = False
    gc.collect()
    say(f'released the semi-direct ERIs ({held / 1e6:.0f} MB): RSS {before:.0f} -> {lib.current_memory()[0]:.0f} MB')
if 'grad' in steps:
    t = time.perf_counter()
    g = mf.Gradients().kernel()
    dt = time.perf_counter() - t
    say(f'gradient ({a.model}): {dt:.1f} s, max |g| {abs(g).max():.3e}, sum over atoms {abs(g.sum(axis=0)).max():.1e}')
    table('the gradient', dt)
    if a.save:
        numpy.save(a.save + '_grad.npy', g)


def hessian_object():
    hobj = mf.Hessian()
    hobj.grid_response = not a.no_grid_response
    if a.sgx_response:
        hobj.sgx_response = True
    if a.response_auxbasis:
        hobj.sgx_response_auxbasis = a.response_auxbasis
    if a.sgx_deriv is not None:
        hobj.sgx_deriv = True
        hobj.sgx_deriv_level = a.sgx_deriv
        hobj.sgx_deriv_auxbasis = a.deriv_auxbasis
    if a.cphf_two_level:
        hobj.cphf_two_level = a.cphf_two_level == 'on'
    if a.cphf_xc_single:
        hobj.cphf_xc_single = a.cphf_xc_single == 'on'
    if a.xc_amplification is not None:
        numint.FXC_SINGLE_AMPLIFICATION = a.xc_amplification
    if a.cphf_tol:
        hobj.cphf_residual_tol = a.cphf_tol
    if a.cheap_tol:
        rhf_hess.TWO_LEVEL_CHEAP_TOL = a.cheap_tol
    if a.cheap_floor is not None:
        rhf_hess.TWO_LEVEL_CHEAP_TOL_FLOOR = a.cheap_floor
    return hobj


if 'cphf' in steps:
    # The CPHF equations of the Hessian alone: the Fock derivatives that --save-cphf wrote (--load-cphf), with
    # the orbitals of that run (--load). Against the first-order orbitals stored with them: the largest
    # difference, and that of the terms that hess_elec takes from them (with what solve_mo1 keeps for it).
    hobj = hessian_object()
    tags = 'ab' if UKS else ['']
    load = lambda name: [numpy.load(f'{a.load_cphf}_{name}{t}.npy') for t in tags]  # noqa: E731

    class H1File:
        """The Fock derivatives of an atom, read when asked for: a Hessian whose CPHF does not fit beside them
        keeps them in a file (hessian.rhf._h1ao_out_of_core)"""
        def __init__(self, name):
            self.name = name

        def __getitem__(self, ia):
            return numpy.array(numpy.load(self.name, mmap_mode='r')[ia])
    h1ao = [H1File(f'{a.load_cphf}_h1ao{t}.npy') for t in tags]
    mo1_ref, e1_ref = load('mo1'), load('e1')
    h1occ = load('h1occ') if os.path.exists(f'{a.load_cphf}_h1occ{tags[0]}.npy') else None
    one = (lambda v: v) if UKS else (lambda v: v[0])     # noqa: E731
    mo_occ = mf.mo_occ if UKS else [mf.mo_occ]
    mo_coeff = mf.mo_coeff if UKS else [mf.mo_coeff]
    mo_energy = mf.mo_energy if UKS else [mf.mo_energy]
    atmlst = range(mol.natm)
    log = logger.new_logger(mf, mf.verbose)
    t = time.perf_counter()
    kwargs = {} if h1occ is None else {'h1occ': one(h1occ)}
    # as the kernel of a Hessian with a solvent: the solvent responds to the first-order densities
    solvent_on = {} if a.solvent == 'none' else {'equilibrium_solvation': True}
    with lib.temporary_env(getattr(mf, 'with_solvent', mf), **solvent_on):
        if a.solvent != 'none':
            # the factorized surface matrix, which the SCF of a whole run has made before
            mf.with_solvent._B_dot_x(numpy.eye(mol.nao)[numpy.newaxis])
        if a.resident:
            # the memory of a whole Hessian at this point: arrays held beside the CPHF
            ballast = []

            def hold(mb):
                now = lib.current_memory()[0]
                while ballast and now > mb + 25:
                    ballast.pop()
                    now = lib.current_memory()[0]
                while now < mb - 25:
                    ballast.append(numpy.ones(50 * 125000))
                    now = lib.current_memory()[0]
                say(f'{len(ballast) * 50} MB held beside the CPHF: {now:.0f} MB resident')
            at_start, at_blocks = [float(x) for x in a.resident.split(',')]
            hold(at_start)
            block_atoms = rhf_hess._cphf_block_atoms

            def held_block_atoms(*args):
                hold(at_blocks)
                return block_atoms(*args)
            rhf_hess._cphf_block_atoms = held_block_atoms
        t = time.perf_counter()
        mo1, e1 = hobj.solve_mo1(mf.mo_energy, mf.mo_coeff, mf.mo_occ, one(h1ao), None, atmlst, verbose=log, **kwargs)
    dt = time.perf_counter() - t
    mo1_new, e1_new = (mo1, e1) if UKS else ([mo1], [e1])
    dmo1 = max(abs(numpy.asarray([mo1_new[s][ia] for ia in atmlst]) - mo1_ref[s]).max() for s in range(len(tags)))

    def cphf_terms(m1, me1):
        out = 0
        for s in range(len(tags)):
            occ = mo_occ[s] > 0
            out = out + rhf_hess._hess_elec_mo1(mol, atmlst, h1ao[s], m1[s], me1[s], mo_coeff[s][:,occ],
                                                mo_energy[s][occ], max_memory=4000,
                                                h1occ=None if h1occ is None else h1occ[s])
        return out * (2 if UKS else 4)
    new = cphf_terms(mo1_new, e1_new)
    ref = cphf_terms(mo1_ref, e1_ref)
    second = rhf_hess._take_second_order(hobj, mo1)
    tril = numpy.tril(numpy.ones((mol.natm, mol.natm), dtype=bool))
    say(f'CPHF alone: {dt:.1f} s (two-level {hobj.cphf_two_level}, XC response in single precision '
        f'{getattr(hobj, "cphf_xc_single", None)} with amplification {getattr(numint, "FXC_SINGLE_AMPLIFICATION", None)}, '
        f'tol {hobj.cphf_residual_tol}, cheap-model '
        f'tolerance factor {rhf_hess.TWO_LEVEL_CHEAP_TOL} and floor {rhf_hess.TWO_LEVEL_CHEAP_TOL_FLOOR}); '
        f'against the stored solution: max |d mo1| {dmo1:.2e}, '
        f'the Hessian terms of the orbitals max |d| {abs(new - ref)[tril].max():.2e} without and '
        f'{abs(new + (0 if second is None else second) - ref)[tril].max():.2e} with the second-order term '
        f'(largest element of that term {0 if second is None else abs(second)[tril].max():.2e})')
    # for the comparison of two such runs with each other
    numpy.save(os.path.join(a.out, 'cphf_terms.npy'), new + (0 if second is None else second))
    table('the CPHF', dt)
if 'hess' in steps:
    hobj = hessian_object()
    if a.save_cphf:
        solve_mo1 = hobj.solve_mo1

        def solve_and_save(mo_energy, mo_coeff, mo_occ, h1ao, *args, **kwargs):
            out = solve_mo1(mo_energy, mo_coeff, mo_occ, h1ao, *args, **kwargs)
            h1occ = kwargs.get('h1occ')
            spins = 'ab' if UKS else ' '
            for s, tag in enumerate(spins):
                tag = tag.strip()
                parts = {'h1ao': h1ao[s] if UKS else h1ao, 'mo1': out[0][s] if UKS else out[0],
                         'e1': out[1][s] if UKS else out[1]}
                if h1occ is not None:
                    parts['h1occ'] = h1occ[s] if UKS else h1occ
                for name, v in parts.items():
                    numpy.save(f'{a.save_cphf}_{name}{tag}.npy', numpy.asarray([v[ia] for ia in range(mol.natm)]))
            return out
        hobj.solve_mo1 = solve_and_save
    t = time.perf_counter()
    h = hobj.kernel()
    dt = time.perf_counter() - t
    say(f'Hessian: {dt:.1f} s (grid_response {hobj.grid_response}, sgx_response {hobj.sgx_response}, response '
        f'auxbasis {hobj.sgx_response_auxbasis}; sgx_deriv {hobj.sgx_deriv}, level {hobj.sgx_deriv_level}, its '
        f'auxbasis {hobj.sgx_deriv_auxbasis})')
    table('the Hessian', dt)
    numpy.save(a.hess_out or os.path.join(a.out, 'hessian.npy'), h)
    w = thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber']
    say('lowest frequencies (cm-1): ' + ' '.join(f'{x:.1f}' for x in w[:8]))
EVENTS.close()
say(f'total {time.perf_counter() - T0:.0f} s')
