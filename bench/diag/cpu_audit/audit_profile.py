'''The wB97M-V single point, gradient and analytical Hessian of the examples (grids (99,590) and (50,194), SMD water,
the two-level SCF, small_rho_cutoff 1e-7, response grids 2/1, grid_response), by their parts: the functions named in
PARTS are wrapped, and each one's wall time and process CPU time are summed, inclusive and exclusive of the wrapped
functions it calls. CPU/wall near the thread count is a threaded kernel, near 1 serial Python or numpy.
Usage: audit_profile.py XYZ|NAME [--charge 0] [--spin 0] [--basis def2-tzvpd] [--solvent water|none]
           [--steps scf,grad,hess] [--model exact|rijcosx] [--sgx-response] [--response-auxbasis aug_etb]
           [--no-grid-response] [--rho-cutoff 1e-7] [--plain] [--save PREFIX] [--load PREFIX] [--out DIR]
           [--release-store]   (drop the SCF's stored ERIs before the gradient and the Hessian)
           [--sgx-deriv LEVEL] [--deriv-auxbasis aug_etb]   (HessianBase.sgx_deriv on that grid level, and
                               its Coulomb terms by RI-J in that basis)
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
]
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
UKS = a.spin != 0


def make_mf(mol, rijcosx=False):
    '''make_mf of examples/wb97mv_ts.py, with the solvent'''
    mf = (dft.UKS if UKS else dft.RKS)(mol, xc=a.xc)
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    if a.rho_cutoff:
        mf.small_rho_cutoff = a.rho_cutoff
    if rijcosx:
        mf = mf.RIJCOSX(auxbasis=df.aug_etb(mol))
    if a.solvent != 'none':
        mf = mf.SMD()
        mf.with_solvent.solvent = a.solvent
    mf.two_level = not a.plain
    mf.set_second_grids(2)
    mf.set_second_nlcgrids(1)
    if a.conv_tol:
        mf.conv_tol = a.conv_tol
    return mf


say(f'pyscf {pyscf.__file__}, {lib.num_threads()} threads, max_memory {mol.max_memory} MB; {mol.natm} atoms, '
    f'{mol.nao} AOs, {mol.nelec} electrons, {"UKS" if UKS else "RKS"} {a.xc}/{a.basis}, solvent {a.solvent}, '
    f'model {a.model}, small_rho_cutoff {a.rho_cutoff}')
mf = make_mf(mol, a.model == 'rijcosx')
dm0 = None
if a.load:
    z = numpy.load(a.load + '.npz')
    dm0 = mf.make_rdm1(z['mo_coeff'], z['mo_occ'])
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
if 'hess' in steps:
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
