'''The parts of the solvent model (IEF-PCM, as in SMD) that run in numpy, against rearrangements that give the same
numbers: (1) get_D_S, the surface matrices of the solvent's setup, one block of rows after the other (serial) against
the same blocks over the threads; (2) the solver term of the gradient, grad_solver, four passes over the pairs of
surface points (two with dS, two with dD) against one pass (the passes are bilinear in their two vectors, and the
dD pass computes dS as well), with S q by blocks of rows instead of the stored S; (3) the passes of the surface
integrals in the gradient that only make the Fock term. Prototypes here; nothing in the tree is changed.
Usage: solvent_serial_parts.py XYZ|NAME --load PREFIX [--charge 0] [--spin 0] [--basis def2-tzvpd] [--solvent water]'''
import argparse, time
from concurrent.futures import ThreadPoolExecutor
import numpy
import scipy.spatial
from scipy.special import erf
import pyscf
from pyscf import gto, dft, lib
from pyscf.solvent import pcm, smd
from pyscf.solvent.grad import pcm as pcm_grad
from pyscf.solvent.grad import smd as smd_grad
import molecules

p = argparse.ArgumentParser()
p.add_argument('mol'); p.add_argument('--charge', type=int, default=0); p.add_argument('--spin', type=int, default=0)
p.add_argument('--basis', default='def2-tzvpd'); p.add_argument('--load', required=True)
p.add_argument('--solvent', default='water'); p.add_argument('--out', default='.')
a = p.parse_args()
T0 = time.perf_counter()
PI = numpy.pi


def say(msg):
    print(f'>>> [{time.perf_counter() - T0:7.1f} s, {lib.current_memory()[0] / 1e3:5.1f} GB] {msg}', flush=True)


def timed(fn, *args, **kwargs):
    t = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t


def blocks_over_threads(n, rows, fn):
    '''fn(i0, i1) for the blocks of rows, over the threads (numpy's kernels release the interpreter lock)'''
    nthreads = lib.num_threads()
    rows = max(1, rows // nthreads)
    tasks = list(lib.prange(0, n, rows))
    with lib.with_omp_threads(1):
        with ThreadPoolExecutor(nthreads) as pool:
            list(pool.map(lambda t: fn(*t), tasks))


def get_D_S_threads(surface, with_S=True, with_D=False):
    '''pcm.get_D_S with its blocks of rows over the threads; every element as there'''
    charge_exp, grid_coords = surface['charge_exp'], surface['grid_coords']
    switch_fun, norm_vec, R_vdw = surface['switch_fun'], surface['norm_vec'], surface['R_vdw']
    n = grid_coords.shape[0]
    S = numpy.empty((n, n)) if with_S else None
    D = numpy.empty((n, n)) if with_D else None
    xi_j = charge_exp[None, :]

    def block(i0, i1):
        xi_i = charge_exp[i0:i1, None]
        xi_ij = xi_i * xi_j / (xi_i**2 + xi_j**2)**0.5
        rij = scipy.spatial.distance.cdist(grid_coords[i0:i1], grid_coords)
        xi_r_ij = xi_ij * rij
        rij[numpy.arange(i1-i0), numpy.arange(i0, i1)] = 1
        s_rows = erf(xi_r_ij) / rij
        if with_S:
            S[i0:i1] = s_rows
        if with_D:
            drij = numpy.expand_dims(grid_coords[i0:i1], axis=1) - grid_coords
            nrij = numpy.sum(drij * norm_vec, axis=-1)
            D[i0:i1] = s_rows*nrij/rij**2 - 2.0*xi_r_ij/PI**0.5*numpy.exp(-xi_r_ij**2)*nrij/rij**3
    blocks_over_threads(n, max(1, int(128e6 / 8 / (n * 3))) * lib.num_threads(), block)
    if with_S:
        numpy.fill_diagonal(S, charge_exp * (2.0 / PI)**0.5 / switch_fun)
    if with_D:
        numpy.fill_diagonal(D, -charge_exp * (2.0 / PI)**0.5 / (2.0 * R_vdw))
    return D, S


def S_dot(surface, q):
    '''S q by blocks of rows, without S'''
    charge_exp, grid_coords, switch_fun = surface['charge_exp'], surface['grid_coords'], surface['switch_fun']
    n = grid_coords.shape[0]
    out = numpy.empty(n)
    xi_j = charge_exp[None, :]
    diag = charge_exp * (2.0 / PI)**0.5 / switch_fun

    def block(i0, i1):
        xi_i = charge_exp[i0:i1, None]
        xi_ij = xi_i * xi_j / (xi_i**2 + xi_j**2)**0.5
        rij = scipy.spatial.distance.cdist(grid_coords[i0:i1], grid_coords)
        xi_ij *= rij
        rows = numpy.arange(i1-i0), numpy.arange(i0, i1)
        rij[rows] = 1
        s_rows = erf(xi_ij) / rij
        s_rows[rows] = diag[i0:i1]
        out[i0:i1] = s_rows @ q
    blocks_over_threads(n, max(1, int(128e6 / 8 / n)) * lib.num_threads(), block)
    return out


def d1_both(surface, v_d, q_d, v_s, q_s):
    '''pcm_grad._d1_antisym(surface, 'D', v_d, q_d) + _d1_antisym(surface, 'S', v_s, q_s) in one pass over the pairs'''
    n = v_d.shape[0]
    out = numpy.zeros([n, 3])

    def block(i0, i1):
        dD, dS, _ = pcm_grad.get_dD_dS(surface, None, with_D=True, rows=(i0, i1))
        out[i0:i1] = (v_d[i0:i1, None] * numpy.einsum('ijx,j->ix', dD, q_d)
                      + v_s[i0:i1, None] * numpy.einsum('ijx,j->ix', dS, q_s))
        return numpy.array([numpy.einsum('i,ijx->jx', v_d[i0:i1], dD), numpy.einsum('i,ijx->jx', v_s[i0:i1], dS)])
    back = pcm_grad._sum_row_blocks(n, pcm_grad._d1_block_rows(n), block)
    out -= back[0] * q_d[:, None] + back[1] * q_s[:, None]
    return out


def grad_solver_one_pass(pcmobj, parts):
    '''The solver term of the gradient for IEF-PCM and SMD (grad_solver of pcm_grad, smd_grad) with one pass over
    the pairs of surface points'''
    im = pcmobj._intermediates
    surface = pcmobj.surface
    gridslice = surface['gslice_by_atom']
    v_grids, A, D, q = im['v_grids'], im['A'], im['D'], im['q']
    t = time.perf_counter()
    vK_1 = pcm._K_solve(pcmobj, v_grids, trans=True)
    parts['K^-T v'] = time.perf_counter() - t
    t = time.perf_counter()
    dF, dA = pcm_grad.get_dF_dA(surface, pcmobj.surface_discretization_method)
    dSii = numpy.expand_dims(-surface['charge_exp'] * (2.0/PI)**0.5 / surface['switch_fun']**2, axis=(1, 2)) * dF
    dSii = dSii.transpose([2, 0, 1])
    dA = dA.transpose([2, 0, 1])
    parts['dF, dA'] = time.perf_counter() - t
    epsilon = pcmobj.eps
    if pcmobj.method.upper() == 'SMD':
        epsilon = pcmobj.eps or (pcmobj.solvent_descriptors or smd.solvent_db[pcmobj.solvent])[5]
    f_epsilon = (epsilon - 1.0)/(epsilon + 1.0)
    fac = f_epsilon/(2.0*PI)
    t = time.perf_counter()
    vK_1_D = vK_1.dot(D)
    vK_1_DA = vK_1_D * A
    Sq = S_dot(surface, q)
    parts['v D and S q'] = time.perf_counter() - t
    t = time.perf_counter()
    # 0.5 fac [d1(D; vK_1, A v) + d1(D; vK_1, A S q)] - 0.5 [d1(S; vK_1, q) - fac d1(S; vK_1 D A, q)]
    d1 = d1_both(surface, 0.5*fac*vK_1, A*v_grids + A*Sq, -0.5*(vK_1 - fac*vK_1_DA), q)
    de = numpy.asarray([numpy.sum(d1[p0:p1], axis=0) for p0, p1 in gridslice])
    parts['the pass over the pairs'] = time.perf_counter() - t
    t = time.perf_counter()
    de += 0.5*fac * numpy.einsum('j,xjn->nx', vK_1_D * v_grids, dA)
    de -= 0.5*numpy.einsum('i,xin->nx', vK_1 * q, dSii)
    de += fac * 0.5*numpy.einsum('j,xjn->nx', vK_1_DA * q, dSii)
    de += fac * 0.5*numpy.einsum('j,xjn->nx', vK_1_D * Sq, dA)
    parts['the diagonal terms'] = time.perf_counter() - t
    return de


mol = gto.M(atom=getattr(molecules, a.mol, a.mol), basis=a.basis, charge=a.charge, spin=a.spin, verbose=0)
mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='wb97m-v').SMD()
mf.with_solvent.solvent = a.solvent
ws = mf.with_solvent
z = numpy.load(a.load + '.npz')
mf.mo_coeff, mf.mo_occ = z['mo_coeff'], z['mo_occ']
dm = mf.make_rdm1()
if dm.ndim == 3:
    dm = dm[0] + dm[1]
_, t_build = timed(ws.build)
surface = ws.surface
n = surface['grid_coords'].shape[0]
say(f'pyscf {pyscf.__file__}, {lib.num_threads()} threads; {mol.natm} atoms, {mol.nao} AOs, {n} surface points, '
    f'method {ws.method}; the surface and its matrix D {t_build:.1f} s')

# (1) the surface matrices
(d0, _), t0 = timed(pcm.get_D_S, surface, with_S=False, with_D=True)
(d1, _), t1 = timed(get_D_S_threads, surface, with_S=False, with_D=True)
say(f'get_D_S, D (the setup of every geometry): the tree {t0:.1f} s, over the threads {t1:.1f} s; largest difference '
    f'{abs(d0 - d1).max():.1e}')
d0 = d1 = None
(_, s0), t0 = timed(pcm.get_D_S, surface, with_S=True, with_D=False)
(_, s1), t1 = timed(get_D_S_threads, surface, with_S=True, with_D=False)
say(f'get_D_S, S (once in the setup for K, once in the gradient): the tree {t0:.1f} s, over the threads {t1:.1f} s; '
    f'largest difference {abs(s0 - s1).max():.1e}')
s1 = None

# the charges of the density (the K matrix and its factors are made here)
_, t = timed(ws._get_vind, dm[None])
say(f'_get_vind of the density, with K and its factors: {t:.1f} s')
_, t = timed(ws._get_vind, dm[None])
say(f'_get_vind again (the two passes over the surface integrals, the solves): {t:.1f} s')
q = ws._intermediates['q']
(sq1), t1 = timed(S_dot, surface, q)
sq0, t0 = timed(numpy.dot, s0, q)
say(f'S q: with the stored S {t0:.2f} s (after the {n*n*8e-9:.2f} GB matrix is made), by blocks of rows {t1:.2f} s; '
    f'largest difference {abs(sq0 - sq1).max():.1e} of {abs(sq0).max():.1e}')
s0 = None
ws._intermediates.pop('S', None)

# (2) the solver term of the gradient
tree_solver = smd_grad.grad_solver if ws.method.upper() == 'SMD' else pcm_grad.grad_solver
de0, t0 = timed(tree_solver, ws, dm)
ws._intermediates.pop('S', None)
parts = {}
de1, t1 = timed(grad_solver_one_pass, ws, parts)
say(f'grad_solver: the tree {t0:.1f} s, one pass {t1:.1f} s ('
    + ', '.join(f'{k} {v:.1f}' for k, v in parts.items())
    + f'); largest difference {abs(de0 - de1).max():.1e} of {abs(de0).max():.1e} Eh/Bohr')

# (3) what the gradient's call of _get_vind computes and does not use: the Fock term of the charges
_, t = timed(ws._get_vmat, ws._intermediates['q_sym'][None])
say(f'_get_vmat (the Fock term, which grad_qv does not use when it calls _get_vind for the density): {t:.1f} s')
say(f'total {time.perf_counter() - T0:.0f} s')
