"""The dependence test of _lr_eig: each preconditioned correction is projected on the trial space and dropped when
the length of what is left is below sqrt(lindep) = 1e-6 (eigh) or when its overlap eigenvalue is below lindep
(real_eig). The corrections are not normalized first, so their length goes with the residual, and in the last
cycles of a tight conv_tol (|r| below about 1e-6) independent corrections are dropped. Variant 'rel' normalizes
each correction before the projection (and projects twice in eigh), as lib.davidson1 does.
Synthetic matrices (eigh), then UKS formaldehyde cation and RKS formaldehyde, def2-SVP, wB97M-V, TDA (eigh) and
TDDFT (real_eig), 5 states, conv_tol 1e-5 and 1e-7, block 20 and block = nstates.
    python davidson_lindep.py [synthetic|molecules|all]"""
import inspect
import sys
import time
import numpy as np
from pyscf import gto, dft
from pyscf.lib import logger
from pyscf.tdscf import _lr_eig, uhf as td_uhf, rhf as td_rhf

what = sys.argv[1] if len(sys.argv) > 1 else 'all'

def build(rel):
    src_h = inspect.getsource(_lr_eig.eigh)
    src_r = inspect.getsource(_lr_eig.real_eig)
    if rel:
        a = ('                xt[k] = precond(xk, e[0])\n'
             '        xt -= xs.conj().dot(xt.T).T.dot(xs)\n')
        assert src_h.count(a) == 1
        src_h = src_h.replace(a, '                xt[k] = precond(xk, e[0])\n'
                                 '                xt[k] /= np.linalg.norm(xt[k])\n'
                                 '        for _ in range(2):\n'
                                 '            xt -= xs.conj().dot(xt.T).T.dot(xs)\n')
        b = ('        XY_new = precond(np.vstack([R_x[:,r_index], R_y[:,r_index]]).T, w[r_index])\n')
        assert src_r.count(b) == 1
        src_r = src_r.replace(b, b + '        XY_new /= np.linalg.norm(XY_new, axis=1)[:,None]\n')
        c = '                    R_x[:,r_index].copy(), R_y[:,r_index].copy(), lindep)\n'
        assert src_r.count(c) == 1
        src_r = src_r.replace(c, '                    R_x[:,r_index] / r_norms[r_index], R_y[:,r_index] / r_norms[r_index], lindep)\n')
    out = {}
    for si in (20, None):
        ns = dict(vars(_lr_eig))
        ns['MAX_SPACE_INC'] = si
        exec(src_h, ns)
        exec(src_r, ns)
        out[si] = (ns['eigh'], ns['real_eig'])
    return out

solvers = {'orig': build(False), 'rel': build(True)}

def synthetic():
    for n in (300, 1000):
        for coupling in (0.002, 0.01, 0.03):
            rng = np.random.default_rng(1)
            d = np.sort(rng.uniform(0.2, 2.0, n))
            a = rng.standard_normal((n, n)) * coupling
            a = (a + a.T) / 2 + np.diag(d)
            ref = np.linalg.eigvalsh(a)[:5]
            for tol in (1e-5, 1e-7, 1e-9):
                row = []
                for variant in ('orig', 'rel'):
                    for si in (20, None):
                        ncall = [0, 0]
                        def aop(x):
                            ncall[0] += 1
                            ncall[1] += len(x)
                            return np.asarray(x) @ a
                        def precond(x, e):
                            dd = d - e
                            dd[abs(dd) < 1e-8] = 1e-8
                            return x / dd
                        def pick(w, v, nroots, envs):
                            idx = np.argsort(w)
                            return w[idx], v[:, idx], idx
                        x0 = np.zeros((5, n))
                        x0[np.arange(5), np.arange(5)] = 1
                        conv, e, x = solvers[variant][si][0](
                            aop, x0, precond, tol_residual=tol, nroots=5, pick=pick, max_cycle=200,
                            verbose=logger.Logger(sys.stdout, 0))
                        row.append(f'{variant} {si or "n":>2}: {"ok" if all(conv) else "NO"} {ncall[0]:3d}/{ncall[1]:4d} {abs(e - ref).max():.0e}')
                print(f'n {n:4d} noise {coupling:5.3f} tol {tol:5.0e} | ' + ' | '.join(row), flush=True)

def molecules():
    geom = 'C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588'
    for spin in (1, 0):
        mol = gto.M(atom=geom, charge=spin, spin=spin, basis='def2-svp', verbose=0)
        mf = (dft.UKS if spin else dft.RKS)(mol, xc='wb97m-v')
        mf.grids.atom_grid = (99, 590)
        mf.nlcgrids.atom_grid = (50, 194)
        mf.conv_tol = 1e-10
        mf.kernel()
        for method in ('TDA', 'TDDFT'):
            for conv_tol in (1e-5, 1e-7):
                for variant in ('orig', 'rel'):
                    for si in (20, None):
                        eigh, real_eig = solvers[variant][si]
                        for mod in (td_uhf, td_rhf):
                            mod.lr_eigh = eigh
                            mod.real_eig = real_eig
                        td = getattr(mf, method)()
                        td.nstates = 5
                        td.conv_tol = conv_tol
                        ncall = [0, 0]
                        vind0, hdiag = td.gen_vind()
                        def counted(mf_=None, _v=vind0, _h=hdiag):
                            def vind(x):
                                ncall[0] += 1
                                ncall[1] += len(x)
                                return _v(x)
                            return vind, _h
                        td.gen_vind = counted
                        t0 = time.perf_counter()
                        td.kernel()
                        print(f'{"UKS" if spin else "RKS"} {method:5s} {conv_tol:5.0e} {variant:4s} block {si or "nstates":7}: '
                              f'{time.perf_counter() - t0:5.1f} s, calls {ncall[0]:3d}, vectors {ncall[1]:4d}, '
                              f'converged {all(td.converged)!s:5s} e (eV) {np.round(td.e * 27.211386, 6)}', flush=True)

if what in ('synthetic', 'all'):
    synthetic()
if what in ('molecules', 'all'):
    molecules()
