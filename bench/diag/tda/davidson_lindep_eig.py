"""_lr_eig.eig (the non-Hermitian solver of complex orbitals: GHF, k-points), here driven by the full TDDFT of
real molecules through a wrapper in place of real_eig: as it is, and with each correction normalized before the
projection (projected twice, kept when the relative length is above sqrt(lindep)). UKS formaldehyde cation and
RKS formaldehyde, def2-SVP, wB97M-V, 5 states, conv_tol 1e-5 and 1e-7, block 20 and block = nstates.
    python davidson_lindep_eig.py"""
import inspect
import sys
import time
import numpy as np
from pyscf import gto, dft, lib
from pyscf.tdscf import _lr_eig, uhf as td_uhf, rhf as td_rhf

def build(rel):
    src = inspect.getsource(_lr_eig.eig)
    if rel:
        a = ('                xt[k] = precond(xk, e[0])\n\n'
             '        xt -= xs.conj().dot(xt.T).T.dot(xs)\n'
             '        c = _conj_dot(xs, xt)\n'
             '        xt[:,:half_size] -= c.T.dot(xs[:,half_size:].conj())\n'
             '        xt[:,half_size:] -= c.T.dot(xs[:,:half_size].conj())\n')
        assert src.count(a) == 1
        src = src.replace(a, '                xt[k] = precond(xk, e[0])\n'
                             '                xt[k] /= np.linalg.norm(xt[k])\n\n'
                             '        for _ in range(2):\n'
                             '            xt -= xs.conj().dot(xt.T).T.dot(xs)\n'
                             '            c = _conj_dot(xs, xt)\n'
                             '            xt[:,:half_size] -= c.T.dot(xs[:,half_size:].conj())\n'
                             '            xt[:,half_size:] -= c.T.dot(xs[:,:half_size].conj())\n')
        b = 'xt_to_keep = (dx_norm > tol_residual) & (xt_norm > max(lindep**.5, tol_residual))'
        assert src.count(b) == 1
        src = src.replace(b, 'xt_to_keep = (dx_norm > tol_residual) & (xt_norm > lindep**.5)')
    out = {}
    for si in (20, None):
        ns = dict(vars(_lr_eig))
        ns['MAX_SPACE_INC'] = si
        exec(src, ns)
        eig = ns['eig']
        def eig_as_real(aop, x0, precond, tol_residual=1e-5, nroots=1, x0sym=None, pick=None, _eig=eig, **kw):
            def pickeig(w, v, nroots, envs):
                realidx = np.where((abs(w.imag) < 1e-3) & (w.real > 1e-3))[0]
                return lib.linalg_helper._eigs_cmplx2real(w, v, realidx, True)
            return _eig(aop, x0, precond, tol_residual=tol_residual, nroots=nroots, x0sym=x0sym,
                        pick=pickeig, **kw)
        out[si] = eig_as_real
    return out

solvers = {'orig': build(False), 'rel': build(True)}
geom = 'C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588'
for spin in (1, 0):
    mol = gto.M(atom=geom, charge=spin, spin=spin, basis='def2-svp', verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc='wb97m-v')
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.conv_tol = 1e-10
    mf.kernel()
    for conv_tol in (1e-5, 1e-7):
        for variant in ('orig', 'rel'):
            for si in (20, None):
                for mod in (td_uhf, td_rhf):
                    mod.real_eig = solvers[variant][si]
                td = mf.TDDFT()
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
                try:
                    td.kernel()
                    res = (f'converged {all(td.converged)!s:5s} e (eV) {np.round(np.asarray(td.e).real * 27.211386, 6)}')
                except Exception as err:
                    res = f'{type(err).__name__}: {err}'
                print(f'{"UKS" if spin else "RKS"} TDDFT/eig {conv_tol:5.0e} {variant:4s} block {si or "nstates":7}: '
                      f'{time.perf_counter() - t0:5.1f} s, calls {ncall[0]:3d}, vectors {ncall[1]:4d}, {res}', flush=True)
