"""Davidson block = nstates, and the same switching to the old block (min(20, n/2)) once the largest residual of
the roots has not halved in two cycles; against block 20. UKS (formaldehyde cation) and RKS (formaldehyde),
def2-SVP, wB97M-V, TDA and full TDDFT, 5 states, conv_tol 1e-5 and 1e-7. CPU PySCF; source-patched copies of
_lr_eig.eigh and real_eig. The switching rule was a candidate for the default; it is not in the tree.

    bench/diag/wb97mv/run.sh 6 4000 bench/diag/tda/davidson_block.py [BASIS]
"""
import inspect
import sys
import time
import numpy as np
from pyscf import gto, dft
from pyscf.tdscf import _lr_eig, uhf as td_uhf, rhf as td_rhf

basis = sys.argv[1] if len(sys.argv) > 1 else 'def2-svp'

def patched(fn, adaptive, size_var):
    src = inspect.getsource(fn)
    if adaptive:
        a = "    log.debug(f'Set max_space {max_space}, space_inc {space_inc}')\n"
        assert src.count(a) == 1
        src = src.replace(a, a + f"    space_inc_stall = max(nroots, min(20, {size_var}//2))\n    r_hist = []\n")
        b = ('        max_dx_norm = max(dx_norm[:nroots])\n' if fn is _lr_eig.eigh else
             '        max_r_norm = max(r_norms[:nroots])\n')
        assert src.count(b) == 1
        var = 'max_dx_norm' if fn is _lr_eig.eigh else 'max_r_norm'
        src = src.replace(b, b + f"        r_hist.append({var})\n"
                          "        if space_inc < space_inc_stall and len(r_hist) > 2 and r_hist[-1] > .5 * r_hist[-3]:\n"
                          "            log.debug('residual stalled: space_inc %d -> %d', space_inc, space_inc_stall)\n"
                          "            space_inc = space_inc_stall\n")
    ns = dict(vars(_lr_eig))
    exec(src, ns)
    return ns

solvers = {}
for label, si, adaptive in (('block 20', 20, False), ('block nstates', None, False),
                            ('block nstates, adaptive', None, True)):
    ns_h = patched(_lr_eig.eigh, adaptive, 'x0_size')
    ns_r = patched(_lr_eig.real_eig, adaptive, 'A_size')
    ns_h['MAX_SPACE_INC'] = ns_r['MAX_SPACE_INC'] = si
    solvers[label] = (ns_h['eigh'], ns_r['real_eig'])

geom = 'C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588'
for spin in (1, 0):
    mol = gto.M(atom=geom, charge=spin, spin=spin, basis=basis, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc='wb97m-v')
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.conv_tol = 1e-10
    mf.kernel()
    for method in ('TDA', 'TDDFT'):
        for conv_tol in (1e-5, 1e-7):
            for label, (eigh, real_eig) in solvers.items():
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
                print(f'{"UKS" if spin else "RKS"} {method:5s} {conv_tol:5.0e} {label:24s}: {time.perf_counter() - t0:5.1f} s, '
                      f'calls {ncall[0]:3d}, vectors {ncall[1]:4d}, converged {all(td.converged)!s:5s} '
                      f'e (eV) {np.round(td.e * 27.211386, 6)}', flush=True)
