"""TDA and full TDDFT on an SGX SCF (sgx_fit with RI-J; B3LYP, formaldehyde and its cation, def2-SVP, 5 states):
the memory layout of the density matrices the response passes to SGX's K (get_k_only, get_jk), by number of
matrices, and whether the TD runs. PySCF 2.14 stops in the RKS TDA with an AssertionError (lib.dot: c not
C-contiguous), from vk = numpy.zeros_like(dms) of a stack that lib.einsum made; the fork makes the stack
C-contiguous on entry.

    bench/diag/wb97mv/run.sh 6 4000 bench/diag/tda/sgx_td_layout.py      (the fork)
    python bench/diag/tda/sgx_td_layout.py                              (any PySCF, e.g. node1's 2.14 wheel)
"""
import traceback
import numpy
import pyscf
from pyscf import gto, dft, sgx
from pyscf.sgx import sgx_jk

print('pyscf', pyscf.__version__, pyscf.__file__, flush=True)
seen = []
def recording(fn):
    def wrapper(sgx_obj, dm, *args, **kwargs):
        d = numpy.asarray(dm)
        nao = d.shape[-1]
        seen.append((fn.__name__, d.reshape(-1, nao, nao).shape[0], d.flags.c_contiguous))
        return fn(sgx_obj, dm, *args, **kwargs)
    return wrapper
for name in ('get_k_only', 'get_jk'):
    if hasattr(sgx_jk, name):
        setattr(sgx_jk, name, recording(getattr(sgx_jk, name)))

for spin in (0, 1):
    mol = gto.M(atom='C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588', charge=spin, spin=spin,
                basis='def2-svp', verbose=0)
    mf = sgx.sgx_fit((dft.UKS if spin else dft.RKS)(mol, xc='b3lyp'))
    mf.with_df.dfj = True
    mf.run(conv_tol=1e-9)
    for method in ('TDA', 'TDDFT'):
        seen.clear()
        td = getattr(mf, method)()
        td.nstates = 5
        try:
            td.kernel()
            res = f'converged {all(td.converged)}, e (eV) {numpy.round(td.e * 27.211386, 4)}'
        except AssertionError as err:
            frame = traceback.extract_tb(err.__traceback__)
            res = 'AssertionError: ' + ' <- '.join(f'{f.name}' for f in reversed(frame[-4:]))
        bad = sorted(set((fn, n) for fn, n, c in seen if not c))
        print(f'{"UKS" if spin else "RKS"} {method}: {len(seen)} K calls; not C-contiguous: {bad or "none"}; {res}',
              flush=True)
