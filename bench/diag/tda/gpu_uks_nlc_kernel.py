"""GPU4PySCF UKS TDA/TDDFT: does the response follow exclude_nlc? The excitation energies of wB97M-V with the
default exclude_nlc = True against the same orbitals with the VV10 kernel off by construction (mf.nlc = False
during the TD: the semilocal kernel only) and on (exclude_nlc = False), with the time of each TD; formaldehyde
cation in def2-SVP and def2-TZVPD. On v1.9.0 the default equals "on" (tdscf/uhf.py's gen_response passed no
with_nlc); with the fork's fix it equals "off".

    python bench/diag/tda/gpu_uks_nlc_kernel.py   (node1, after source scripts/node1-gpu-env.sh base|perf)
"""
import time
import numpy as np
import gpu4pyscf
from pyscf import gto
from gpu4pyscf import dft

print('gpu4pyscf from', gpu4pyscf.__file__, flush=True)
HARTREE2MEV = 27211.386245988
for label, atom, charge, spin, basis in [
        ('formaldehyde+', 'C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588', 1, 1, 'def2-svp'),
        ('formaldehyde+', 'C 0 0 0; O 0 0 1.205; H 0 0.943 -0.588; H 0 -0.943 -0.588', 1, 1, 'def2-tzvpd')]:
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis=basis, verbose=0)
    mf = dft.UKS(mol, xc='wb97m-v')
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.conv_tol = 1e-10
    mf.kernel()
    for method in ('TDA', 'TDDFT'):
        res = {}
        for case in ('default', 'kernel_on', 'kernel_off'):
            td = getattr(mf, method)()
            td.nstates = 5
            td.conv_tol = 1e-7
            if case == 'kernel_on':
                td.exclude_nlc = False
            t0 = time.perf_counter()
            if case == 'kernel_off':
                nlc0 = mf.nlc
                mf.nlc = False
                try:
                    td.kernel()
                finally:
                    mf.nlc = nlc0
            else:
                td.kernel()
            res[case] = (np.asarray(td.e), time.perf_counter() - t0)
        e_def = res['default'][0]
        print(f'{label} {basis} {method}: default (exclude_nlc=True) - kernel off (meV) '
              + ' '.join(f'{x:+.4f}' for x in (e_def - res['kernel_off'][0]) * HARTREE2MEV)
              + ' | default - kernel on (meV) '
              + ' '.join(f'{x:+.4f}' for x in (e_def - res['kernel_on'][0]) * HARTREE2MEV)
              + ' | times (s) ' + ' '.join(f'{k} {v[1]:.1f}' for k, v in res.items()), flush=True)
