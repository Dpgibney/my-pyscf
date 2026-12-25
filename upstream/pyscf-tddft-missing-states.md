# Draft issue for pyscf/pyscf (edit before posting; the text below the line is the body)

Title: [BUG REPORT] TDA/TDDFT misses the lowest excited states when few states are requested

---

**Describe the bug**
TDA and TDDFT can skip low excited states and still report convergence. For formamide (HF/6-31G), `nstates=1` returns 9.11 eV. The lowest singlet is at 6.18 eV.

The initial guess contains only the `nstates` lowest orbital energy gaps (plus degenerate ones). The trial vectors stay in the irreps of the guess, so a state of any other irrep is never found. In formamide the lowest gap is pi->pi*, and the lowest state is n->pi*.

**To Reproduce**
```python
import numpy as np
from pyscf import gto

mol = gto.M(atom='''C -0.158  0.388 0; O -1.198 -0.247 0; N 1.076 -0.170 0
                    H -0.150  1.486 0; H  1.180 -1.170 0; H 1.900  0.400 0''',
            basis='6-31g', verbose=0)
mf = mol.RHF().run()

a, b = mf.TDA().get_ab()
nov = a.shape[0] * a.shape[1]
print('full A matrix ', np.linalg.eigvalsh(a.reshape(nov, nov))[:3] * 27.2114)

for nstates in (1, 3, 6):
    td = mf.TDA().run(nstates=nstates)
    print('nstates =', nstates, '  ', td.e[:3] * 27.2114, 'converged:', td.converged[:3])
```

**Expected behavior**
`nstates=1` returns the lowest eigenvalue of A. Output on master (2f552330b):
```
full A matrix  [6.18328021 9.10910214 9.51925173]
nstates = 1    [9.10910214] converged: [ True]
nstates = 3    [6.18328021 9.10910214 9.51925173] converged: [ True  True  True]
nstates = 6    [6.18328021 9.10910214 9.51925173] converged: [ True  True  True]
```

**Version and hardware information**
PySCF master 2f552330b (2.15.0), Linux x86_64

**Additional context**
- I compared TDA with the full A matrix for 12 small planar molecules (STO-3G and 6-31G, HF and B3LYP, 48 cases). States were missed in 14 cases for `nstates=1`, 10 for `nstates=3` (the default) and 7 for `nstates=5`. All were reported as converged.
- The k-point classes behave the same way. For diamond with a 2x2x1 mesh, KTDA with `nstates=1` gives 12.31 eV instead of 11.94 eV. `DiamondPBE0.test_tdhf` in `pbc/tdscf/test/test_uks.py` has a comment that `nstates=6` is needed to get the lowest state.
- Adding 4 gaps to the guess (`nstates + 4`) leaves 2 misses in 384 runs instead of 68. It costs about 3% more A.x products overall, and about twice as many for `nstates=1`.
