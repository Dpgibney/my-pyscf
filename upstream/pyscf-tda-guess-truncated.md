Title: [BUG REPORT] The TDA solver truncates the initial guess and can lose the lowest states

---

**Describe the bug**
`tdscf._lr_eig.eigh` keeps at most `space_inc` vectors per iteration, including the initial guess. The guess vectors are ordered by orbital index, not by energy, so the lowest orbital energy gaps can be dropped. Low states are then missed, and the solver reports convergence.

This happens when the guess has more than `max(nstates, min(20, nocc*nvir//2))` vectors, for example after raising `deg_eia_thresh`. `examples/tddft/04-tddft_missing_roots.py` recommends that to find missing roots.

**To Reproduce**
```python
from pyscf import gto

mol = gto.M(atom='O 0 0 0.11779; H 0 0.75545 -0.47116; H 0 -0.75545 -0.47116',
            basis='sto-3g', verbose=0)
mf = mol.RHF().run()
for thresh in (1e-3, 0.3):
    td = mf.TDA().run(nstates=3, deg_eia_thresh=thresh)
    print(thresh, td.e * 27.2114, td.converged)
```

**Expected behavior**
Both runs return the same three states. Output on master (2f552330b):
```
0.001 [13.19978538 15.12438325 16.80531077] [ True  True  True]
0.3 [13.19978538 16.80531077 19.18634512] [ True  True  True]
```

**Version and hardware information**
PySCF master 2f552330b (2.15.0), Linux x86_64
