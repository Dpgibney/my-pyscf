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
