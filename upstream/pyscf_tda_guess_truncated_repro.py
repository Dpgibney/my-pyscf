from pyscf import gto

mol = gto.M(atom='O 0 0 0.11779; H 0 0.75545 -0.47116; H 0 -0.75545 -0.47116',
            basis='sto-3g', verbose=0)
mf = mol.RHF().run()
for thresh in (1e-3, 0.3):
    td = mf.TDA().run(nstates=3, deg_eia_thresh=thresh)
    print(thresh, td.e * 27.2114, td.converged)
