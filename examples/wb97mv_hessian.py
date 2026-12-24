#!/usr/bin/env python
'''
wB97M-V/def2-TZVPD energy, gradient and harmonic frequencies with this workspace's PySCF, with the
settings measured in NOTES.md ("wB97M-V/def2-TZVPD: the review and what came of it").

    source /path/to/my-pyscf/scripts/pyscf-env.sh
    python /path/to/my-pyscf/examples/wb97mv_hessian.py

Writes wb97mv_hessian.out (the SCF, gradient and Hessian output) to the current directory and prints the
frequencies.
'''
from pyscf import gto, dft, grad, hessian  # grad, hessian: give dft.RKS its Gradients() and Hessian()
from pyscf.hessian import thermo

mol = gto.M(
    atom='''
    O  0.000  0.000  0.118
    H  0.000  0.757 -0.471
    H  0.000 -0.757 -0.471
    ''',                            # or atom='geometry.xyz'; frequencies need an optimized geometry
    basis='def2-tzvpd',
    charge=0,
    spin=0,
    verbose=4,                      # 4: with progress lines of the Hessian's steps that take over 30 s
    output='wb97mv_hessian.out',
)

mf = dft.RKS(mol, xc='wb97m-v')     # exact J and K; dft.UKS for open shells (same options below)

# XC grid. With the grid response (hobj.grid_response below), 99 radial points on P, S and Cl give the frequencies
# of 150 and 250 within 0.08 cm^-1 (H2PO4-, H2S, CH3Cl). Without it they were up to 4 cm^-1 off, and those elements
# needed {'default': (99, 590), 'P': (150, 590), 'S': (150, 590), 'Cl': (150, 590)}.
mf.grids.atom_grid = (99, 590)
# VV10 grid of the energy, the gradient and the Hessian's VV10 derivative terms
mf.nlcgrids.atom_grid = (50, 194)

# Solvent: after the grids are set. The solvent terms of the gradient and the Hessian are analytical
# (SMD's CDS term by finite differences of its gradient, which costs nothing).
# mf = mf.SMD(); mf.with_solvent.solvent = 'water'

# The SCF solution from 2-3 of this model's Fock builds instead of 10-15: the iterations run on the Fock
# matrix of a cheap model (RI-J in an even-tempered fitting basis, seminumerical K, coarser grids) plus the
# difference of the two at a reference density. The energy and orbitals are this model's own, to conv_tol.
mf.two_level = True

# Grids of the CPHF response only (the energy, the gradient and the Hessian's derivative terms keep the
# grids above). Largest change of a harmonic frequency on a water dimer, H2PO4-, glycine and caffeine:
# XC kernel on level 2: 0.02 cm^-1; VV10 kernel on level 1: 0.01 cm^-1 (level 0: 0.07 cm^-1, and 0.2 cm^-1
# on a soft mode of H2PO4- in SMD; it saves 7% of caffeine's Hessian).
mf.set_second_grids(2)
mf.set_second_nlcgrids(1)

mf.kernel()
gradient = mf.Gradients().kernel()  # Eh/Bohr, one row per atom

hobj = mf.Hessian()
# The grid response: the derivatives of the grid points and Becke weights, which PySCF leaves out by default.
# Without it, at (99,590): HCl's Cl force constant 8% too stiff, CH3Cl's C-Cl stretch 3.7 cm^-1 high, an SN2
# saddle point's soft modes up to 41 cm^-1 off; water, methanol, H2S, PH3 0.3 cm^-1 or less. About +17% of the
# Hessian (paracetamol/def2-SVP).
hobj.grid_response = True
# The J/K terms at fixed orbitals (the second derivatives of the J and K energies and the J/K of the Fock matrix
# derivatives) from seminumerical exchange on SGX's grid of level 2 (hobj.sgx_deriv_level) and RI-J, in place of
# the exact derivative integrals. The SCF and its orbitals stay exact. 'aug_etb' is this build's even-tempered
# fitting basis for these terms (df.hessian.rij.aug_etb_deriv(mol): df.aug_etb's with the functions that the
# derivative of the density takes; df.aug_etb(mol) itself costs up to 1.2 cm^-1, a small J-fitting basis such as
# def2-universal-jfit 1 to 5). In SMD water with the two response options below (8 cores): caffeine's Hessian
# 2213 -> 1209 s and a 16-atom radical's 769 -> 558 s, their frequencies within 0.10 and 0.11 cm^-1 of those with
# the exact terms; two saddle points of 9 and 11 atoms within 0.15 and 0.11 cm^-1 (their imaginary modes 0.09
# cm^-1), with no time saved at that size; a 57-atom doublet in def2-TZVP within 0.10 cm^-1 (0.02 in its modes
# below 100 cm^-1). Level 1 is too coarse (3 cm^-1). For RKS and UKS with exact J and K in
# the SCF; without these two lines the integrals are exact. (Since perf-2026-12-23, whose XC terms and CPHF are
# faster, the two Hessians with these lines take 991 and 424 s, and since perf-2026-12-23b 9 to 12% less.)
hobj.sgx_deriv = True
hobj.sgx_deriv_auxbasis = 'aug_etb'
# The CPHF equations are solved until their true residuals are below hobj.cphf_residual_tol = 1e-4, the
# default of this build (1e-8 in the Hessian). PySCF's own Krylov solver stops short of that for DFT, by up
# to 1 cm^-1 for open shells; hobj.cphf_residual_tol = None brings it back.
# With a VV10 functional their cycles of trial vectors take the VV10 response on grids of level 0, and the
# solution takes it once on the response's own grids (hobj.cphf_two_level, on by default in this build; False
# for the plain solver): the same equations to the same tolerance, the Hessian within 5e-8 Eh/Bohr^2, and about
# 15% less of the CPHF's time.
# The XC-kernel response of the trial vectors runs its matrix products in single precision
# (hobj.cphf_xc_single, on by default in this build; False for double precision): the same cycles, the Hessian
# within 2e-9 Eh/Bohr^2, and another 18% less of the CPHF's time.
# For larger molecules: seminumerical K (and direct J) in the CPHF response only, 0.03 cm^-1 on grid
# level 1; with def2-TZVPD level 0 costs up to 1 cm^-1. The SCF stays exact.
# hobj.sgx_response = True
# RI-J instead of direct J in the response: 0.1 cm^-1 more. Direct J is a third of the response of a 57-atom
# molecule with 1200 functions (16 of 46 min for each evaluation of its 171 perturbations; RI-J 1.5 min).
# hobj.sgx_response_auxbasis = 'aug_etb'
h = hobj.kernel()                   # Eh/Bohr^2, [natm,natm,3,3]

freq = thermo.harmonic_analysis(mol, h, imaginary_freq=False)['freq_wavenumber']
print('E = %.10f Eh' % mf.e_tot)
print('largest gradient component %.2e Eh/Bohr' % abs(gradient).max())
print('harmonic frequencies (cm^-1):', ' '.join('%.1f' % f for f in freq))
