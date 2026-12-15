#!/usr/bin/env python
'''
wB97M-V/def2-TZVPD excited states with this workspace's PySCF: the vertical excitation energies and oscillator
strengths at a geometry (TDA, the Tamm-Dancoff approximation of TDDFT), the nuclear gradient of one excited state
there, and the optimization of that state's geometry, with its emission energy at the minimum.

The optimizer, geomeTRIC, is not installed by scripts/cpu_setup.sh (examples/wb97mv_geomopt.py says how). Then, from
any directory:

    source /path/to/my-pyscf/scripts/pyscf-env.sh
    python /path/to/my-pyscf/examples/wb97mv_tda.py

Writes wb97mv_tda.out (the SCF, TDA and gradient output, with the orbital transitions of each state at the start and
at the minimum) and wb97mv_tda_opt.xyz (the minimum) to the current directory, and prints the excitation energies, the
gradient of the state at the start and, at its minimum, its energy and emission energy. Formaldehyde as here takes 2.2
minutes on 6 cores of a laptop, 12 steps of the optimization. Each step solves the SCF, the TDA and the gradient anew:
for caffeine (24 atoms, 614 functions in def2-TZVPD) the TDA of 5 singlets alone takes 20 minutes on those cores.

The state is followed by its number (STATE: 1 is the lowest excited state of its spin), as PySCF's scanners do: the
TDA is solved anew at every step of the optimization and the gradient is that of root STATE. Where two states cross on
the way, the optimization goes on along the other one (a root flip). The script warns when another state lies within
0.1 eV of it at the start or at the minimum; the transitions of each state in wb97mv_tda.out tell whether it kept its
character.

Solvent: PySCF's TDA/TDDFT gradients have no PCM or SMD terms (td.Gradients() raises NotImplementedError), so all of
this is in the gas phase. For solvated vertical excitations alone, add mf = mf.SMD(); mf.with_solvent.solvent = 'water'
after the grids and leave out the gradient and the optimization: td = mf.TDA() then takes the solvent's response with
its optical dielectric constant (non-equilibrium solvation).
'''
import numpy
from pyscf import gto, dft
from pyscf import grad, tdscf  # noqa: F401 (they give dft.RKS its TDA() and the TDA its Gradients())
from pyscf.data import nist
from pyscf.geomopt import geometric_solver

# Formaldehyde at its ground-state minimum at this level (examples/wb97mv_geomopt.py with the basis and grids below), so
# that the excitation energies there are the vertical absorption
mol = gto.M(
    atom='''
    C   0.000000   0.000000   0.003334
    O   0.000000   0.000000   1.201462
    H   0.000000   0.938980  -0.578821
    H   0.000000  -0.938980  -0.578821
    ''',                            # or atom='minimum.xyz'
    basis='def2-tzvpd',             # with diffuse functions (D): excited states reach further out than the ground state
    charge=0,
    spin=0,                         # 2S: 1 for a doublet (unrestricted orbitals and UKS TDA then)
    verbose=4,
    output='wb97mv_tda.out',
)

# The excited state whose gradient is computed and whose geometry is optimized: 1 is the lowest
STATE = 1
# The number of excited states solved for at every geometry: STATE and a few above it, which show how close the next
# one is
NSTATES = 5
# False: full TDDFT (the random-phase approximation) instead of the TDA. Caffeine/def2-TZVPD, 5 singlets, 6 threads:
# 5459 s against 2114 s for the TDA (both from the plain guess).
TDA = True
# Where the optimization starts: the geometry above with each coordinate of each atom moved at random by up to this
# much (Angstrom; the same in every run). An optimization keeps the symmetry of its start, since the gradient at a
# symmetric geometry has that symmetry too, and an excited state's minimum often has less symmetry than the ground
# state's: formaldehyde's n -> pi* singlet is pyramidal (its CO 25 degrees out of the HCH plane), and from the planar
# geometry its optimization ends at the planar saddle point, 0.011 eV above the minimum but with an emission energy
# 0.22 eV higher (3.53 against 3.31 eV). 0: from the geometry above.
START_DISPLACEMENT = 0.05

mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='wb97m-v')
# XC grid and VV10 grid, as in examples/wb97mv_hessian.py. The excitation energies leave VV10's kernel out (PySCF's
# td.exclude_nlc); the gradients have all of VV10's terms.
mf.grids.atom_grid = (99, 590)
mf.nlcgrids.atom_grid = (50, 194)
# The SCF solution from 2-3 of this model's Fock builds (examples/wb97mv_hessian.py)
mf.two_level = True
# The VV10 part of the response in the gradient's Z-vector equations on the coarser grid of level 1. That response is
# most of the Z-vector's cost: caffeine's S1 gradient (def2-SVP, PySCF's default grids, 6 threads) 193 s against 477 s,
# and 2.1e-7 Eh/Bohr off at most; formaldehyde's 8e-8. The excitation energies and the gradient's own terms keep the
# grids above.
mf.set_second_nlcgrids(1)
# Not here: mf.small_rho_cutoff of examples/wb97mv_ts.py, which was measured on ground states only (the transition
# density of a diffuse state reaches where the ground state's density is small); RIJCOSX and density fitting, with
# which PySCF has no TDA/TDDFT gradients.

mf.kernel()

td = mf.TDA() if TDA else mf.TDDFT()
td.nstates = NSTATES
# The Davidson solver starts from the excitations of a cheap model of the SCF (RI-J and seminumerical K, coarser
# grids), solved to 1e-4: caffeine/def2-TZVPD, 5 singlets, 1190 s against 2114 s (6 threads), the same energies to
# 1e-8 eV. It then converges to td.conv_tol = 1e-5 (the residual). Formaldehyde's S1 gradient came within 4e-8 Eh/Bohr
# of that at conv_tol 1e-8 from the plain guess, and within 8e-7 from this guess.
td.two_level = True
td.kernel()
td.analyze()                        # the orbital transitions of each state, in wb97mv_tda.out
osc = td.oscillator_strength()

tdg = td.Gradients()
# The derivatives of the grid points and weights, which PySCF leaves out by default: up to 6.4e-5 Eh/Bohr in caffeine's
# S1 gradient (def2-SVP, PySCF's default grids; 23 s of its 489 s on 6 threads) and 3.3e-4 in the first state of the
# water cation. With them the gradient is that of the energy the optimization minimizes.
tdg.grid_response = True
gradient = tdg.kernel(state=STATE)  # Eh/Bohr, one row per atom

# The optimization (geomeTRIC's default thresholds, shown so that they can be edited)
conv_params = {
    'convergence_energy': 1e-6,     # Eh
    'convergence_grms': 3e-4,       # Eh/Bohr
    'convergence_gmax': 4.5e-4,     # Eh/Bohr
    'convergence_drms': 1.2e-3,     # Angstrom
    'convergence_dmax': 1.8e-3,     # Angstrom
}
rng = numpy.random.default_rng(1)
coords = mol.atom_coords(unit='Angstrom') + rng.uniform(-START_DISPLACEMENT, START_DISPLACEMENT, (mol.natm, 3))
mol_start = mol.set_geom_(coords, unit='Angstrom', inplace=False)
# The scanner solves the SCF, the TDA and the gradient at each geometry; each SCF starts from the density of the one
# before it, the first from that of the SCF above
g_scanner = tdg.as_scanner(state=STATE)
g_scanner.reset(mol_start)
conv, mol_min = geometric_solver.kernel(g_scanner, maxsteps=100, **conv_params)
mol_min.tofile('wb97mv_tda_opt.xyz')

# At the minimum: the scanner's TDA is that of the optimization's last geometry, mol_min
td_min = g_scanner.base
td_min.analyze()
osc_min = td_min.oscillator_strength()


def wavelength(e):
    '''The wavelength (nm) of a photon of energy e (Eh)'''
    return 1e9 * nist.PLANCK * nist.LIGHT_SPEED_SI / (e * nist.HARTREE2J)


def print_excitations(td, osc):
    for i, (e, f) in enumerate(zip(td.e, osc)):
        note = '' if td.converged[i] else '  (not converged)'
        print('  %2d %9.4f eV %8.1f nm  f = %.4f%s' % (i + 1, e * nist.HARTREE2EV, wavelength(e), f, note))


def warn_if_close(td, where):
    '''A warning if another state lies within 0.1 eV of state STATE'''
    close = [i + 1 for i, e in enumerate(td.e)
             if i != STATE - 1 and abs(e - td.e[STATE - 1]) * nist.HARTREE2EV < 0.1]
    if close:
        print('  warning: state(s) %s within 0.1 eV of state %d %s: the states may have changed order on the way '
              '(compare their transitions in wb97mv_tda.out)' % (', '.join(map(str, close)), STATE, where))


e_abs, e_em = td.e[STATE - 1], td_min.e[STATE - 1]
at = 'at its minimum' if conv else 'at the last geometry of the optimization, which did not converge'
print('vertical excitations at the geometry above:')
print_excitations(td, osc)
warn_if_close(td, 'there')
print('state %d: largest gradient component there %.2e Eh/Bohr' % (STATE, abs(gradient).max()))
print('optimization of state %d converged: %s' % (STATE, conv))
print('vertical excitations %s:' % at)
print_excitations(td_min, osc_min)
warn_if_close(td_min, at)
print('state %d %s: E = %.10f Eh; emission (vertical) %.4f eV, %.1f nm, f = %.4f' % (
    STATE, at, td_min.e_tot[STATE - 1], e_em * nist.HARTREE2EV, wavelength(e_em), osc_min[STATE - 1]))
print('  absorption - emission: %.4f eV' % ((e_abs - e_em) * nist.HARTREE2EV))
print('  E(state %d there) - E(ground state at the geometry above): %.4f eV, the adiabatic excitation energy if these '
      'are the two minima (no zero-point energies)' % (STATE, (td_min.e_tot[STATE - 1] - mf.e_tot) * nist.HARTREE2EV))
