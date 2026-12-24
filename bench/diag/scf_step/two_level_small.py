'''Small molecules in SMD water under the two-level SCF, by what stops its micro cycles and by how its cheap model
takes the solvent term: the Fock builds of the model, those of the cheap model after its SCF, the cycles of that
SCF, each reference's orbital gradient and what the confirming build found of the predicted energy.

    two_level_small.py [--mols water,acetate,phenolate] [--models rijcosx,exact] [--variants default,...]
                       [--conv-tol 1e-9] [--out DIR]

Variants (joined with +):
    default   the tree's settings
    nofit     the cheap model's solvent term from the exact surface integrals (mf.two_level_solvent_fit = False)
    trust     a model that shares J and K with its cheap model always stops its first micro cycles on the two
              thresholds, the confirming build then resting on the predicted energy (two_level.MICRO_PRED_REL = 0)
    bound     ... never: those micro cycles run to the second-order bound like the others (MICRO_PRED_REL = inf)
    nobound   no micro cycle is asked for the bound (MICRO_E2TOL = None)
    tag       the micro cycles' thresholds of perf-2026-12-23b: a tenth of conv_tol and three tenths of
              conv_tol_grad, no bound (MICRO_ETOL = .1, MICRO_GTOL = .3, MICRO_E2TOL = None)
    plain     no two-level scheme
wB97M-V/def2-TZVPD with the examples' grids, as the SCF of a search's model; run through bench/diag/cpu_audit/prun.sh.
'''
import argparse
import os
import re
import time
from pyscf import gto, dft, df
from pyscf.scf import two_level

MOLS = {
    'water': ('O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', 0, 0),
    'nh2': ('N 0 0 0.1420; H 0 0.8010 -0.4970; H 0 -0.8010 -0.4970', 0, 1),
    'hcn': ('C 0 0 0; N 1.156 0 0; H -1.064 0 0', 0, 0),
    'acetate': ('''C 0.000 0.000 0.000; C 1.540 0.000 0.000; O 2.130 1.110 0.000; O 2.130 -1.110 0.000;
                   H -0.390 1.020 0.000; H -0.390 -0.510 0.890; H -0.390 -0.510 -0.890''', -1, 0),
    'nh4': ('N 0 0 0; H 0.59 0.59 0.59; H -0.59 -0.59 0.59; H -0.59 0.59 -0.59; H 0.59 -0.59 -0.59', 1, 0),
    'phenolate': ('''C 0.000 1.396 0.000; C 1.209 0.698 0.000; C 1.209 -0.698 0.000; C 0.000 -1.396 0.000;
                     C -1.209 -0.698 0.000; C -1.209 0.698 0.000; O 0.000 2.676 0.000; H 2.149 1.240 0.000;
                     H 2.149 -1.240 0.000; H 0.000 -2.480 0.000; H -2.149 -1.240 0.000; H -2.149 1.240 0.000''', -1, 0),
}
SWITCHES = ('MICRO_ETOL', 'MICRO_GTOL', 'MICRO_E2TOL', 'MICRO_PRED_REL')
VARIANTS = {
    'default': {}, 'nofit': {}, 'plain': {},
    'trust': {'MICRO_PRED_REL': 0.},
    'bound': {'MICRO_PRED_REL': float('inf')},
    'nobound': {'MICRO_E2TOL': None},
    'tag': {'MICRO_ETOL': .1, 'MICRO_GTOL': .3, 'MICRO_E2TOL': None},
}

p = argparse.ArgumentParser()
p.add_argument('--mols', default='water,acetate,phenolate')
p.add_argument('--models', default='rijcosx,exact')
p.add_argument('--variants', default='default')
p.add_argument('--conv-tol', type=float, default=1e-9)
p.add_argument('--out', default='.')
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
defaults = {k: getattr(two_level, k) for k in SWITCHES if hasattr(two_level, k)}
print(f'scf.two_level: {defaults}; conv_tol {args.conv_tol:g}', flush=True)

for name in args.mols.split(','):
    atom, charge, spin = MOLS[name]
    for model in args.models.split(','):
        for var in args.variants.split(','):
            f = f'{args.out}/{name}_{model}_{var}_{args.conv_tol:g}.out'
            mol = gto.M(atom=atom, basis='def2-tzvpd', charge=charge, spin=spin, verbose=5, output=f)
            mf = (dft.UKS if spin else dft.RKS)(mol, xc='wb97m-v')
            mf.grids.atom_grid = (99, 590)
            mf.nlcgrids.atom_grid = (50, 194)
            mf.small_rho_cutoff = 1e-7
            if model == 'rijcosx':
                mf = mf.RIJCOSX(auxbasis=df.aug_etb(mol))
                mf.with_df.grids_level_energy = None
            mf = mf.SMD()
            mf.with_solvent.solvent = 'water'
            mf.two_level = True
            mf.conv_tol = args.conv_tol
            for item in var.split('+'):
                for key, value in VARIANTS[item].items():
                    if key in defaults:
                        setattr(two_level, key, value)
                if item == 'nofit' and hasattr(mf, 'two_level_solvent_fit'):
                    mf.two_level_solvent_fit = False
                if item == 'plain':
                    mf.two_level = False
            t = time.perf_counter()
            e = mf.kernel()
            dt = time.perf_counter() - t
            for key, value in defaults.items():
                setattr(two_level, key, value)
            s = open(f).read()
            refs = re.findall(r'^reference (\d+)  E= (\S+)(?:  E - predicted= *(\S+))?  \|g\|= (\S+)'
                              r'  \(2 \|g\|\^2/gap= ([^,)]+)', s, re.M)
            m = re.search(r'two-level SCF: (\d+) Fock builds of the model, (\d+) of the cheap one after its SCF '
                          r'of (\d+) cycles', s)
            builds = ' + '.join(m.groups()) if m else f'{mf.cycles} (plain)'
            print(f'{name:10s} {model:8s} {var:14s} E = {e:.11f}  {dt:6.1f} s  converged {mf.converged}  '
                  f'builds {builds}  '
                  + '; '.join(f'ref {r[0]}: |g| {r[3]}, bound {r[4]}' + (f', E - predicted {r[2]}' if r[2] else '')
                              for r in refs), flush=True)
