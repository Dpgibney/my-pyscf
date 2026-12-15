"""GPU4PySCF: TDA gradients with the VV10 part of the Z-vector's response on coarser grids
(td_grad.cphf_nlcgrids_level, as the Hessians' CPHF; the excitation energies leave VV10 out, exclude_nlc): the
reference (on mf.nlcgrids) and the levels given, from one SCF and TDA, in one process; per level the gradient's
time, the VV10 response grid, and the difference from the reference (max and rms over the atoms, Eh/Bohr).

    python bench/diag/tda/gpu_td_zvector_grids.py [--nlcgrids 50,194] [--levels 2,1,0] [--uks] [--save PREFIX]
                                                  (node1, after source scripts/node1-gpu-env.sh perf)

Caffeine wB97M-V/def2-SVP (--uks: its cation), the SCF at conv_tol 1e-10, the TDA (3 states), the gradient of
state 1 without grid_response, the Z-vector's cycles up to 100. The reference first unless --levels names it (ref)
elsewhere, e.g. --levels 1,ref; the differences from it are then printed at the end. Each gradient builds its own
ground-state VV10 data (the lists kept by grad_elec and by the response), so the order should not matter.
"""
import argparse
import os
import sys
import time
import numpy as np
import cupy as cp
from pyscf import gto
from gpu4pyscf import dft
from gpu4pyscf.grad import tdrks

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from molecules import CAFFEINE  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--nlcgrids', default=None)
p.add_argument('--levels', default='2,1,0')
p.add_argument('--uks', action='store_true')
p.add_argument('--save', default=None)
args = p.parse_args()

mol = gto.M(atom=CAFFEINE, basis='def2-svp', verbose=0, charge=1 if args.uks else 0, spin=1 if args.uks else 0)
mf = (dft.UKS if args.uks else dft.RKS)(mol, xc='wb97m-v')
mf.conv_tol = 1e-10
if args.nlcgrids:
    mf.nlcgrids.atom_grid = tuple(int(n) for n in args.nlcgrids.split(','))
t0 = time.perf_counter()
mf.kernel()
print(f'caffeine{" cation (UKS)" if args.uks else ""} wB97M-V/def2-SVP: grids {mf.grids.weights.size}, nlcgrids '
      f'{mf.nlcgrids.weights.size}; SCF {time.perf_counter() - t0:.0f} s, E {mf.e_tot:.10f}', flush=True)
td = mf.TDA()
td.nstates = 3
t0 = time.perf_counter()
td.kernel()
print(f'TDA {time.perf_counter() - t0:.0f} s, excitation energies (eV) '
      + ' '.join(f'{float(e) * 27.211386:.6f}' for e in td.e), flush=True)

sizes = {}
zv = tdrks._zvector_response_scf


def zv_logged(td_grad, mf):
    out = zv(td_grad, mf)
    sizes['grid'] = out.nlcgrids
    return out


tdrks._zvector_response_scf = zv_logged
grads = {}
order = [None if x == 'ref' else int(x) for x in args.levels.split(',')]
if None not in order:
    order = [None] + order
late = []
for level in order:
    g = td.nuc_grad_method()
    g.cphf_max_cycle = 100
    g.cphf_nlcgrids_level = level
    cp.cuda.get_current_stream().synchronize()
    t0 = time.perf_counter()
    de = g.kernel(state=1)
    de = grads[level] = np.asarray(de.get() if hasattr(de, 'get') else de)
    cp.cuda.get_current_stream().synchronize()
    tg = time.perf_counter() - t0
    label = 'ref' if level is None else f'level {level}'
    line = f'{label:8s} gradient {tg:6.1f} s; VV10 response grid {sizes["grid"].weights.size} points'
    if level is None:
        line += f'; largest element {abs(de).max():.4f}, rms {np.sqrt((de**2).mean()):.4f} Eh/Bohr'
    elif None in grads:
        d = de - grads[None]
        line += f'; difference from ref max {abs(d).max():.2e}, rms {np.sqrt((d**2).mean()):.2e} Eh/Bohr'
    else:
        late.append(level)
    print(line, flush=True)
    if args.save:
        np.save(f'{args.save}_{label.replace(" ", "")}.npy', de)
for level in late:
    d = grads[level] - grads[None]
    print(f'level {level:<2d} difference from ref max {abs(d).max():.2e}, rms {np.sqrt((d**2).mean()):.2e} Eh/Bohr')
tdrks._zvector_response_scf = zv
