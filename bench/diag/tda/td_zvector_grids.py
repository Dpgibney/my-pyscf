"""TDA gradients with the Z-vector's response on smaller grids: the VV10 part on mf.second_nlcgrids
(KohnShamDFT.set_second_nlcgrids), the semilocal part on mf.second_grids, both set after the TDA (whose kernel
leaves VV10 out, exclude_nlc), so that the excitation energies and the gradient's fixed-grid terms
(_contract_xc_kernel on mf.grids, _vv10_terms on mf.nlcgrids) stay as they are and only the Z-vector's response
calls (gen_response: its Krylov cycles and the response of the solution) move. The reference (both on the full
grids) and the variants in one process, from one SCF and TDA; per variant the gradient's time, its response calls
and their time, the f_t calls (the VV10 response) and their time, and the gradient's difference from the
reference (max and rms over the atoms, Eh/Bohr).

    bench/diag/wb97mv/run.sh 6 12000 bench/diag/tda/td_zvector_grids.py [--nlcgrids 50,194] [--uks]
        [--variants nlc2,nlc1,nlc0,nlcsg1,xc1,xc1+nlc1] [--mol caffeine|water] [--save PREFIX]

Caffeine (or water) wB97M-V/def2-SVP, the SCF at conv_tol 1e-10, the TDA (3 states), the gradient of state 1
without grid_response, the Z-vector's cycles up to 100. Variants: nlcN (the VV10 response on a level N grid),
nlcsg1 (on the SG-1 grid), xcN (the semilocal response on a level N grid), joined with +; ref (the full grids)
first unless the list has it elsewhere, and a variant may come again (to see what a gradient leaves to the next in
the process; the differences from ref are then printed at the end). Per gradient also the builds of the ground-state
VV10 data (_VV10HessData: its pair sums on a grid, kept on the grids object for the next call of the same density);
each gradient starts without those of the gradient before (mf.nlcgrids._vv10_hess_data cleared), as a gradient of
its own or one at a new geometry would, so that every variant pays for the data it needs.
--uks: the cation (UKS). --save PREFIX: the gradients in PREFIX_<variant>.npy.
"""
import argparse
import os
import sys
import time
import numpy as np
from pyscf import gto, dft, lib
from pyscf.hessian import rks as rks_hess

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from molecules import CAFFEINE  # noqa: E402

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
p = argparse.ArgumentParser()
p.add_argument('--nlcgrids', default=None)
p.add_argument('--uks', action='store_true')
p.add_argument('--mol', default='caffeine')
p.add_argument('--variants', default='nlc2,nlc1,nlc0,nlcsg1,xc1,xc1+nlc1')
p.add_argument('--save', default=None)
args = p.parse_args()

mol = gto.M(atom=CAFFEINE if args.mol == 'caffeine' else WATER, basis='def2-svp', verbose=0,
            charge=1 if args.uks else 0, spin=1 if args.uks else 0)
mf = (dft.UKS if args.uks else dft.RKS)(mol, xc='wb97m-v')
mf.conv_tol = 1e-10
if args.nlcgrids:
    mf.nlcgrids.atom_grid = tuple(int(n) for n in args.nlcgrids.split(','))
t0 = time.perf_counter()
mf.kernel()
print(f'{args.mol}{" cation (UKS)" if args.uks else ""} wB97M-V/def2-SVP, threads {lib.num_threads()}: grids '
      f'{mf.grids.weights.size}, nlcgrids {mf.nlcgrids.weights.size}; SCF {time.perf_counter() - t0:.0f} s, '
      f'E {mf.e_tot:.10f}', flush=True)
td = mf.TDA()
td.nstates = 3
t0 = time.perf_counter()
td.kernel()
print(f'TDA {time.perf_counter() - t0:.0f} s, excitation energies (eV) '
      + ' '.join(f'{e * 27.211386:.6f}' for e in td.e), flush=True)

F_T = []
RESP = []
BUILDS = []
f_t = rks_hess._VV10HessData.f_t
vv_init = rks_hess._VV10HessData.__init__


def vv_init_timed(vv, *a, **k):
    t0 = time.perf_counter()
    vv_init(vv, *a, **k)
    BUILDS.append((vv.ngrids, time.perf_counter() - t0))


def f_t_timed(vv, rho_t, gamma_t):
    t0 = time.perf_counter()
    out = f_t(vv, rho_t, gamma_t)
    F_T.append((vv.ngrids, time.perf_counter() - t0))
    return out


rks_hess._VV10HessData.f_t = f_t_timed
rks_hess._VV10HessData.__init__ = vv_init_timed
gen_response = type(mf).gen_response


def gen_response_timed(self, *a, **k):
    vresp = gen_response(self, *a, **k)

    def timed(dm):
        t0 = time.perf_counter()
        v = vresp(dm)
        RESP.append(time.perf_counter() - t0)
        return v
    return timed


mf.gen_response = gen_response_timed.__get__(mf)


def set_grids(variant):
    mf.second_grids = None
    mf.second_nlcgrids = None
    for part in variant.split('+'):
        if part == 'ref':
            continue
        if part.startswith('nlc'):
            mf.set_second_nlcgrids('sg1' if part == 'nlcsg1' else int(part[3:]))
            mf.second_nlcgrids.build(with_non0tab=True)
        elif part.startswith('xc'):
            mf.set_second_grids(int(part[2:]))
            mf.second_grids.build(with_non0tab=True)
        else:
            raise ValueError(part)


grads = {}
variants = args.variants.split(',')
if 'ref' not in variants:
    variants = ['ref'] + variants
late = []
for k, variant in enumerate(variants):
    key = variant if variant not in variants[:k] else f'{variant}#{variants[:k].count(variant) + 1}'
    set_grids(variant)
    F_T.clear()
    RESP.clear()
    BUILDS.clear()
    mf.nlcgrids._vv10_hess_data = None
    g = td.Gradients()
    g.cphf_max_cycle = 100
    t0 = time.perf_counter()
    de = grads[key] = g.kernel(state=1)
    tg = time.perf_counter() - t0
    sizes = []
    if mf.second_nlcgrids is not None:
        sizes.append(f'VV10 response grid {mf.second_nlcgrids.weights.size} points'
                     + (f', {F_T[0][0]} kept' if F_T else ''))
    if mf.second_grids is not None:
        sizes.append(f'semilocal response grid {mf.second_grids.weights.size} points')
    sizes.append(f'{len(BUILDS)} VV10 data builds, '
                 + ', '.join(f'{n} points {t:.1f} s' for n, t in BUILDS) if BUILDS else 'no VV10 data builds')
    line = (f'{key:10s} gradient {tg:6.1f} s; {len(RESP)} response calls, {sum(RESP):6.1f} s; '
            f'{len(F_T)} f_t calls, {sum(t for n, t in F_T):6.1f} s')
    if key == 'ref':
        line += f'; largest element {abs(de).max():.4f}, rms {np.sqrt((de**2).mean()):.4f} Eh/Bohr'
    elif 'ref' in grads:
        d = de - grads['ref']
        line += (f'; difference from ref max {abs(d).max():.2e}, rms {np.sqrt((d**2).mean()):.2e} Eh/Bohr')
    else:
        late.append(key)
    print(line + '\n           ' + '; '.join(sizes), flush=True)
    if args.save:
        np.save(f'{args.save}_{key}.npy', de)
for key in late:
    d = grads[key] - grads['ref']
    print(f'{key:10s} difference from ref max {abs(d).max():.2e}, rms {np.sqrt((d**2).mean()):.2e} Eh/Bohr')
set_grids('ref')
rks_hess._VV10HessData.f_t = f_t
rks_hess._VV10HessData.__init__ = vv_init
