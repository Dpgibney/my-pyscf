#!/usr/bin/env python
'''The translational sum rule of stored Hessians: max over A of |sum_B H[A,B]|, which is zero for an exact
analytical Hessian (to its solver tolerance) and measures what a term on a grid without its grid response
leaves, as the seminumerical exchange of Hessian.sgx_deriv does.

    python bench/diag/cpu_audit/hess_sum_rule.py HESSIAN.npy [...]

Each file is [natm,natm,3,3] (Hessian.kernel) or [3 natm, 3 natm]. Needs no calculation.'''
import sys
import numpy

for p in sys.argv[1:]:
    h = numpy.load(p)
    n = h.shape[0]
    if h.ndim == 4:
        h2 = h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        natm = n
    else:
        h2 = h
        natm = n // 3
    h4 = h2.reshape(natm, 3, natm, 3)
    print(f'{p}: {natm} atoms, max |H| {abs(h2).max():.3f}, max |H - H^T| {abs(h2 - h2.T).max():.1e}, '
          f'max |sum_B H[A,B]| {abs(h4.sum(axis=2)).max():.2e} Eh/Bohr^2')
