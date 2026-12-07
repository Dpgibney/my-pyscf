"""The contracted second derivatives of the grid weights, sum_g d2w_g/dAdB values[g], in extended precision (numpy's
longdouble, 80 bits on x86) for the grids that weights_dump.py saved on a GPU: the formula of gpu4pyscf's
hessian/weight_deriv2.py in numpy, with every atom an owner of every grid point and no cutoff, for Becke's and
Stratmann's switch functions with and without the radii table. No GPU and no PySCF needed.

The switch function s = (1 - g)/2 of a pair of atoms is small where an atom is about to lose a grid point, and the
derivatives divide by it. Formed from g ("from g") it keeps few digits there in double precision; formed as a
product ("as a product": Becke 1 - f(x) = u^2 (3 - u)/2 with u = 1 - x, three times; Stratmann 1 - g =
(1 - x)^4 (16 + 29 x + 20 x^2 + 5 x^3)/16) it keeps them. In extended precision the two agree to 1e-15.

Prints, for each of the four partitions, the largest element and the largest difference from the reference (extended
precision, as a product) of: the same formula in double precision both ways, weight_deriv2 on the GPU, and the
kernel over the triples of atoms on the GPU (contract_d2weight_dAdB_by_array).

usage: weights_reference.py DUMP.npz"""
import sys
import numpy as np

def switch(nu, scheme, dtype, as_product):
    '''s, 1 - s and dg/dnu, d2g/dnu2 of s = (1 - g)/2'''
    if scheme == 'becke':
        f1 = (3 - nu * nu) * nu / 2
        f2 = (3 - f1 * f1) * f1 / 2
        g = (3 - f2 * f2) * f2 / 2
        d1 = dtype(3) / 2 * (1 - nu * nu)
        d2 = dtype(3) / 2 * (1 - f1 * f1)
        d3 = dtype(3) / 2 * (1 - f2 * f2)
        g1 = d3 * d2 * d1
        g2 = -3 * f2 * (d2 * d1)**2 + d3 * (-3 * f1 * d1 * d1 - 3 * nu * d2)
        if as_product:
            u = 1 - nu
            v = 1 + nu
            for _ in range(3):
                u = u * u * (3 - u) / 2
                v = v * v * (3 - v) / 2
            return u / 2, v / 2, g1, g2
        return (1 - g) / 2, (1 + g) / 2, g1, g2
    a = dtype('0.64')
    x = nu / a
    x2 = x * x
    g = x * (35 + x2 * (-35 + x2 * (21 - 5 * x2))) / 16
    g1 = dtype(35) / 16 / a * (1 - x2 * (3 - x2 * (3 - x2)))
    g2 = dtype(105) / 8 / (a * a) * x * (-1 + x2 * (2 - x2))
    lo, hi = nu <= -a, nu >= a
    g = np.where(lo, dtype(-1), np.where(hi, dtype(1), g))
    g1 = np.where(lo | hi, dtype(0), g1)
    g2 = np.where(lo | hi, dtype(0), g2)
    if as_product:
        um = np.clip(1 - x, 0, 2)
        up = np.clip(1 + x, 0, 2)
        xc = np.clip(x, -1, 1)
        return (um**4 * (16 + xc * (29 + xc * (20 + 5 * xc))) / 32,
                up**4 * (16 - xc * (29 - xc * (20 - 5 * xc))) / 32, g1, g2)
    return (1 - g) / 2, (1 + g) / 2, g1, g2

def contract_d2w(atm_coords, a_factor, coords, qweights, atm_idx, values, scheme, dtype=np.longdouble,
                 as_product=True):
    '''sum_g d2w_g/dAdB values[g] as [natm,natm,3,3]:
    d2w/dAdB = w sum_C (delta_CG - p_C) (a'_C a'_C^T + d2L_C), a'_C = dL_C - sum_C' p_C' dL_C', L_C = log P_C,
    derivatives at a fixed grid point with respect to the atoms other than its own atom G, those with respect to G
    from translational invariance'''
    atm_coords = atm_coords.astype(dtype)
    coords = coords.astype(dtype)
    qweights = qweights.astype(dtype)
    values = values.astype(dtype)
    natm = len(atm_coords)
    ng = len(coords)
    dR = atm_coords[:, None, :] - atm_coords[None, :, :]
    R = np.sqrt((dR * dR).sum(axis=2))
    np.fill_diagonal(R, 1)
    inv_R = 1 / R
    np.fill_diagonal(inv_R, 0)
    d = atm_coords[None, :, :] - coords[:, None, :]
    rA = np.sqrt((d * d).sum(axis=2))
    uA = d / rA[:, :, None]

    def pair(i, j):
        mu = (rA[:, i] - rA[:, j]) * inv_R[i, j]
        a = dtype(0) if a_factor is None else dtype(a_factor[i, j])
        nu = mu + a * (1 - mu * mu)
        nu1 = 1 - 2 * a * mu
        sm, sp, g1, g2 = switch(nu, scheme, dtype, as_product)
        return mu, sm, sp, -g1 * nu1 / 2, -(g2 * nu1 * nu1 + g1 * (-2 * a)) / 2

    P = np.ones((ng, natm), dtype=dtype)
    for i in range(natm):
        for j in range(i):
            mu, sm, sp, s1, s2 = pair(i, j)
            P[:, i] *= sm
            P[:, j] *= sp
    Z = P.sum(axis=1)
    ok = atm_idx >= 0
    Gs = np.where(ok, atm_idx, 0)
    ar = np.arange(ng)
    p = P / Z[:, None]
    fac = np.where(ok, qweights * p[ar, Gs] * values, dtype(0))
    active = P > 0
    rows = np.zeros((ng, natm, natm, 3), dtype=dtype)
    c = fac[:, None] * ((np.arange(natm)[None, :] == Gs[:, None]) - p)
    sparse = np.zeros((natm, 3, natm, 3), dtype=dtype)
    eye = np.eye(3, dtype=dtype)
    zero = dtype(0)
    for i in range(natm):
        for j in range(i):
            mu, sm, sp, s1, s2 = pair(i, j)
            with np.errstate(divide='ignore', invalid='ignore'):
                l1i = np.where(sm > 0, s1 / sm, zero)
                l2i = np.where(sm > 0, s2 / sm, zero) - l1i * l1i
                l1j = np.where(sp > 0, -s1 / sp, zero)
                l2j = np.where(sp > 0, -s2 / sp, zero) - l1j * l1j
            l1i = np.where(active[:, i], l1i, zero)
            l2i = np.where(active[:, i], l2i, zero)
            l1j = np.where(active[:, j], l1j, zero)
            l2j = np.where(active[:, j], l2j, zero)
            e = dR[i, j] * inv_R[i, j]
            mi = (uA[:, i] - mu[:, None] * e) * inv_R[i, j]
            mj = (-uA[:, j] + mu[:, None] * e) * inv_R[i, j]
            rows[:, i, i] += l1i[:, None] * mi
            rows[:, i, j] += l1i[:, None] * mj
            rows[:, j, i] += l1j[:, None] * mi
            rows[:, j, j] += l1j[:, None] * mj
            c1 = c[:, i] * l1i + c[:, j] * l1j
            c2 = c[:, i] * l2i + c[:, j] * l2j
            R_1 = inv_R[i, j]
            R_2 = R_1 * R_1
            ui, uj = uA[:, i], uA[:, j]
            common = mu[:, None, None] * (3 * e[:, None] * e[None, :] - eye) * R_2
            uie = ui[:, :, None] * e[None, None, :]
            uje = uj[:, :, None] * e[None, None, :]
            Mii = ((eye - ui[:, :, None] * ui[:, None, :]) * (R_1 / rA[:, i])[:, None, None]
                   - (uie + uie.transpose(0, 2, 1)) * R_2 + common)
            Mjj = (-(eye - uj[:, :, None] * uj[:, None, :]) * (R_1 / rA[:, j])[:, None, None]
                   - (uje + uje.transpose(0, 2, 1)) * R_2 + common)
            Mij = (uie + uje.transpose(0, 2, 1)) * R_2 - common
            bii = c2[:, None, None] * mi[:, :, None] * mi[:, None, :] + c1[:, None, None] * Mii
            bjj = c2[:, None, None] * mj[:, :, None] * mj[:, None, :] + c1[:, None, None] * Mjj
            bij = c2[:, None, None] * mi[:, :, None] * mj[:, None, :] + c1[:, None, None] * Mij
            bii = bii * (Gs != i)[:, None, None]
            bjj = bjj * (Gs != j)[:, None, None]
            bij = bij * ((Gs != i) & (Gs != j))[:, None, None]
            for g_atom in np.unique(Gs[ok]):
                m = (Gs == g_atom) & ok
                blk = np.zeros((natm, 3, natm, 3), dtype=dtype)
                blk[i, :, i] = bii[m].sum(axis=0)
                blk[j, :, j] = bjj[m].sum(axis=0)
                blk[i, :, j] = bij[m].sum(axis=0)
                blk[j, :, i] = blk[i, :, j].T
                blk[g_atom, :, :, :] -= blk.sum(axis=0)
                blk[:, :, g_atom, :] -= blk.sum(axis=2)
                sparse += blk
    rows[ar, :, Gs] = 0
    xbar = (np.where(active, p, zero)[:, :, None, None] * rows).sum(axis=1)
    rows = rows - xbar[:, None]
    rows[ar, :, Gs] = 0
    rows[ar, :, Gs] = -rows.sum(axis=2)
    cc = np.where(active, c, zero)
    A = rows.reshape(ng * natm, natm * 3)
    dense = (A * cc.reshape(-1, 1)).T @ A
    out = dense.reshape(natm, 3, natm, 3) + sparse
    return out.transpose(0, 2, 1, 3)

if __name__ == '__main__':
    z = np.load(sys.argv[1])
    print('longdouble: %d bits of mantissa' % np.finfo(np.longdouble).nmant)
    for name in ('adj', 'noadj', 'adj_str', 'noadj_str'):
        a = z['a_factor'] if name.startswith('adj') else None
        scheme = 'stratmann' if name.endswith('str') else 'becke'
        args = (z['atm_coords'], a, z[name + '_coords'], z[name + '_qw'], z[name + '_atm_idx'], z[name + '_values'],
                scheme)
        ref = contract_d2w(*args)
        def diff(x):
            return float(abs(np.asarray(x, dtype=np.longdouble) - ref).max())
        print('%-9s %-9s radii table %-5s largest element %.3e. Against extended precision as a product: extended '
              'from g %.1e; double from g %.1e, as a product %.1e; GPU: weight_deriv2 %.1e, kernel over the triples '
              '%.1e' % (
                  name, scheme, a is not None, float(abs(ref).max()),
                  diff(contract_d2w(*args, as_product=False)),
                  diff(contract_d2w(*args, dtype=np.float64, as_product=False)),
                  diff(contract_d2w(*args, dtype=np.float64)), diff(z[name + '_new']), diff(z[name + '_old'])))
