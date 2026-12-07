"""How gpu4pyscf's kernels of the Fock-matrix derivative integrals got a second density for K (part 44): the edit of
gpu4pyscf/lib/gvhf-rys/unrolled_rys_jk_ip1.cu, generated code whose generator is not in the tree, and of the general
kernel in rys_contract_jk_ip1.cu. Kept for the record and for a later upstream version of those files; it refuses a
file that has the edit already.

    vk [natm*3, n_dm, nao, nao],  dm [n_dm, nao, nao],  n_dm = 1 or 2;  vj [natm*3, nao, nao] from dm[0] alone

In every kernel the block `if (do_k) { ... }` that contracts the integrals with the density is written a second
time for the second density (the same statements, with dm and vk_x, vk_y, vk_z declared again inside the block for
it), and the offsets of vk get the factor n_dm. With n_dm = 1 nothing changes. hessian.rhf._get_jk_ip1 gives the
kernels the sum and the difference of the two spin densities: J of the sum, and K of each spin from the two K. The
library exports RYS_jk_ip1_n_dm_max for it; with a library that lacks the symbol (the Python tree on the unmodified
kernels) _get_jk_ip1 makes a pass for each spin, as before.

usage: ip1_second_density.py GVHF_RYS_DIR      (rewrites the two files in place)
"""
import os
import re
import sys

d = sys.argv[1]

# ---- the unrolled kernels ----
p = os.path.join(d, 'unrolled_rys_jk_ip1.cu')
src = open(p).read()
assert 'jk.n_dm' not in src, 'already rewritten'
lines = src.split('\n')
out = []
i = 0
nsites = 0
IND = ' ' * 12
vk_decl = re.compile(r'^ {12}double \*vk_([xyz]) = jk\.vk \+ \(ia\*3\+([012])\)\*\(size_t\)nao\*nao;$')
while i < len(lines):
    ln = lines[i]
    m = vk_decl.match(ln)
    if m:
        if m.group(1) == 'x':
            out.append(IND + 'size_t nao2 = (size_t)nao * nao;')
        out.append(IND + 'double *vk_%s = jk.vk + (ia*3+%s)*jk.n_dm*nao2;' % (m.group(1), m.group(2)))
        i += 1
        continue
    if ln == IND + 'if (do_k) {':
        j = i + 1
        while lines[j] != IND + '}':
            assert lines[j].startswith(IND + '    '), (j, lines[j])
            j += 1
        body = lines[i+1:j]
        assert body and all('jk.' not in x for x in body)
        out.extend(lines[i:j+1])
        out.append(IND + 'if (do_k && jk.n_dm > 1) { // the second density, K alone')
        out.append(IND + '    double *dm = jk.dm + nao2;')
        for x in 'xyz':
            out.append(IND + '    double *vk_%s = jk.vk + ((ia*3+%d)*jk.n_dm+1)*nao2;' % (x, 'xyz'.index(x)))
        out.extend(body)
        out.append(IND + '}')
        nsites += 1
        i = j + 1
        continue
    out.append(ln)
    i += 1
new = '\n'.join(out)
assert nsites == 37, nsites
assert new.count('jk.n_dm*nao2;') == 37 * 3 and new.count('*jk.n_dm+1)*nao2;') == 37 * 3
open(p, 'w').write(new)
print('%s: %d kernels, %d -> %d lines' % (os.path.basename(p), nsites, len(lines), len(out)))

# ---- the general kernel ----
p = os.path.join(d, 'rys_contract_jk_ip1.cu')
src = open(p).read()
old_decl = '''            double *vk_x = jk.vk + (ia*3+0)*(size_t)nao*nao;
            double *vk_y = jk.vk + (ia*3+1)*(size_t)nao*nao;
            double *vk_z = jk.vk + (ia*3+2)*(size_t)nao*nao;
            int nfi = bounds.nfi;'''
new_decl = '''            size_t nao2 = (size_t)nao * nao;
            double *vk_x = jk.vk + (ia*3+0)*jk.n_dm*nao2;
            double *vk_y = jk.vk + (ia*3+1)*jk.n_dm*nao2;
            double *vk_z = jk.vk + (ia*3+2)*jk.n_dm*nao2;
            int do_k2 = do_k && jk.n_dm > 1; // a second density, K alone
            double *dm2 = dm + nao2;
            int nfi = bounds.nfi;'''
assert src.count(old_decl) == 1
src = src.replace(old_decl, new_decl)
old_k = '''                    atomicAdd(vk_x+_jl, sx * dm[_ik]);
                    atomicAdd(vk_y+_jl, sy * dm[_ik]);
                    atomicAdd(vk_z+_jl, sz * dm[_ik]);
                }
'''
new_k = old_k + '''                if (do_k2) {
                    int _jl = _j*nao+_l;
                    int _jk = _j*nao+_k;
                    int _il = _i*nao+_l;
                    int _ik = _i*nao+_k;
                    atomicAdd(vk_x+nao2+_ik, sx * dm2[_jl]);
                    atomicAdd(vk_y+nao2+_ik, sy * dm2[_jl]);
                    atomicAdd(vk_z+nao2+_ik, sz * dm2[_jl]);
                    atomicAdd(vk_x+nao2+_il, sx * dm2[_jk]);
                    atomicAdd(vk_y+nao2+_il, sy * dm2[_jk]);
                    atomicAdd(vk_z+nao2+_il, sz * dm2[_jk]);
                    atomicAdd(vk_x+nao2+_jk, sx * dm2[_il]);
                    atomicAdd(vk_y+nao2+_jk, sy * dm2[_il]);
                    atomicAdd(vk_z+nao2+_jk, sz * dm2[_il]);
                    atomicAdd(vk_x+nao2+_jl, sx * dm2[_ik]);
                    atomicAdd(vk_y+nao2+_jl, sy * dm2[_ik]);
                    atomicAdd(vk_z+nao2+_jl, sz * dm2[_ik]);
                }
'''
assert src.count(old_k) == 1
src = src.replace(old_k, new_k)
# the symbol by which Python knows a library with these kernels from one without
old_entry = '''extern "C" {
int RYS_build_jk_ip1(double *vj, double *vk, double *dm, int n_dm, int nao, int atom_offset,
'''
new_entry = '''extern "C" {
// RYS_build_jk_ip1 takes n_dm = 2: K of two densities in one pass, vk
// [natm*3, n_dm, nao, nao], and J of the first one. Python looks for this
// symbol before it passes two (hessian.rhf._get_jk_ip1).
int RYS_jk_ip1_n_dm_max(void) { return 2; }

int RYS_build_jk_ip1(double *vj, double *vk, double *dm, int n_dm, int nao, int atom_offset,
'''
assert src.count(old_entry) == 1
src = src.replace(old_entry, new_entry)
open(p, 'w').write(src)
print('%s: the general kernel' % os.path.basename(p))
