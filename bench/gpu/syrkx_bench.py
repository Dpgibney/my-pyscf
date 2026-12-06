"""The symmetric products of the XC potential's tau term, sum_g a[i,g] w[g] a[j,g] for row-major a (n, k), on this
GPU (node1): the GEMM that numint._tau_dot makes (cupy_helper.dot_abt), cuBLAS's symmetric rank-k update with two
arrays (cublasDsyrkx, one triangle), and that triangle from GEMMs of blocks of rows (nb x nb blocks, those on and
above the diagonal). Prints the time of each per product and the largest difference of the triangles. Also the
symmetric rank-k update of one array (cublasDsyrk: a a^T, what the product is for weights of one sign after scaling
the rows by their square roots), time only.
Usage: syrkx_bench.py [--n 217,500,1000] [--k 4096] [--repeat 20]"""
import argparse
import ctypes
import time
import numpy
import cupy
from cupy_backends.cuda.libs import cublas
from gpu4pyscf.lib.cupy_helper import dot_abt, _gemm_abt_algo

ap = argparse.ArgumentParser()
ap.add_argument('--n', default='217,500,1000')
ap.add_argument('--k', type=int, default=4096)
ap.add_argument('--repeat', type=int, default=20)
args = ap.parse_args()

lib = None
for name in ('libcublas.so.12', 'libcublas.so.13', 'libcublas.so.11', 'libcublas.so'):
    try:
        lib = ctypes.CDLL(name)
        break
    except OSError:
        pass
print('cuBLAS library:', lib._name if lib is not None else None)
if lib is not None:
    lib.cublasDsyrkx.restype = ctypes.c_int
    lib.cublasDsyrkx.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    # (cublasDsyrk without the suffix is the legacy routine, which takes no handle)
    lib.cublasDsyrk_v2.restype = ctypes.c_int
    lib.cublasDsyrk_v2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_int]


def sync():
    cupy.cuda.Device().synchronize()


def gemm(a, aw, out):
    return dot_abt(a, aw, out=out)


def syrkx(a, aw, out):
    # column-major: A = a^T (k x n, lda k), C = A^T B, the triangle uplo of C (n x n, ldc n)
    n, k = a.shape
    handle = cupy.cuda.device.get_cublas_handle()
    cublas.setStream(handle, cupy.cuda.get_current_stream().ptr)
    cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
    alpha = numpy.ones(1)
    beta = numpy.zeros(1)
    status = lib.cublasDsyrkx(handle, 0, cublas.CUBLAS_OP_T, n, k, alpha.ctypes.data, a.data.ptr, k,
                              aw.data.ptr, k, beta.ctypes.data, out.data.ptr, n)   # 0: CUBLAS_FILL_MODE_LOWER
    assert status == 0, status
    return out


def syrk(a, aw, out):
    # a a^T (not the weighted product: the time of the routine)
    n, k = a.shape
    handle = cupy.cuda.device.get_cublas_handle()
    cublas.setStream(handle, cupy.cuda.get_current_stream().ptr)
    cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
    alpha = numpy.ones(1)
    beta = numpy.zeros(1)
    status = lib.cublasDsyrk_v2(handle, 0, cublas.CUBLAS_OP_T, n, k, alpha.ctypes.data, a.data.ptr, k,
                                beta.ctypes.data, out.data.ptr, n)
    assert status == 0, status
    return out


def blocks(nb):
    def f(a, aw, out):
        # the blocks (I, J), I <= J, of out = a aw^T, each a GEMM into its place in out
        n, k = a.shape
        handle = cupy.cuda.device.get_cublas_handle()
        cublas.setStream(handle, cupy.cuda.get_current_stream().ptr)
        cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
        alpha = numpy.ones(1)
        beta = numpy.zeros(1)
        edges = [n * i // nb for i in range(nb + 1)]
        algo = _gemm_abt_algo()     # as dot_abt
        for bi in range(nb):
            i0, i1 = edges[bi], edges[bi+1]
            for bj in range(bi, nb):
                j0, j1 = edges[bj], edges[bj+1]
                # row-major out[i0:i1, j0:j1] = a[i0:i1] aw[j0:j1]^T; column-major (j, i): B^T A
                cublas.gemmEx(handle, cublas.CUBLAS_OP_T, cublas.CUBLAS_OP_N, j1 - j0, i1 - i0, k,
                              alpha.ctypes.data, aw.data.ptr + j0 * k * 8, 1, k, a.data.ptr + i0 * k * 8, 1, k,
                              beta.ctypes.data, out.data.ptr + (i0 * n + j0) * 8, 1, n, 70, algo)
        return out
    return f


rng = numpy.random.default_rng(0)
for n in (int(x) for x in args.n.split(',')):
    k = args.k
    a = cupy.asarray(rng.standard_normal((n, k)))
    w = cupy.asarray(rng.standard_normal(k))
    aw = cupy.ascontiguousarray(a * w)
    ref = None
    print(f'n {n}, k {k}:')
    methods = [('GEMM (dot_abt)', gemm)]
    if lib is not None:
        methods.append(('cublasDsyrkx', syrkx))
        methods.append(('cublasDsyrk (a a^T; time only)', syrk))
    methods += [(f'GEMMs of {nb} x {nb} blocks, {nb * (nb + 1) // 2} of them', blocks(nb)) for nb in (2, 3, 4, 6, 8)]
    for label, f in methods:
        out = cupy.zeros((n, n))
        try:
            f(a, aw, out)
            sync()
            t0 = time.perf_counter()
            for _ in range(args.repeat):
                f(a, aw, out)
            sync()
            t = (time.perf_counter() - t0) / args.repeat
        except Exception as e:
            print(f'  {label}: {type(e).__name__}: {str(e)[:100]}')
            continue
        res = cupy.asnumpy(out)
        if ref is None:
            ref = res
            tri, t_ref = None, t
        # which triangle the method filled (row-major)
        up = abs(numpy.triu(res) - numpy.triu(ref)).max()
        lo = abs(numpy.tril(res) - numpy.tril(ref)).max()
        print(f'  {label}: {t * 1e3:8.3f} ms ({t_ref / t:4.2f} x the GEMM\'s rate), '
              f'{2 * n * n * k / t / 1e9:6.1f} GFLOPS of the full product; largest difference from the GEMM: '
              f'upper triangle {up:.1e}, lower {lo:.1e}')
