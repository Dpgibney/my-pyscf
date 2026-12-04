#!/bin/bash
# Put a gpu4pyscf tree from this workspace on node1 and give it compiled libraries. Run it on the laptop:
#     bash scripts/node1_gpu4pyscf_tree.sh [TREE] [--wheel-libs]
# TREE is gpu4pyscf (the perf branch, default), gpu4pyscf-base (the unmodified v1.9.0 worktree) or gpu4pyscf-pr
# (the staging worktree for upstream pull requests, on upstream master).
# The tree is synced with rsync (tracked and new files, mtimes kept, so rebuilds are incremental). By default the
# CUDA libraries are then built from source for the GTX 1650 Super (sm_75, ~/opt/cuda-12.9.1 from
# node1_cuda_toolkit.sh) in ~/Chemistry/my-pyscf/build/TREE; libxc is linked from the wheel. With --wheel-libs the
# v1.9.0 wheel's compiled libraries are linked instead, which only fits trees that differ from v1.9.0 in Python
# files alone (checked). `source scripts/node1-gpu-env.sh perf|base|pr` then imports the tree.
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TREE=gpu4pyscf
MODE=build
for a in "$@"; do
    case "$a" in
        --wheel-libs) MODE=wheel ;;
        gpu4pyscf|gpu4pyscf-base|gpu4pyscf-pr) TREE="$a" ;;
        *) echo "unknown argument $a" >&2; exit 1 ;;
    esac
done
BASE=v1.9.0   # the version of gpu4pyscf-cuda12x in requirements-gpu.txt
cd "$WS/$TREE"
if [ $MODE = wheel ]; then
    nonpy="$( (git diff --name-only "$BASE"; git ls-files --others --exclude-standard) | grep -v '\.py$' || true)"
    if [ -n "$nonpy" ]; then
        echo "$TREE differs from $BASE in non-Python files; the $BASE wheel's binaries would not match:" >&2
        echo "$nonpy" >&2
        exit 1
    fi
fi
git ls-files -z --cached --others --exclude-standard |
    rsync -a --from0 --files-from=- -e 'ssh -o BatchMode=yes' ./ "node1:Chemistry/my-pyscf/$TREE/"
ssh -o BatchMode=yes node1 "TREE=$TREE MODE=$MODE bash -s" <<'EOF'
set -euo pipefail
WS=~/Chemistry/my-pyscf; T=$WS/$TREE; LIB=$T/gpu4pyscf/lib
SP=$WS/.venv-gpu/lib/python3.12/site-packages/gpu4pyscf/lib
if [ $MODE = wheel ]; then
    find "$LIB" -maxdepth 1 -name '*.so' ! -type l -delete
    ln -sf "$SP"/*.so "$LIB/"
else
    # never let the build write through a link into the wheel
    find "$LIB" -maxdepth 1 -name '*.so' -type l -delete
    # node1 runs Ubuntu 26.04 since 2026-12, and CUDA 12.9 is older than its compiler and its C library:
    # - nvcc takes gcc up to 14, so g++-14 (apt install g++-14) is its host compiler instead of the default 15;
    # - glibc 2.43 declares rsqrt, sinpi and cospi with noexcept and the toolkit's crt/math_functions.h without,
    #   an error in every CUDA file. nvcc looks for its headers next to itself, so the build takes both from a
    #   copy in build/ in which those six declarations say noexcept too. ~/opt/cuda-12.9.1 stays as NVIDIA
    #   ships it; the rest of the copy links to it.
    C0=$HOME/opt/cuda-12.9.1; C=$WS/build/cuda-12.9.1-glibc-2.43; HOSTCXX=/usr/bin/g++-14
    if [ ! -x "$C/bin/nvcc" ]; then
        rm -rf "$C" "$C.tmp"; mkdir -p "$C.tmp/bin"
        for e in "$C0"/*; do case "${e##*/}" in bin|include) ;; *) ln -s "$e" "$C.tmp/" ;; esac; done
        for e in "$C0"/bin/*; do
            case "${e##*/}" in nvcc|nvcc.profile) cp -p "$e" "$C.tmp/bin/" ;; *) ln -s "$e" "$C.tmp/bin/" ;; esac
        done
        cp -a "$C0/include" "$C.tmp/include"
        H=include/crt/math_functions.h
        sed -i -E 's/^(extern .* (rsqrt|sinpi|cospi)f?\((double|float) x\));$/\1 noexcept (true);/' "$C.tmp/$H"
        [ "$(diff "$C0/$H" "$C.tmp/$H" | grep -c '^>')" = 6 ] || { echo "unexpected $C0/$H" >&2; exit 1; }
        mv "$C.tmp" "$C"
    fi
    export PATH=$C/bin:$PATH
    B=$WS/build/$TREE
    # a build directory that was configured for other compilers (before the upgrade) starts over
    grep -q "CMAKE_CUDA_HOST_COMPILER:[A-Z]*=$HOSTCXX\$" "$B/CMakeCache.txt" 2> /dev/null || rm -rf "$B"
    [ -f "$B/CMakeCache.txt" ] || cmake -S "$LIB" -B "$B" -DCUDA_ARCHITECTURES=75-real -DBUILD_LIBXC=OFF \
        -DCMAKE_CUDA_COMPILER="$C/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER=$HOSTCXX \
        -DCMAKE_C_COMPILER=/usr/bin/gcc-14 -DCMAKE_CXX_COMPILER=$HOSTCXX > "$B.configure.log" 2>&1
    cmake --build "$B" -j8 > "$B.build.log" 2>&1 || { tail -30 "$B.build.log"; exit 1; }
fi
mkdir -p "$LIB/deps" && ln -sfn "$SP/deps/lib" "$LIB/deps/lib"
echo "$TREE on node1: $(find "$LIB" -maxdepth 1 -name '*.so' ! -type l | wc -l) libraries built from source," \
     "$(find "$LIB" -maxdepth 1 -name '*.so' -type l | wc -l) linked from the wheel"
EOF
