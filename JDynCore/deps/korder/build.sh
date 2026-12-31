#!/bin/sh
# Build Dynare's k-order perturbation library (libkorder) plus JDyn's C API as one shared library,
# without MATLAB or Octave.
# Usage: deps/korder/build.sh [/path/to/dynare-7.2]     (default: $JDYN_DYNARE_SRC or /root/ref/dynare-7.2)
# Needs g++ >= 13 (C++20, OpenMP), BLAS and LAPACK (-llapack -lblas). Output: deps/korder/libjdyn_korder.so
set -e
if [ "$(uname)" = Darwin ] && [ -z "$JDYN_KORDER_TRY_MACOS" ]; then
    echo "not ready for macOS: the library builds, but Julia stops (signal 6) when it solves a model. Orders 1 to 3 do not need it." >&2; exit 1
fi
DYNARE=${1:-${JDYN_DYNARE_SRC:-/root/ref/dynare-7.2}}
HERE=$(cd "$(dirname "$0")" && pwd)
S=$DYNARE/mex/sources; L=$S/libkorder; W=$S/k_order_welfare
[ -d "$L" ] || { echo "no $L: pass the Dynare 7.2 source tree" >&2; exit 1; }
FLAGS="-std=gnu++20 -O2 -fPIC -fopenmp -DOCTAVE_MEX_FILE -DPACKAGE_VERSION=\"7.2\" -I$HERE/stub -I$S -I$L -I$L/kord -I$L/sylv -I$L/tl -I$L/utils -I$W"
OBJ=$HERE/build
mkdir -p "$OBJ"
JOBS=${JDYN_BUILD_JOBS:-$(nproc 2>/dev/null || echo 2)}
# thread_pool.cc is compiled with thread_pool_order.patch (deterministic job order, see the patch's header)
mkdir -p "$OBJ/patched"
cp $L/utils/thread_pool.cc "$OBJ/patched/thread_pool.cc"
patch -s "$OBJ/patched/thread_pool.cc" < "$HERE/thread_pool_order.patch"
ls $L/kord/*.cc $L/sylv/*.cc $L/tl/*.cc $(ls $L/utils/*.cc | grep -v '/thread_pool\.cc$') "$OBJ/patched/thread_pool.cc" $L/k_ord_dynare.cc $W/approximation_welfare.cc $W/k_ord_objective.cc "$HERE/jdyn_korder_capi.cc" "$HERE/jdyn_objective_precomputed.cc" \
  | FLAGS="$FLAGS -I$L/utils" OBJ="$OBJ" xargs -P "$JOBS" -n 1 sh -c 'eval "g++ $FLAGS -c $0 -o $OBJ/$(basename $0 .cc).o"'      # macOS's xargs -I takes 255 characters only
# export.map keeps everything but JDyn's C interface private. Without it, a C++ runtime linked into the library (JDYN_KORDER_STATIC=1, for the published
# file) shares symbols with the one that Julia has loaded, and Dynare's code can crash when it writes text.
if [ -n "$JDYN_KORDER_STATIC" ]; then LIBS="-static-libgcc -static-libstdc++ ${JDYN_KORDER_BLAS:?the OpenBLAS library to link against} -Wl,-rpath,\$ORIGIN"
else LIBS="-llapack -lblas"; fi
if [ "$(uname)" = Darwin ]; then OUT="$HERE/libjdyn_korder.dylib"; EXPORT="-Wl,-exported_symbol,_jdyn_*"       # g++ of Homebrew (g++-14 under the name g++)
else OUT="$HERE/libjdyn_korder.so"; EXPORT="-Wl,--version-script=$HERE/export.map"; fi
g++ -shared -fopenmp "$OBJ"/*.o -o "$OUT" $LIBS -lpthread $EXPORT
echo "built $OUT"
