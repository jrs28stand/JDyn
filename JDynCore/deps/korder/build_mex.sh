#!/bin/sh
# Build Dynare 7.2's Fortran MEX files (k_order_simul, k_order_mean, folded_to_unfolded_dr, local_state_space_iteration_k and
# local_state_space_iteration_3, with mex/sources/libkordersim) as one shared library for ccall, unchanged: their entry point is
# renamed mexFunction -> jdyn_mex_<name> and jdyn_mex_capi.cc supplies the part of the MEX API they use (derived from pydyn's
# mex_capi.cc). The one change to Dynare's sources is free_tensors.patch: the arrays they allocate through pointers are freed at the end of
# each call (korder-fortran-memory-leak). Usage: deps/korder/build_mex.sh [/path/to/dynare-7.2]   Needs gfortran >= 13, g++, BLAS and LAPACK.
# Also gensylv, sparse_hessian_times_B_kronecker_C and A_times_B_kronecker_C (dyn_second_order_solver.m). Output: deps/korder/libjdyn_mex.so
set -e
DYNARE=${1:-${JDYN_DYNARE_SRC:-/root/ref/dynare-7.2}}
HERE=$(cd "$(dirname "$0")" && pwd)
S=$DYNARE/mex/sources
FFLAGS="-std=f2018 -O3 -fPIC -fexceptions -DOCTAVE_MEX_FILE -DMX_HAS_INTERLEAVED_COMPLEX=1 -DSIZEOF_PTHREAD_T=8"
OBJ="$HERE/build_mex"
rm -rf "$OBJ"; mkdir -p "$OBJ"
g++ -std=gnu++20 -O2 -fPIC -c "$HERE/jdyn_mex_capi.cc" -o "$OBJ/jdyn_mex_capi.o"
# patched copies of the sources that leak, in $OBJ/src
for f in local_state_space_iterations/local_state_space_iteration_3.f08 local_state_space_iterations/local_state_space_iteration_k.f08 \
         k_order_mean/mexFunction.f08 folded_to_unfolded_dr/mexFunction.f08 libkordersim/simulation.f08; do
  mkdir -p "$OBJ/src/$(dirname "$f")"; cp "$S/$f" "$OBJ/src/$f"
done
patch -s -d "$OBJ/src" -p1 < "$HERE/free_tensors.patch"
for f in $S/matlab_mex.F08 $S/blas.F08 $S/pthread.F08 $S/libkordersim/pascal.f08 $S/libkordersim/sort.f08 \
         $S/libkordersim/partitions.f08 $S/libkordersim/tensors.f08 $S/libkordersim/struct.f08 \
         "$OBJ/src/libkordersim/simulation.f08"; do
  gfortran $FFLAGS -J"$OBJ" -I"$OBJ" -c "$f" -o "$OBJ/$(basename "$f").o"
done
for m in k_order_simul/mexFunction.f08:k_order_simul k_order_mean/mexFunction.f08:k_order_mean \
         folded_to_unfolded_dr/mexFunction.f08:folded_to_unfolded_dr \
         local_state_space_iterations/local_state_space_iteration_k.f08:local_state_space_iteration_k \
         local_state_space_iterations/local_state_space_iteration_3.f08:local_state_space_iteration_3 \
         kronecker/A_times_B_kronecker_C.f08:A_times_B_kronecker_C; do
  src=${m%%:*}; name=${m##*:}
  in="$S/$src"; [ -f "$OBJ/src/$src" ] && in="$OBJ/src/$src"
  sed "s/name='mexFunction'/name='jdyn_mex_$name'/" "$in" > "$OBJ/$name.f08"
  gfortran $FFLAGS -J"$OBJ" -I"$OBJ" -c "$OBJ/$name.f08" -o "$OBJ/$name.o"
done
# Dynare's C++ MEX files of the second-order solver (dyn_second_order_solver.m), unchanged: gensylv with the sylv library (libkorder/sylv,
# the Sylvester solver) and sparse_hessian_times_B_kronecker_C, compiled against deps/korder/mexshim/mex.h (the MEX API of
# jdyn_mex_capi.cc) with the entry point renamed by -DmexFunction=jdyn_mex_<name>. The sylv objects keep their symbols hidden, so that
# they do not interpose the copy inside libjdyn_korder.so (built against the aborting stub header).
L=$S/libkorder
CXXFLAGS="-std=gnu++20 -O3 -fPIC -DOCTAVE_MEX_FILE -DPACKAGE_VERSION=\"7.2\" -I$HERE/mexshim -I$S -I$L/sylv -I$L/utils"
mkdir -p "$OBJ/sylv"
for f in $L/sylv/*.cc $L/utils/int_power.cc $L/utils/pascal_triangle.cc; do
  g++ $CXXFLAGS -fvisibility=hidden -c "$f" -o "$OBJ/sylv/$(basename "$f" .cc).o"
done
g++ $CXXFLAGS -DmexFunction=jdyn_mex_gensylv -c "$S/gensylv/gensylv.cc" -o "$OBJ/gensylv.o"
g++ $CXXFLAGS -fopenmp -DmexFunction=jdyn_mex_sparse_hessian_times_B_kronecker_C -c "$S/kronecker/sparse_hessian_times_B_kronecker_C.cc" \
    -o "$OBJ/sparse_hessian_times_B_kronecker_C.o"
g++ -shared -fopenmp "$OBJ"/*.o "$OBJ"/sylv/*.o -o "$HERE/libjdyn_mex.so" -lgfortran -llapack -lblas -lpthread
echo "built $HERE/libjdyn_mex.so"
