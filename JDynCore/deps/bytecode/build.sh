#!/bin/sh
# Build Dynare 7.2's bytecode MEX file (mex/sources/bytecode) as a plain shared library, without MATLAB or Octave.
# Usage: deps/bytecode/build.sh [/path/to/dynare-7.2]     (default: $JDYN_DYNARE_SRC or /root/ref/dynare-7.2)
# Needs g++ >= 13 (C++20), SuiteSparse's UMFPACK (libumfpack, umfpack.h), BLAS and LAPACK. Output: deps/bytecode/libjdyn_bytecode.so
#
# Dynare's five source files (Interpreter.cc, Evaluate.cc, Mem_Mngr.cc, BasicSymbolTable.cc, bytecode.cc) are compiled
# unchanged with Dynare's own flags (-std=gnu++20 -O3), their entry point renamed mexFunction -> jdyn_mex_bytecode (-D),
# against stub/mex.h (the MEX API as jdyn_bytecode_mex.cc implements it on in-memory arrays) and linked to the system
# libumfpack, the library Octave's bytecode.mex links.  The preprocessor's Bytecode.hh (the .cod/.bin format) is read
# from the Dynare source tree.
set -e
DYNARE=${1:-${JDYN_DYNARE_SRC:-/root/ref/dynare-7.2}}
HERE=$(cd "$(dirname "$0")" && pwd)
S=$DYNARE/mex/sources
[ -d "$S/bytecode" ] || { echo "no $S/bytecode: pass the Dynare 7.2 source tree" >&2; exit 1; }
[ -f "$DYNARE/preprocessor/src/Bytecode.hh" ] || { echo "no $DYNARE/preprocessor/src/Bytecode.hh" >&2; exit 1; }
UMF=""
for inc in /usr/include/suitesparse /usr/include /usr/local/include/suitesparse /usr/local/include; do
  [ -f "$inc/umfpack.h" ] && { UMF=$inc; break; }
done
[ -n "$UMF" ] || { echo "umfpack.h (SuiteSparse, e.g. libsuitesparse-dev) not found" >&2; exit 1; }
OBJ=$HERE/build
mkdir -p "$OBJ"
FLAGS="-std=gnu++20 -O3 -fPIC -DOCTAVE_MEX_FILE -DPACKAGE_VERSION=\"7.2\" -DMX_HAS_INTERLEAVED_COMPLEX=1 -DmexFunction=jdyn_mex_bytecode -I$HERE/stub -I$S -I$DYNARE/preprocessor/src -I$UMF"
JOBS=${JDYN_BUILD_JOBS:-1}
ls $S/bytecode/*.cc "$HERE/jdyn_bytecode_mex.cc" \
  | xargs -P "$JOBS" -I{} sh -c "g++ $FLAGS -c {} -o $OBJ/\$(basename {} .cc).o"
g++ -shared "$OBJ"/*.o -o "$HERE/libjdyn_bytecode.so" -lumfpack -llapack -lblas -lpthread
echo "built $HERE/libjdyn_bytecode.so"
