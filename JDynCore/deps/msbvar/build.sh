#!/bin/sh
# Build Dynare's Markov-switching SBVAR programs (ms_sbvar_create_init_file, ms_sbvar_command_line), needed only for the ms_* commands.
# Port of msbvar/build.sh of pydyn. Usage: deps/msbvar/build.sh [/path/to/dynare-7.2]
# Needs gcc and g++ (C++20), BLAS and LAPACK and the Boost headers (boost/math; Debian, Ubuntu: libboost-dev).
# The sources are Dynare 7.2's own (contrib/ms-sbvar, GPL-3.0-or-later; Waggoner, Zha, Sims, Karibzhanov), with Dynare's flags, unchanged
# but for one memory error (see "edit" below). host.cc and stub/modify_for_mex.h stand in for the MEX gateway. Both programs are written
# next to this script, where JDyn looks for them (or in the folder named by JDYN_MSBVAR_DIR); JDYN_MSBVAR_OUT names another folder for them.
# JDYN_MSBVAR_STATIC=1 makes the programs of the published file: linked statically, C library included, so that they run on every x86_64 Linux. It needs the
# static libraries (Debian, Ubuntu: those in libc6-dev, libblas-dev, liblapack-dev and gfortran).
set -e
DYNARE=${1:-${JDYN_DYNARE_SRC:-/root/ref/dynare-7.2}}
HERE=$(cd "$(dirname "$0")" && pwd)
C="$DYNARE/contrib/ms-sbvar"; U="$C/utilities_dw"; W="$C/switch_dw/switching"; V="$C/switch_dw/state_space/sbvar"
[ -f "$V/dw_sbvar_command_line.c" ] || { echo "$DYNARE holds no contrib/ms-sbvar: is it the Dynare 7.2 source tree?" >&2; exit 1; }
CC=${CC:-gcc}; CXX=${CXX:-g++}; LIBS=${JDYN_BLAS_LIBS:--llapack -lblas}; OUT=${JDYN_MSBVAR_OUT:-$HERE}; LINK=
if [ -n "$JDYN_MSBVAR_STATIC" ]; then LINK="-static -s -Wl,--build-id=none"; LIBS="$LIBS -lgfortran -lquadmath"; fi
if ! echo '#include <boost/math/distributions/chi_squared.hpp>' | $CXX -std=gnu++20 $CPPFLAGS -E -x c++ - > /dev/null 2>&1; then
  echo "the Boost headers (boost/math/distributions/chi_squared.hpp) were not found: install libboost-dev or boost-devel, or set CPPFLAGS=-I..." >&2
  exit 1
fi
OBJ="$OUT/build_msbvar"; rm -rf "$OBJ"; mkdir -p "$OBJ"
INC="-I$HERE/stub -I$DYNARE/mex/sources -I$U/include -I$W -I$V"
FLAGS="$CPPFLAGS -O3 -DOCTAVE_MEX_FILE -DSTRUCTURED_COLUMN_MAJOR -w $INC"
COMMON="$U/arrays/dw_array.c $U/arrays/dw_matrix_array.c $U/ascii/dw_ascii.c $U/ascii/dw_parse_cmd.c $U/elliptical/dw_elliptical.c
 $U/error/dw_error.c $U/histogram/dw_histogram.c $U/math/dw_math.c $U/matrix/dw_matrix.c $U/matrix/bmatrix.c $U/sort/dw_matrix_sort.c
 $U/stat/dw_matrix_rand.c $W/dw_switch.c $W/dw_switchio.c $W/dw_dirichlet_restrictions.c $W/dw_metropolis_theta.c $V/VARbase.c $V/VARio.c"
INIT="$V/create_init_file.c $V/VARio_matlab.c"
LINE="$W/dw_switch_opt.c $W/dw_mdd_switch.c $V/dw_sbvar_command_line.c $V/sbvar_estimate.c $V/sbvar_simulate.c $V/sbvar_probabilities.c
 $V/sbvar_mdd.c $V/sbvar_forecast.c $V/sbvar_variance_decomposition.c $V/sbvar_impulse_responses.c $V/dw_csminwel.c"
objects() { for f in "$@"; do printf '%s ' "$OBJ/$(basename "$f").o"; done; }
# Filtered probabilities have nobs+1 entries and Dynare's vector has nobs: the last one is written past its end, which stops Octave with a
# segmentation fault for every other sample length.  The copy compiled here makes room for it; no number changes.
edit() { # FILE OLD NEW: a copy of FILE in obj/ with OLD, which must be there exactly once, replaced
  F="$OBJ/$(basename "$1")"
  if [ "$(grep -c -F "$2" "$1")" != 1 ]; then echo "$1 is not the one of Dynare 7.2 ('$2'): its memory error was not mended" >&2; exit 1; fi
  awk -v old="$2" -v new="$3" '{ i = index($0, old); if (i) $0 = substr($0, 1, i - 1) new substr($0, i + length(old)); print }' "$1" > "$F"
}
edit "$V/sbvar_probabilities.c" "probabilities[s]=CreateVector(model->nobs);" "probabilities[s]=CreateVector(model->nobs+1);"
LINE="$(printf '%s ' $LINE | sed "s#$V/sbvar_probabilities.c#$OBJ/sbvar_probabilities.c#")"
for f in $COMMON $INIT $LINE; do $CC -std=gnu17 $FLAGS -c "$f" -o "$OBJ/$(basename "$f").o"; done
$CXX -std=gnu++20 $FLAGS -c "$U/stat/dw_rand.cc" -o "$OBJ/dw_rand.cc.o"
$CXX -std=gnu++20 $FLAGS -c "$HERE/host.cc" -o "$OBJ/host.cc.o"
$CXX $LINK $(objects $COMMON $INIT) "$OBJ/dw_rand.cc.o" "$OBJ/host.cc.o" $LIBS -lm -o "$OUT/ms_sbvar_create_init_file"
$CXX $LINK $(objects $COMMON $LINE) "$OBJ/dw_rand.cc.o" "$OBJ/host.cc.o" $LIBS -lm -o "$OUT/ms_sbvar_command_line"
echo "built $OUT/ms_sbvar_create_init_file and $OUT/ms_sbvar_command_line"
rm -rf "$OBJ"
