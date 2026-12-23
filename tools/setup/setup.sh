#!/bin/bash
# Rebuild JDyn's whole development and acceptance set-up on a bare Ubuntu 24.04 machine (run as root).
#
#   tools/setup/setup.sh [stage ...]      stages, in order (default: all):
#     apt       Octave 8.4 with the packages Dynare needs, compilers, BLAS/LAPACK, SuiteSparse
#     dynare    Dynare 7.2 from source with its Octave MEX files            -> $REF/dynare-7.2
#     pp        the stand-alone preprocessor                                -> $REF/pp-standalone/src/dynare-preprocessor
#     julia     Julia 1.12.7 (conda-forge) and env.sh                       -> $JL/env, $JL/env.sh
#     pydyn     pydyn main: tests' references, comparator, accepted list    -> $WORK/pydyn-latest
#     refs      the Octave reference store, with the replay and TeX sets    -> $ACC/accept_ref, accept_ref_replay, accept_ref_tex
#     swref     the Smets-Wouters 2007 reference (not in the store; Octave, about 3 min)
#     native    JDyn's three native libraries (k-order, MEX, bytecode)
#     packages  the pinned Julia packages (tools/setup/Manifest.toml), then precompile JDyn
#
# Every stage that has finished leaves a marker in $MARK and is skipped the next time; FORCE=1 runs it again.
# Afterwards:  source /root/jl/env.sh
set -eo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
REF=${REF:-/root/ref}; JL=${JL:-/root/jl}; WORK=${WORK:-/home/claude/work}; ACC=${ACC:-/home/claude/accept_ref}
MARK=${MARK:-/root/.jdyn-setup}; mkdir -p "$REF" "$JL" "$WORK" "$ACC" "$MARK"
PYDYN_URL=${PYDYN_URL:-https://github.com/jrs28stand/pydyn}
DYNARE_SHA=88204354739547117b315e8fa3f8780a7570c576efd12f6a292f2a2468bb7a3c

st_apt() {
  apt-get update -q
  DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends \
    octave octave-dev octave-statistics octave-io octave-optim octave-control \
    gcc g++ gfortran libboost-dev libslicot-dev libslicot-pic libsuitesparse-dev liblapack-dev libblas-dev \
    flex libfl-dev bison meson pkgconf make ninja-build libmatio-dev curl xz-utils bzip2 patch
}

st_dynare() {
  cd "$REF"
  [ -f dynare_7.2.orig.tar.xz ] || curl -fLsO http://archive.ubuntu.com/ubuntu/pool/universe/d/dynare/dynare_7.2.orig.tar.xz
  echo "$DYNARE_SHA  dynare_7.2.orig.tar.xz" | sha256sum -c -
  rm -rf dynare-7.2; mkdir dynare-7.2; tar -xf dynare_7.2.orig.tar.xz -C dynare-7.2 --strip-components=1
  cd dynare-7.2
  # Octave 8.4 has no "datatypes" package; Dynare 7.2 refuses to start without it (dates only): a warning instead
  sed -i "s/^    error('You must install the \"datatypes\" package.*/    warning('datatypes package missing: datetime-dependent features unavailable')/" matlab/dynare_config.m
  meson setup -Dbuild_for=octave --buildtype=release build-octave
  meson compile -C build-octave
}

st_pp() {
  cd "$REF/dynare-7.2/preprocessor"
  rm -rf "$REF/pp-standalone"
  meson setup --buildtype=release "$REF/pp-standalone"
  meson compile -C "$REF/pp-standalone"
  test -x "$REF/pp-standalone/src/dynare-preprocessor"
}

st_julia() {
  mkdir -p "$JL/mm"; cd "$JL/mm"
  curl -sfLO https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.9.0-0.tar.bz2
  tar -xjf micromamba-2.9.0-0.tar.bz2
  MAMBA_ROOT_PREFIX=$JL/mamba ./bin/micromamba create -y -q -p "$JL/env" -c conda-forge "julia=1.12.7"
  cat > "$JL/env.sh" <<EOF
unset OPENBLAS_CORETYPE OPENBLAS_L2_SIZE        # cloud containers set these to an older processor type, which changes last digits and speed
export PATH=$JL/env/bin:\$PATH
export JULIA_PKG_USE_CLI_GIT=true
export JULIA_HEAP_SIZE_HINT=\${JDYN_TEST_HEAP:-1500M} GKSwstype=100
export DYNARE_SRC=$REF/dynare-7.2 JDYN_DYNARE_SRC=$REF/dynare-7.2
export DYNARE_PREPROCESSOR=$REF/pp-standalone/src/dynare-preprocessor
export JDYN_REF=$WORK/pydyn-latest/reference
export PYDYN_ACCEPT_TOOLS=$WORK/pydyn-latest/tools PYDYN_BENCH=$WORK/pydyn-latest/bench
export JDYN_ACCEPT_OVERRIDES=$WORK/pydyn-latest/tools/accept_ref_overrides.json
export PYDYN_ACCEPT_REF=$ACC/accept_ref
export JDYN_ACCEPT_REPLAY_DIR=$ACC/accept_ref_replay PYDYN_ACCEPT_REF_REPLAY=$ACC/accept_ref_replay
[ -f /root/.ccr/ca-bundle.crt ] && export JULIA_SSL_CA_ROOTS_PATH=/root/.ccr/ca-bundle.crt
true
EOF
  "$JL/env/bin/julia" --version
}

st_pydyn() {
  rm -rf "$WORK/pydyn-latest"
  git clone -q --single-branch "$PYDYN_URL" "$WORK/pydyn-latest"
  git -C "$WORK/pydyn-latest" log --oneline -1
}

st_refs() {
  local t; t=$(mktemp -d)
  git clone -q --depth 1 --single-branch -b accept-ref-octave "$PYDYN_URL" "$t/light"
  git clone -q --depth 1 --single-branch -b accept-ref-octave-large "$PYDYN_URL" "$t/large"
  cd "$ACC"
  cat "$t"/light/accept_ref_light.tar.gz.part* | tar xz
  cat "$t"/large/accept_ref_large.tar.gz.part* | tar xz
  tar xzf "$t/light/accept_ref_replay.tar.gz"; tar xzf "$t/light/accept_ref_tex.tar.gz"
  cp "$t"/light/{README.md,index.csv,heavy_not_included.txt} .
  rm -rf "$t"
}

st_swref() {
  cd "$WORK/pydyn-latest"
  python3 -c 'import scipy' 2>/dev/null || python3 -m pip install -q --break-system-packages numpy scipy
  local out="$ACC/sw_run"; mkdir -p "$out"
  python3 tools/accept_octave.py --src "$REF/dynare-7.2" --out "$out" --jobs 1 --only SW_2007_fmincon_parallel
  mkdir -p "$ACC/accept_ref/estimation/pct"
  cp "$out"/estimation/pct/SW_2007_fmincon_parallel.* "$ACC/accept_ref/estimation/pct/"
}

st_native() {
  export JDYN_BUILD_JOBS=$(nproc)
  # libjdyn_korder.so is tracked in the repository: keep that build, compile only when it is missing
  [ -f "$REPO/JDynCore/deps/korder/libjdyn_korder.so" ] || sh "$REPO/JDynCore/deps/korder/build.sh" "$REF/dynare-7.2"
  sh "$REPO/JDynCore/deps/korder/build_mex.sh" "$REF/dynare-7.2"
  sh "$REPO/JDynCore/deps/bytecode/build.sh" "$REF/dynare-7.2"
}

st_packages() {
  source "$JL/env.sh"; cd "$REPO"
  local pinned="$REPO/tools/setup/Manifest.toml" plots="$REPO/tools/setup/Manifest.plotsenv.toml"
  [ -f "$pinned" ] && cp "$pinned" Manifest.toml
  [ -f "$plots" ] && cp "$plots" test/plotsenv/Manifest.toml
  julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
  julia --project=test/plotsenv -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
  julia --project=. -e 'using JDyn; println("JDyn loads")'
}

[ $# -gt 0 ] || set -- apt dynare pp julia pydyn refs swref native packages
for s in "$@"; do
  if [ -f "$MARK/$s" ] && [ -z "$FORCE" ]; then echo "== $s: done already"; continue; fi
  t0=$(date +%s); echo "== $s: $(date +%T)"
  ( set -eo pipefail; "st_$s" )
  date > "$MARK/$s"; echo "== $s: finished in $(( $(date +%s) - t0 )) s"
done
