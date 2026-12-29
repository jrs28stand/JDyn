# JDyn prebuilt binaries

Tarballs downloaded by `Pkg` through JDyn's `Artifacts.toml` (artifact `korder`): Dynare 7.2's k-order library with
JDyn's C API (`deps/korder/`), plus the OpenBLAS and runtime libraries it needs.
Built by `deps/korder/build.sh` (Linux, then relinked against conda-forge OpenBLAS with rpath `$ORIGIN`) and
`deps/korder/build_windows.sh` (cross-compiled with MinGW-w64 against conda-forge OpenBLAS), packaged by
`tools/make_korder_artifacts.jl`. Linux build needs glibc >= 2.38. Licences: Dynare GPL v3+; OpenBLAS BSD-3;
GCC runtime libraries GPL with the runtime exception; vcruntime140.dll Microsoft Visual C++ redistributable.
Do not rewrite this branch: published artifact URLs point at these files.

- `korder-7.2-2-x86_64-linux-gnu.tar.gz` (25 December 2026): only JDyn's C functions are visible (`deps/korder/export.map`). With version 1 the C++ runtime linked into
  the library was shared with Julia's own, and order 2 crashed under Julia 1.13. It also has `jdyn_korder_welfare`. Version 1 stays for older checkouts.
- `msbvar-7.2-1-x86_64-linux-gnu.tar.gz` (29 December 2026; artifact `msbvar`): Dynare 7.2's two programs for Markov-switching structural VARs,
  `ms_sbvar_create_init_file` and `ms_sbvar_command_line`, which JDyn runs for the `ms_*` commands. Sources: `contrib/ms-sbvar` and `mex/sources` of Dynare 7.2
  (https://www.dynare.org/release/source/dynare-7.2.tar.xz) with JDyn's `JDynCore/deps/msbvar` (`host.cc` and `stub/` in place of the MEX gateway); one line changed
  (the vector of the filtered probabilities had one element too few). Built on Ubuntu 24.04 (gcc 13.3) by
  `JDYN_MSBVAR_STATIC=1 JDYN_MSBVAR_OUT=<folder> JDynCore/deps/msbvar/build.sh <Dynare 7.2 source tree>`: `-O3 -DOCTAVE_MEX_FILE -DSTRUCTURED_COLUMN_MAJOR`,
  C as gnu17, C++ as gnu++20, linked with `-static` against glibc 2.39, libstdc++, libgfortran, libquadmath and the reference BLAS and LAPACK 3.12.0.
  Packaged by `tools/make_msbvar_artifact.jl`. They need nothing on the user's machine but an x86_64 Linux kernel (3.2 or later), no glibc version.
  Licence: GPL-3.0-or-later (Dynare; D. Waggoner, T. Zha, C. Sims, I. Karibzhanov); glibc LGPL-2.1-or-later; GCC runtime libraries GPL with the runtime
  exception (libquadmath LGPL-2.1-or-later); BLAS and LAPACK BSD.
