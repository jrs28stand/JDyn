# Package the prebuilt programs of the Markov-switching VARs as a Julia artifact and bind it in JDynCore/Artifacts.toml.
#   JDYN_MSBVAR_STATIC=1 JDYN_MSBVAR_OUT=<stage dir> JDynCore/deps/msbvar/build.sh <Dynare 7.2 source tree>
#   julia tools/make_msbvar_artifact.jl <version> <stage dir> <outdir>
# The tarball in <outdir> goes on the `binaries` branch of the JDyn repository (download URL below), whose README says what is in it.
using Pkg.Artifacts, Pkg.BinaryPlatforms
ver, stage, out = ARGS
mkpath(out)
note = """
Dynare 7.2's programs for Markov-switching structural VARs, built for JDyn (https://github.com/jrs28stand/JDyn), x86_64 Linux.
Licence: GNU General Public License, version 3 or later (https://www.gnu.org/licenses/gpl-3.0.html); no warranty.
Sources: contrib/ms-sbvar and mex/sources of Dynare 7.2 (https://www.dynare.org/release/source/dynare-7.2.tar.xz; D. Waggoner, T. Zha, C. Sims, I. Karibzhanov and
the Dynare Team) and JDynCore/deps/msbvar of JDyn (build.sh, which holds the flags and the one line changed, host.cc and stub/).
Linked statically with the GNU C and C++ libraries, libgfortran, libquadmath (LGPL; GPL with the runtime exception) and the reference BLAS and LAPACK 3.12.0
(BSD, netlib.org).
"""
h = create_artifact() do art
    for f in ("ms_sbvar_create_init_file", "ms_sbvar_command_line")
        cp(joinpath(stage, f), joinpath(art, f)); chmod(joinpath(art, f), 0o755)
    end
    write(joinpath(art, "README"), note); chmod(joinpath(art, "README"), 0o644)
end
name = "msbvar-$ver-x86_64-linux-gnu.tar.gz"
sha = archive_artifact(h, joinpath(out, name))
bind_artifact!(joinpath(@__DIR__, "..", "JDynCore", "Artifacts.toml"), "msbvar", h; platform=Platform("x86_64", "linux"; libc="glibc"),
               download_info=[("https://github.com/jrs28stand/JDyn/raw/binaries/$name", sha)], lazy=true, force=true)
println(name, "  ", filesize(joinpath(out, name)), " bytes  tree ", bytes2hex(h.bytes), "  sha256 ", sha)
