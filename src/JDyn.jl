"""
JDyn: Dynare models in Julia, with the same `.mod` files as MATLAB/Octave Dynare.

This package is a thin wrapper: all of the code lives in `JDynCore` (subdirectory `JDynCore/` of the repository), which JDyn
loads, re-exports and forwards (every name of JDynCore, exported or not, is also reachable as `JDyn.<name>`). The wrapper exists
to be precompiled in a process of its own: JDynCore's image holds the order-1 workload, JDyn's image the estimation workload,
so the two compile one after the other and the peak resident memory of an install is the larger of the two steps
(docs/BUILD_PERF.md, section 10).
"""
module JDyn

using JDynCore
# the same `using`s as JDynCore, so that names it gets from them (`JDyn.lu`, `JDyn.I`) resolve here too
using LinearAlgebra, SparseArrays, Printf, Logging, Random
using LinearAlgebra: lu, issuccess, schur, ordschur!, qr, UpperTriangular, opnorm, pinv

# The second precompile workload model (the estimation step's e.mod) is loaded into a module of this package: while a package is
# precompiled, a model may only be evaluated into modules of that package.
module _WorkloadModelE end

# Re-export JDynCore's exports; forward every other name so that `JDyn.<internal>` (tests, docs, extensions) keeps working. The
# forwarded names (including the modules and names JDynCore imports, as `JDyn.Random`, `JDyn.SpecialFunctions`) are imported bindings: `JDyn.x` is `JDynCore.x` (the same function, type, constant or global).
let skip = (:JDynCore, :eval, :include, :__init__)
    exported = [n for n in names(JDynCore) if !(n in skip)]
    allnames = [n for n in names(JDynCore; all=true, imported=true) if !(n in skip) && !startswith(String(n), "#") && !occursin("##", String(n))]
    Core.eval(JDyn, Expr(:import, Expr(:(:), Expr(:., :JDynCore), [Expr(:., n) for n in allnames]...)))
    Core.eval(JDyn, Expr(:export, exported...))
end

# The estimation workload (and "full": order 2) on top of the precompiled JDynCore; "order1" and "none" add nothing here.
# Julia keeps in a package image the specializations of ANOTHER package's methods only if they were inferred statically from this
# package's own code or named in a `precompile` call; specializations compiled by runtime dispatch (dynare() reaches almost everything
# that way, and through `Base.invokelatest` at the statement chain) are dropped. So the workload function below belongs to this
# package, and src/precompile_statements.txt lists the concrete specializations the workload compiles at run time
# (tools/split/gen_statements.jl writes it). Measured in docs/BUILD_PERF.md, section 10.
function _estimation_workload(level::String)
    fx = JDynCore._precompile_fixture()
    JDynCore._WORKLOAD_MODULE_OVERRIDE[] = _WorkloadModelE      # the generated model functions go into a module of this package
    try
        Logging.with_logger(Logging.NullLogger()) do
            if level == "full"
                ws = JDynCore.dynare(joinpath(fx, "w.mod"); output="second", _json_dir=joinpath(fx, "w", "model", "json"))
                JDynCore.set_param_value!(ws, "rho", 0.8)
                JDynCore.stoch_simul!(ws; order=2, irf=5, periods=300)
            end
            mktempdir() do d
                for f in ("e.mod", "e_data.m"); cp(joinpath(fx, f), joinpath(d, f)); end
                # the model's generated files stay in the fixture: files included from a deleted temp dir would make the image stale
                JDynCore.dynare(joinpath(d, "e.mod"); output="second", _json_dir=joinpath(fx, "e", "model", "json"))
            end
        end
    catch e
        @warn "JDyn precompile workload (estimation step) failed" exception=(e, catch_backtrace())
    finally
        JDynCore._WORKLOAD_MODULE_OVERRIDE[] = nothing
    end
    nothing
end

# The specializations the estimation workload compiles by runtime dispatch (src/precompile_statements.txt, written by
# tools/split/gen_statements.jl): named explicitly, because only those are kept in this image.
module _PC end
const _STATEMENTS = joinpath(@__DIR__, "precompile_statements.txt")
include_dependency(_STATEMENTS)
function _precompile_statements()
    for (id, m) in Base.loaded_modules
        nm = Symbol(id.name)
        nm in (:Base, :Core, :Main) || isdefined(_PC, nm) || Core.eval(_PC, :(const $nm = $m))
    end
    ok = bad = 0
    for l in eachline(_STATEMENTS)
        try
            Core.eval(_PC, Meta.parse(l)) === true ? (ok += 1) : (bad += 1)
        catch
            bad += 1
        end
    end
    bad > 0 && println(stderr, "JDyn precompile: ", bad, " of ", ok + bad, " statements of src/precompile_statements.txt do not apply (regenerate with tools/split/gen_statements.jl)")
end

if ccall(:jl_generating_output, Cint, ()) == 1 && JDynCore._precompile_level() in ("estimation", "full")
    Base.invokelatest(_precompile_statements)
    precompile(JDynCore._estimation!, (JDynCore.DynareWorkspace, Dict{String,Any}, Vector{String}, Nothing, Int, typeof((;))))
    Base.invokelatest(_estimation_workload, JDynCore._precompile_level())
end

end
