"""
JDyn: Dynare models in Julia, with the same `.mod` files as MATLAB/Octave Dynare.

This package is a thin wrapper: all of the code lives in `JDynCore` (subdirectory `JDynCore/` of the repository), which JDyn
loads, re-exports and forwards (every name of JDynCore, exported or not, is also reachable as `JDyn.<name>`). The wrapper exists
for its install-time compilation, which is spread over three packages because Julia compiles each in one process: JDynCore (loading and
solving a small model at order 1), JDynWarm (first half of the list of compiled methods) and JDyn (second half). They compile one after the
other, and an install needs as much memory as the largest of the three (docs/BUILD_PERF.md, sections 10 and 11; tools/precompile/README.md).
"""
module JDyn

import JDynStart
using JDynCore
import JDynWarm          # compiled code only (the first half of the statements below)
# the same `using`s as JDynCore, so that names it gets from them (`JDyn.lu`, `JDyn.I`) resolve here too
using LinearAlgebra, SparseArrays, Printf, Logging, Random
using LinearAlgebra: lu, issuccess, schur, ordschur!, qr, UpperTriangular, opnorm, pinv

# Re-export JDynCore's exports; forward every other name so that `JDyn.<internal>` (tests, docs, extensions) keeps working. The
# forwarded names (including the modules and names JDynCore imports, as `JDyn.Random`, `JDyn.SpecialFunctions`) are imported bindings: `JDyn.x` is `JDynCore.x` (the same function, type, constant or global).
let skip = (:JDynCore, :eval, :include, :__init__, :JDynStart)
    exported = [n for n in names(JDynCore) if !(n in skip)]
    allnames = [n for n in names(JDynCore; all=true, imported=true) if !(n in skip) && !startswith(String(n), "#") && !occursin("##", String(n))]
    Core.eval(JDyn, Expr(:import, Expr(:(:), Expr(:., :JDynCore), [Expr(:., n) for n in allnames]...)))
    Core.eval(JDyn, Expr(:export, exported...))
end

# The specializations that dynare() compiles by runtime dispatch over a corpus of Dynare's test files (tools/precompile), named explicitly,
# because only those are kept in an image: the first half in JDynWarm, the second here.
module _PC end
const _OWN = Core.CodeInstance[]                                 # compiled copies of methods of earlier images (JDynStart's statements.jl)
const _STATEMENTS = joinpath(@__DIR__, "precompile_statements.txt")
include_dependency(_STATEMENTS)

if ccall(:jl_generating_output, Cint, ()) == 1 && JDynCore._precompile_level() in ("estimation", "full")
    Base.invokelatest(JDynCore.Statements.run, _PC, _STATEMENTS, "JDyn", _OWN; full=JDynCore._precompile_level() == "full")
    precompile(JDynCore._estimation!, (JDynCore.DynareWorkspace, Dict{String,Any}, Vector{String}, Nothing, Int, typeof((;))))
end

__init__() = (JDynCore.Statements.register!(_OWN); JDynStart.loaded!())

end
