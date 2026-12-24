"""
JDynStart is the first package that JDyn loads, for two things that must come before the others:

- It keeps Julia's garbage collector off until JDyn is loaded. Everything read meanwhile is compiled code that stays, so a collection frees
  nothing, and the ones Julia would run take about a quarter of the loading time.
- It holds the compiled code of the methods of Julia's own Base that JDyn's runs need (`src/precompile_statements.txt`; tools/precompile makes
  the list). In the image of a package that depends on others Julia leaves such code out when one of the others knows the method.
"""
module JDynStart

include("statements.jl")

"This package's own compiled copies of methods of Julia's image (src/statements.jl)."
const _OWN = Core.CodeInstance[]
const _TIMER = Ref{Union{Nothing,Timer}}(nothing)

"Switch the collector on again (JDyn's `__init__`, or JDynCore's when it is loaded alone)."
function loaded!()
    t = _TIMER[]
    t === nothing && return
    _TIMER[] = nothing
    close(t)
    GC.enable(true)
    nothing
end

_late(::Timer) = loaded!()
"Is JDyn being loaded in this process?"
loading_jdyn() = any(p -> p.name == "JDyn", keys(Base.package_locks))

function __init__()
    _TIMER[] = nothing
    Statements.register!(_OWN)
    (ccall(:jl_generating_output, Cint, ()) == 1 || Base.JLOptions().heap_size_hint > 0) && return
    isdefined(Base, :package_locks) && any(p -> p.name in ("JDyn", "JDynCore"), keys(Base.package_locks)) || return
    GC.enable(false)
    _TIMER[] = Timer(_late, 60)                     # for a load that fails halfway
    nothing
end

precompile(__init__, ()); precompile(Statements.register!, (Vector{Core.CodeInstance},)); precompile(loaded!, ()); precompile(loading_jdyn, ())

module _PC end
const _STATEMENTS = joinpath(@__DIR__, "precompile_statements.txt")
include_dependency(_STATEMENTS)
let level = lowercase(get(ENV, "JDYN_PRECOMPILE_WORKLOAD", "estimation"))
    if ccall(:jl_generating_output, Cint, ()) == 1 && level in ("estimation", "full")
        Base.invokelatest(Statements.run, _PC, _STATEMENTS, "JDynStart", _OWN; full=level == "full")
        t = Timer(_late, 0.001); wait(t); sleep(0.01)              # the timer's own code
    end
end
end
