"""
JDynStart is the first package that JDyn loads: it keeps Julia's garbage collector off until JDyn is loaded. Everything read meanwhile is
compiled code that stays, so a collection frees nothing, and the ones Julia would run take about a quarter of the loading time. It is a package
of its own because code runs only after a package is read, and most of the time goes to reading JDynCore.
"""
module JDynStart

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

"Is JDyn being loaded in this process?"
loading_jdyn() = any(p -> p.name == "JDyn", keys(Base.package_locks))

function __init__()
    _TIMER[] = nothing
    (ccall(:jl_generating_output, Cint, ()) == 1 || Base.JLOptions().heap_size_hint > 0) && return
    isdefined(Base, :package_locks) && any(p -> p.name in ("JDyn", "JDynCore"), keys(Base.package_locks)) || return
    GC.enable(false)
    _TIMER[] = Timer(_ -> loaded!(), 60)            # for a load that fails halfway
    nothing
end

precompile(__init__, ()); precompile(loaded!, ()); precompile(loading_jdyn, ())
end
