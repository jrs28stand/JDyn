# Memory management for long-lived processes (docs/MEMSAVE.md).
#
#   JDyn.set_performance_mode!(:default | :efficient)     env JDYN_PERFORMANCE_MODE=efficient
#   JDyn.release!()                                       forget every model: caches, current workspace; full GC; return memory to the OS
#
# What runs by default (free: no measurable run-time cost):
#   - at the end of every dynare() call, `malloc_trim(0)` (glibc, at most once a second): returns freed heap pages to the OS.
#     Julia's GC frees objects but glibc keeps the pages; over a many-model process this is 0.4-0.7 GB of resident memory.
#   - workspaces are no longer kept alive by a global table (src/pf_functions.jl), so a dropped workspace, its model and the
#     generated code's IR are garbage collected.
# :efficient adds a full collection after every dynare() call (about 0.3-0.5 s per call in a process holding 1 GB of live data) and
# releases the caches of the last solves (k-order results, cubature tables): for loops over very many models.

"The performance mode: `:default` or `:efficient` (`JDyn.set_performance_mode!`, env `JDYN_PERFORMANCE_MODE`)."
const PERFORMANCE_MODE = Ref{Symbol}(:default)

const _PERFORMANCE_MODES = (:default, :efficient)

function _check_performance_mode(m)
    s = Symbol(lowercase(String(m)))
    s in _PERFORMANCE_MODES || throw(ArgumentError("performance mode must be one of $(join(repr.(_PERFORMANCE_MODES), ", ")), not $(repr(m))"))
    s
end

"""
    set_performance_mode!(mode) -> Symbol

`:default` (resident memory is trimmed after each `dynare()`; no run-time cost) or `:efficient` (memory first: also a full
garbage collection and the release of the solver caches after each `dynare()`). Also set by the environment variable
`JDYN_PERFORMANCE_MODE` when JDyn is loaded. Results are identical in both modes.
"""
function set_performance_mode!(mode)
    PERFORMANCE_MODE[] = _check_performance_mode(mode)
end

_init_performance_mode!() = (m = get(ENV, "JDYN_PERFORMANCE_MODE", ""); isempty(m) || set_performance_mode!(m); nothing)

const _LAST_TRIM = Ref(0.0)

"Return freed heap pages to the operating system (glibc only; a no-op elsewhere). Returns whether it ran."
function trim_memory!()
    Sys.islinux() || return false
    try
        ccall(:malloc_trim, Cint, (Cint,), 0)
        _LAST_TRIM[] = time()
        return true
    catch
        return false
    end
end

"Drop the caches that hold results of earlier solves (they are keyed by model contents, not by workspace)."
function clear_caches!()
    empty!(_KORDER_CACHE)
    empty!(_QMC_CACHE)
    empty!(_CUB_DIAG_CACHE)
    _LD_CACHE[] = nothing
    nothing
end

"""
    release!()

Forget everything JDyn keeps between calls: the current workspace (`@dynare` / `to_workspace`), the solver caches, the
figures of the MATLAB-code graphics state; then collect garbage and return memory to the OS. Workspaces you still hold
in variables stay alive. For long loops over many models; compiled code is not freed (Julia never frees it).
"""
function release!()
    CURRENT[] = nothing
    clear_caches!()
    GC.gc(true)
    trim_memory!()
    nothing
end

# called by dynare() when it returns
function _after_dynare!()
    if PERFORMANCE_MODE[] === :efficient
        clear_caches!()
        GC.gc()
        trim_memory!()
    elseif time() - _LAST_TRIM[] > 1.0
        trim_memory!()
    end
    nothing
end
