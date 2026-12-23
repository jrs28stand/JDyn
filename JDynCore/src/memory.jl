# Memory management for long-lived processes (docs/MEMSAVE.md).
#
#   JDyn.release!()      forget every model: caches, current workspace; full GC; return memory to the OS
#
# What runs by default (free: no measurable run-time cost):
#   - at the end of every dynare() call, `malloc_trim(0)` (glibc, at most once a second): returns freed heap pages to the OS.
#     Julia's GC frees objects but glibc keeps the pages; over a many-model process this is 0.4-0.7 GB of resident memory.
#   - workspaces are no longer kept alive by a global table (src/pf_functions.jl), so a dropped workspace, its model and the
#     generated code's IR are garbage collected.
# An opt-in `:efficient` mode (full GC + cache release after every dynare()) was measured and removed (Jacob, 2 Dec): it
# saved ~1% (759 vs 767 MB over 30 models) for +17 s per 32 models. Call `release!()` explicitly in long loops instead.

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
    clear_compiled_matlab!()
    nothing
end

"""
    release!()

Forget everything JDyn keeps between calls: the current workspace (`@dynare` / `to_workspace`), the solver caches, the
compiled models kept for reuse (`set_model_cache_size!`), the figures of the MATLAB-code graphics state; then collect garbage and return memory to the OS. Workspaces you still hold
in variables stay alive. For long loops over many models; compiled code is not freed (Julia never frees it).
"""
function release!()
    CURRENT[] = nothing
    clear_caches!()
    clear_model_cache!()
    GC.gc(true)
    trim_memory!()
    nothing
end

# called by dynare() when it returns
function _after_dynare!()
    _LU_KEPT[] = nothing
    time() - _LAST_TRIM[] > 1.0 && trim_memory!()
    nothing
end
