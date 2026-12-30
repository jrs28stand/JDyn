# When Julia runs its full garbage collections.
#
# Julia's collector is generational: most collections look only at new objects, and a full one is run when the objects kept since the last one
# exceed 15% of the heap. A full collection also walks every object of the loaded packages, which for JDyn costs 0.3 to 0.6 seconds however
# small the heap is, and on a heap of 100 MB the 15% are reached every few collections: up to half of the time of a run. So the full ones wait
# here until the memory in use has grown by a fixed amount since the last (500 MB, or a sixteenth of the machine's memory if that is less); the
# ordinary collections go on as always. A callback after every collection keeps the account. Nothing is changed when the user has set
# `--heap-size-hint`, or in a Julia without the (exported but undocumented) switch.
#
# `JDYN_FULL_GC_MB=<n>` (read when JDyn is loaded) sets the amount; 0 leaves Julia's own rule.

const _GC_SWITCH = Ref{Ptr{Cvoid}}(C_NULL)
const _GC_GROWTH = Ref{Int}(0)
const _GC_FULLS = Ref{Int}(0)        # full collections when the account was last closed
const _GC_BASE = Ref{Int}(0)         # memory in use then

_gc_auto_full(on::Bool) = (ccall(_GC_SWITCH[], Cint, (Cint,), on); nothing)

# called by Julia after every collection (no allocation here)
function _gc_after(::Cint)::Cvoid
    n, live = Int(Base.gc_num().full_sweep), Int(Base.gc_live_bytes())
    if n != _GC_FULLS[]
        _GC_FULLS[] = n; _GC_BASE[] = live
        _gc_auto_full(false)
    elseif live - _GC_BASE[] > _GC_GROWTH[]
        _gc_auto_full(true)
    end
    nothing
end

"""
    set_full_gc_growth!(mb)

Let the memory in use grow by `mb` MB between two full garbage collections (default 500, or a sixteenth of the machine's memory if that is less;
`JDYN_FULL_GC_MB` sets it when JDyn is loaded). `0` gives back Julia's own rule.
"""
function set_full_gc_growth!(mb::Integer)
    _GC_SWITCH[] == C_NULL && return nothing
    cb = @cfunction(_gc_after, Cvoid, (Cint,))
    ccall(:jl_gc_set_cb_post_gc, Cvoid, (Ptr{Cvoid}, Cint), cb, mb > 0)
    _GC_GROWTH[] = Int(mb) * 10^6
    _GC_FULLS[] = Int(Base.gc_num().full_sweep); _GC_BASE[] = Int(Base.gc_live_bytes())
    _gc_auto_full(mb <= 0)
    nothing
end

function _init_gc!()
    JDynStart.loading_jdyn() || JDynStart.loaded!()
    _GC_SWITCH[] = something(Libdl.dlsym(Libdl.dlopen("libjulia-internal"; throw_error=false), :jl_gc_enable_auto_full_collection; throw_error=false), C_NULL)
    (ccall(:jl_generating_output, Cint, ()) == 1 || Base.JLOptions().heap_size_hint > 0) && return
    mb = something(tryparse(Int, get(ENV, "JDYN_FULL_GC_MB", "")), min(500, Int(Sys.total_memory() ÷ 16 ÷ 10^6)))
    mb > 0 || return
    set_full_gc_growth!(mb)
    nothing
end

const _HINT_SAID = Ref(false)
"Say once in a session, at its first likelihood, that `--heap-size-hint` makes every evaluation slower (a user lost a third of the run time to it)."
@noinline function _heap_hint_notice()
    _HINT_SAID[] = true
    Base.JLOptions().heap_size_hint > 0 && !octave_exact() || return
    @warn "Julia was started with --heap-size-hint: near that size it collects garbage all the time, which can take a third of the time of an estimation, and JDyn leaves " *
          "the collector's settings alone. Start Julia without it unless memory is short."
    nothing
end
