# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# The preprocessor's Julia functions of a model (residuals, derivatives) without compiling them.
#
# Julia compiles a function at its first call: about 0.1 ms for each operation in it, so several seconds for the derivatives of a medium-sized model,
# which `stoch_simul` calls once. Their code is a list of assignments of arithmetic expressions, so it is translated here into a list of
# instructions for a small register machine (`TapeOp`), which runs at 2 to 3 ns an operation (compiled code: about 0.5). A function that
# has been called often (`TAPE_CALLS`) is compiled as before. The operations are the ones of the compiled code in the same order: the same
# bits (test/test_tape.jl). A function with anything else in it (comparisons, unknown functions) is compiled at its first call.

struct TapeOp
    op::Int32
    dst::Int32                 # a place: base << 28 | index (1-based); see _TAPE_BASES
    a::Int32
    b::Int32
    c::Int32
end
"Bases of a place: 0 registers, 1 constants, 2 T, 3 the output, 4 y, 5 x, 6 params, 7 steady_state."
const _TAPE_BASES = Dict{Symbol,Int32}(:T => 2, :y => 4, :x => 5, :params => 6, :steady_state => 7)

const TAPE_CALLS = Ref(20_000)                       # calls before a function is compiled; 0: compile at the first call

"The module's elementary functions (`MODEL_ARITH_DEFS`, `RUNTIME_DEFS`) for Float64 arguments."
module _TapeFns end

const _TAPE_OPS = Dict{Tuple{Symbol,Int},Int32}((:+, 2) => 1, (:-, 2) => 2, (:*, 2) => 3, (:/, 2) => 4, (:^, 2) => 5, (:-, 1) => 6, (:exp, 1) => 7, (:log, 1) => 8,
    (:sqrt, 1) => 9, (:get_power_deriv, 3) => 10, (:abs, 1) => 11, (:max, 2) => 12, (:min, 2) => 13, (:normcdf, 1) => 14, (:normcdf, 3) => 15, (:normpdf, 1) => 16,
    (:normpdf, 3) => 17, (:erf, 1) => 18, (:erfc, 1) => 19, (:ln, 1) => 8, (:cbrt, 1) => 20, (:sin, 1) => 21, (:cos, 1) => 22, (:tan, 1) => 23, (:asin, 1) => 24,
    (:acos, 1) => 25, (:atan, 1) => 26, (:sinh, 1) => 27, (:cosh, 1) => 28, (:tanh, 1) => 29, (:asinh, 1) => 30, (:acosh, 1) => 31, (:atanh, 1) => 32,
    (:_mexp, 1) => 7, (:_mlog, 1) => 8, (:_pow, 2) => 33, (:_bf_get_power_deriv, 3) => 34)          # the block functions' names (block_compile.jl)
const _TAPE_MOV = Int32(0)

struct _NoTape <: Exception end

"One function's instructions; `checks` are its @assert lines (base, `==`?, length)."
struct Tape
    ops::Vector{TapeOp}
    consts::Vector{Float64}
    nreg::Int
    checks::Vector{Tuple{Int32,Bool,Int}}
    has_out::Bool
    has_ss::Bool
end

"""
A generated function of a model: callable as the compiled function, which it makes when needed. `call` counts the calls; `native` is the compiled
function once there is one.
"""
mutable struct ModelFunction <: Function
    name::Symbol
    mod::Module
    ex::Any                                         # its definition, evaluated in `mod` when it has to be compiled
    tape::Union{Nothing,Tape}
    first::Union{Nothing,ModelFunction}             # the function it begins with a call of
    calls::Int
    native::Union{Nothing,Function}
    regs::Vector{Vector{Float64}}                   # work registers, one vector a thread
end

# ---------------------------------------------------------------------- translation
mutable struct _TapeBuilder
    ops::Vector{TapeOp}
    consts::Vector{Float64}
    cidx::Dict{UInt64,Int32}
    out::Symbol                                     # name of the output argument
    nreg::Int
end
_place(base::Integer, i::Integer) = (0 < i < (1 << 28) || throw(_NoTape()); (Int32(base) << 28) | Int32(i))
function _tape_const!(b::_TapeBuilder, v::Real)
    x = Float64(v)
    k = get!(b.cidx, reinterpret(UInt64, x)) do
        push!(b.consts, x); Int32(length(b.consts))
    end
    _place(1, k)
end

"An operand: a number (constants are folded with their Julia types, as the compiler does) or a place. `d`: the next free register."
function _tape_value!(b::_TapeBuilder, @nospecialize(ex), d::Int)::Union{Int,Float64,Int32}
    ex isa Int && return ex
    ex isa Float64 && return ex
    ex isa Expr || throw(_NoTape())
    if ex.head === :ref
        length(ex.args) == 2 && ex.args[1] isa Symbol && ex.args[2] isa Int || throw(_NoTape())
        base = ex.args[1] === b.out ? Int32(3) : get(_TAPE_BASES, ex.args[1]::Symbol, Int32(0))
        base == 0 && throw(_NoTape())
        return _place(base, ex.args[2]::Int)
    end
    if ex.head === :block                          # parentheses with a line number
        A = filter(a -> !(a isa LineNumberNode), ex.args)
        length(A) == 1 || throw(_NoTape())
        return _tape_value!(b, A[1], d)
    end
    ex.head === :call && ex.args[1] isa Union{Symbol,GlobalRef} || throw(_NoTape())
    f0, n = ex.args[1], length(ex.args) - 1
    f = f0 isa GlobalRef ? f0.name : f0::Symbol
    if n > 2 && (f === :+ || f === :*)             # a + b + c is (a + b) + c
        v = _tape_value!(b, ex.args[2], d)
        for i in 3:n+1
            v = _tape_apply!(b, f, d, v, _tape_value!(b, ex.args[i], d + (v isa Int32 && _isreg(v))))
        end
        return v
    end
    1 <= n <= 3 || throw(_NoTape())
    n == 1 && f === :+ && return _tape_value!(b, ex.args[2], d)
    e = d
    A = ntuple(n) do i
        v = _tape_value!(b, ex.args[i+1], e)
        v isa Int32 && _isreg(v) && (e += 1)
        v
    end
    _tape_apply!(b, f, d, A...)
end
_isreg(p::Int32) = (p >> 28) == 0
function _tape_apply!(b::_TapeBuilder, f::Symbol, d::Int, A::Vararg{Union{Int,Float64,Int32}})
    op = get(_TAPE_OPS, (f, length(A)), Int32(-1))
    op == -1 && throw(_NoTape())
    if all(v -> !(v isa Int32), A) && op in (1, 2, 3, 4, 6)
        g = op == 1 ? (+) : op == 2 || op == 6 ? (-) : op == 3 ? (*) : (/)
        return g(A...)::Union{Int,Float64}
    end
    (f === :get_power_deriv || f === :_bf_get_power_deriv) && !(A[3] isa Int) && throw(_NoTape())
    p = map(v -> v isa Int32 ? v : _tape_const!(b, v), A)
    b.nreg = max(b.nreg, d)
    dst = _place(0, d)
    push!(b.ops, TapeOp(op, dst, p[1], length(p) > 1 ? p[2] : Int32(0), length(p) > 2 ? p[3] : Int32(0)))
    dst
end

"The instruction(s) of `ref = ex`, into the place `dst`."
function _tape_assign!(b::_TapeBuilder, dst::Int32, @nospecialize(ex))
    v = _tape_value!(b, ex, 1)
    if v isa Int32 && _isreg(v)               # the last instruction writes the result
        o = b.ops[end]
        b.ops[end] = TapeOp(o.op, dst, o.a, o.b, o.c)
    else
        push!(b.ops, TapeOp(_TAPE_MOV, dst, v isa Int32 ? v : _tape_const!(b, v), 0, 0))
    end
end

"""
The instructions of a list of assignments `name[i] = expression` of a block function, or nothing. One of `residual` and `g1_v` can take part (as the output);
lengths are checked by the caller.
"""
function _tape_assignments(body::Vector{Any})
    out = :residual
    any(s -> s.args[1].args[1] === :g1_v, body) && (out = :g1_v)
    b = _TapeBuilder(TapeOp[], Float64[], Dict{UInt64,Int32}(), out, 0)
    try
        for s in body
            l = s.args[1]::Expr
            nm = l.args[1]::Symbol
            base = nm === out ? Int32(3) : nm === :T || nm === :y ? _TAPE_BASES[nm] : throw(_NoTape())
            _tape_assign!(b, _place(base, l.args[2]::Int), s.args[2])
        end
    catch e
        e isa Union{_NoTape,KeyError} || rethrow()
        return nothing
    end
    Tape(b.ops, b.consts, b.nreg, Tuple{Int32,Bool,Int}[], true, true), out
end

"The instructions of a parsed `function ... end`, or nothing."
function _tape(@nospecialize(ex))
    ex isa Expr && ex.head === :function || return nothing
    args = Symbol[]
    for a in ex.args[1].args[2:end]
        push!(args, a isa Symbol ? a : a isa Expr && a.head === :(::) ? a.args[1] : return nothing)
    end
    std = (:T, :y, :x, :params, :steady_state)
    has_out = length(args) >= 2 && !(args[2] in std)
    out = has_out ? args[2] : Symbol("#none")
    rest = has_out ? args[[1; 3:end]] : args
    has_ss = length(rest) == 5
    rest == collect(has_ss ? std : std[1:4]) || return nothing
    b = _TapeBuilder(TapeOp[], Float64[], Dict{UInt64,Int32}(), out, 0)
    checks, first = Tuple{Int32,Bool,Int}[], Ref{Union{Nothing,Symbol}}(nothing)
    function statement(s)
        s isa LineNumberNode && return
        s isa Expr || (s === nothing || s === :nothing ? (return) : throw(_NoTape()))
        if s.head === :block
            foreach(statement, s.args)
        elseif s.head === :macrocall && s.args[1] === Symbol("@inbounds")
            foreach(statement, s.args[3:end])
        elseif s.head === :macrocall && s.args[1] === Symbol("@assert")
            c = s.args[3]
            c isa Expr && c.head === :call && c.args[1] in (:(>=), :(==)) && c.args[3] isa Int && c.args[2] isa Expr && c.args[2].args[1] === :length || throw(_NoTape())
            nm = c.args[2].args[2]
            push!(checks, (nm === out ? Int32(3) : _TAPE_BASES[nm], c.args[1] === :(==), c.args[3]))
        elseif s.head === :(=)
            l = s.args[1]
            l isa Expr && l.head === :ref && l.args[2] isa Int && (l.args[1] === out || l.args[1] === :T) || throw(_NoTape())
            dst = _place(l.args[1] === out ? 3 : 2, l.args[2]::Int)
            _tape_assign!(b, dst, s.args[2])
        elseif s.head === :call && s.args[1] isa Symbol && endswith(String(s.args[1]), "TT!") && isempty(b.ops) && first[] === nothing
            s.args[2:end] == args || throw(_NoTape())
            first[] = s.args[1]
        elseif s.head === :return
            length(s.args) == 1 && (s.args[1] === nothing || s.args[1] === :nothing) || throw(_NoTape())
        else
            throw(_NoTape())
        end
    end
    try
        statement(ex.args[2])
    catch e
        e isa Union{_NoTape,KeyError} || rethrow()
        return nothing
    end
    Tape(b.ops, b.consts, b.nreg, checks, has_out, has_ss)
end

# ---------------------------------------------------------------------- running it
@noinline _tape_call1(op::Int32, a::Float64) = (F = _TapeFns;
    op == 9 ? sqrt(a) : op == 11 ? abs(a) : op == 14 ? F.normcdf(a) : op == 16 ? F.normpdf(a) : op == 18 ? F.erf(a) : op == 19 ? F.erfc(a) : op == 20 ? F.cbrt(a) :
    op == 21 ? F.sin(a) : op == 22 ? F.cos(a) : op == 23 ? F.tan(a) : op == 24 ? F.asin(a) : op == 25 ? F.acos(a) : op == 26 ? F.atan(a) : op == 27 ? F.sinh(a) :
    op == 28 ? F.cosh(a) : op == 29 ? F.tanh(a) : op == 30 ? F.asinh(a) : op == 31 ? F.acosh(a) : F.atanh(a))::Float64
@noinline _tape_call3(op::Int32, a::Float64, b::Float64, c::Float64) = (F = _TapeFns;
    op == 10 ? Float64(F.get_power_deriv(a, b, Int(c))) : op == 34 ? Float64(_bf_get_power_deriv(a, b, Int(c))) : op == 15 ? F.normcdf(a, b, c) : F.normpdf(a, b, c))::Float64

@noinline _tape_pow(a::Float64, b::Float64) = Float64(_pow(a, b))          # refuses a complex result

function _run_tape!(t::Tape, P::NTuple{8,Ptr{Float64}})
    @inline at(p::Int32) = unsafe_load(@inbounds(P[(p>>28)+1]), p & 0x0fffffff)
    ops = t.ops
    @inbounds for i in eachindex(ops)
        o = ops[i]
        a, k = at(o.a), o.op
        r = if k == 3
            a * at(o.b)
        elseif k == 1
            a + at(o.b)
        elseif k == 2
            a - at(o.b)
        elseif k == 4
            a / at(o.b)
        elseif k == 6
            -a
        elseif k == 0
            a
        elseif k == 5
            _mpow(a, at(o.b))
        elseif k == 7
            _mexp(a)
        elseif k == 8
            _mlog(a)
        elseif k == 12
            _TapeFns.max(a, at(o.b))::Float64
        elseif k == 13
            _TapeFns.min(a, at(o.b))::Float64
        elseif k == 33
            _tape_pow(a, at(o.b))
        elseif k == 10 || k == 15 || k == 17 || k == 34
            _tape_call3(k, a, at(o.b), at(o.c))
        else
            _tape_call1(k, a)
        end
        unsafe_store!(P[(o.dst>>28)+1], r, o.dst & 0x0fffffff)
    end
    nothing
end

"Whether the arguments have the lengths that the function asserts and that its instructions reach."
function _tape_fits(t::Tape, L::NTuple{8,Int})
    for (base, eq, n) in t.checks
        l = L[base+1]
        (eq ? l == n : l >= n) || return false
    end
    true
end

const _TV = Vector{Float64}
const _NOV = Float64[]
function _tape_run(f::ModelFunction, T::_TV, out::_TV, y::_TV, x::_TV, p::_TV, ss::_TV)
    t = f.tape::Tape
    _tape_fits(t, (0, 0, length(T), length(out), length(y), length(x), length(p), length(ss))) || return false
    if f.first !== nothing
        _tape_run(f.first::ModelFunction, T, _NOV, y, x, p, ss) || return false
    end
    tid = Threads.threadid()
    regs = tid <= length(f.regs) ? f.regs[tid] : zeros(t.nreg)          # (no task switch below: a thread's registers are its own)
    GC.@preserve regs t T out y x p ss begin
        _run_tape!(t, (pointer(regs), pointer(t.consts), pointer(T), pointer(out), pointer(y), pointer(x), pointer(p), pointer(ss)))
    end
    true
end

const _NATIVE_LOCK = ReentrantLock()
"The compiled function."
function _native!(f::ModelFunction)
    f.native === nothing || return f.native::Function
    lock(_NATIVE_LOCK) do                                  # chains in several threads reach the count of calls together
        f.first === nothing || _native!(f.first::ModelFunction)
        if !Base.invokelatest(isdefined, f.mod, f.name)
            Core.eval(f.mod, f.ex)
        end
        f.native = Base.invokelatest(getfield, f.mod, f.name)::Function
    end
end
"The function to call in a loop: the compiled one if there is one."
_direct(f::ModelFunction) = f.native === nothing ? f : f.native::Function
_direct(f) = f

@inline function _use_tape(f::ModelFunction)
    f.native === nothing && f.tape !== nothing || return false
    (f.calls += 1) <= TAPE_CALLS[]
end
function (f::ModelFunction)(T::_TV, a::_TV, b::_TV, c::_TV)                       # static TT
    _use_tape(f) && !f.tape.has_out && !f.tape.has_ss && _tape_run(f, T, _NOV, a, b, c, _NOV) && return nothing
    Base.invokelatest(_native!(f), T, a, b, c)
end
function (f::ModelFunction)(T::_TV, a::_TV, b::_TV, c::_TV, d::_TV)               # dynamic TT, static
    if _use_tape(f)
        t = f.tape::Tape
        (t.has_out ? !t.has_ss && _tape_run(f, T, a, b, c, d, _NOV) : t.has_ss && _tape_run(f, T, _NOV, a, b, c, d)) && return nothing
    end
    Base.invokelatest(_native!(f), T, a, b, c, d)
end
function (f::ModelFunction)(T::_TV, a::_TV, b::_TV, c::_TV, d::_TV, e::_TV)       # dynamic
    _use_tape(f) && f.tape.has_out && f.tape.has_ss && _tape_run(f, T, a, b, c, d, e) && return nothing
    Base.invokelatest(_native!(f), T, a, b, c, d, e)
end
(f::ModelFunction)(args...) = Base.invokelatest(_native!(f), args...)              # dual numbers, views, complex numbers

"""
The functions defined in the text of a generated file, by name: `ModelFunction`s put into `fns`. `mapexpr`: applied to each expression, as `include` does.
"""
function _model_functions!(fns::Dict{Symbol,ModelFunction}, mapexpr, mod::Module, text::String, path::String)
    ex = Meta.parseall(text; filename=path)
    for s in ex.args
        s isa Expr || continue
        s.head in (:error, :incomplete) && return false
        s.head === :function && s.args[1] isa Expr && s.args[1].head === :call && s.args[1].args[1] isa Symbol || return false
    end
    for s in ex.args
        s isa Expr || continue
        s = mapexpr(s)
        name = s.args[1].args[1]::Symbol
        t = _tape(s)
        fns[name] = ModelFunction(name, mod, s, t, nothing, 0, nothing, t === nothing ? _TV[] : [zeros(max(t.nreg, 1)) for _ in 1:Threads.maxthreadid()])
    end
    true
end
"The `...TT!` function that a generated function calls, if any."
function _calls_tt(@nospecialize(ex))
    ex isa Expr || return nothing
    ex.head === :call && ex.args[1] isa Symbol && endswith(String(ex.args[1]), "TT!") && return ex.args[1]::Symbol
    ex.head === :(=) && return nothing
    for a in ex.args
        n = _calls_tt(a)
        n === nothing || return n
    end
    nothing
end
"Connect the functions that begin with a call of another one; where that has no instructions, neither has the function."
function _link_model_functions!(fns::Dict{Symbol,ModelFunction})
    done = Set{Symbol}()
    function link(f)
        f.name in done && return
        push!(done, f.name)
        nm = _calls_tt(f.ex.args[2])
        nm === nothing && return
        g = get(fns, nm, nothing)
        g === nothing && (f.tape = nothing; return)
        link(g)
        f.first = g
        g.tape === nothing && (f.tape = nothing)
    end
    foreach(link, values(fns))
end
