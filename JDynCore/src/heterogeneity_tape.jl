# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# Heterogeneous agents: the model's equations as Dynare's preprocessor writes them (+<name>/dynamic_het1_resid.m, dynamic_het1_g1.m,
# dynamic_resid.m, ... with their temporary terms), turned into instruction tapes and run point by point (port of
# pydyn/heterogeneity/tape.py and the tape loop of pydyn/_ckernels/hank.c). The operations are those of the MATLAB text in its order, so
# that the results have the bits Dynare's functions give under Octave; an operation that occurs twice is done once.
# (src/tape.jl does the same for the preprocessor's Julia output, which does not exist for these models.)

const _H_ADD, _H_SUB, _H_MUL, _H_DIV, _H_POW, _H_NEG, _H_EXP, _H_LOG, _H_LOG10, _H_SQRT, _H_ABS, _H_SIGN, _H_SIN, _H_COS, _H_TAN,
      _H_ASIN, _H_ACOS, _H_ATAN, _H_SINH, _H_COSH, _H_TANH, _H_ASINH, _H_ACOSH, _H_ATANH, _H_MAX, _H_MIN, _H_ERF, _H_ERFC, _H_LT, _H_LE,
      _H_GT, _H_GE, _H_EQ, _H_NE, _H_CBRT, _H_POWD, _H_PDF = Int32.(1:37)

struct HetIns
    op::Int32
    t::Int32                                  # registers, 1-based
    a::Int32
    b::Int32
end

# getPowerDeriv.m
function _het_power_deriv(x::Float64, p::Float64, k::Int)
    abs(x) < 1e-12 && p >= 0 && k > p && abs(p - round(p)) < 1e-12 && return 0.0
    d = _mpow(x, p - k)
    for _ in 1:k
        d *= p
        p -= 1
    end
    d
end

function _het_run!(r::Vector{Float64}, ins::Vector{HetIns})
    @inbounds for q in ins
        op = q.op
        a = r[q.a]
        b = r[q.b]
        v = if op == _H_MUL
            a * b
        elseif op == _H_ADD
            a + b
        elseif op == _H_SUB
            a - b
        elseif op == _H_DIV
            a / b
        elseif op == _H_NEG
            -a
        elseif op == _H_POW
            _mpow(a, b)::Float64
        elseif op == _H_EXP
            _mexp(a)::Float64
        elseif op == _H_LOG
            _mlog(a)::Float64
        elseif op == _H_LT
            a < b ? 1.0 : 0.0
        elseif op == _H_LE
            a <= b ? 1.0 : 0.0
        elseif op == _H_GT
            a > b ? 1.0 : 0.0
        elseif op == _H_GE
            a >= b ? 1.0 : 0.0
        elseif op == _H_EQ
            a == b ? 1.0 : 0.0
        elseif op == _H_NE
            a != b ? 1.0 : 0.0
        elseif op == _H_MAX
            isnan(a) ? b : isnan(b) ? a : (a > b ? a : b)
        elseif op == _H_MIN
            isnan(a) ? b : isnan(b) ? a : (a < b ? a : b)
        elseif op == _H_SQRT
            sqrt(a)
        elseif op == _H_ABS
            abs(a)
        else
            _het_rare(op, a, b, r, q.b)
        end
        r[q.t] = v
    end
    nothing
end

@noinline function _het_rare(op::Int32, a::Float64, b::Float64, r::Vector{Float64}, at::Int32)::Float64
    op == _H_LOG10 ? _mlog10(a) : op == _H_SIGN ? (a > 0 ? 1.0 : a < 0 ? -1.0 : isnan(a) ? a : 0.0) :
    op == _H_SIN ? _msin(a) : op == _H_COS ? _mcos(a) : op == _H_TAN ? _mtan(a) : op == _H_ASIN ? _masin(a) : op == _H_ACOS ? _macos(a) :
    op == _H_ATAN ? _matan(a) : op == _H_SINH ? _msinh(a) : op == _H_COSH ? _mcosh(a) : op == _H_TANH ? _mtanh(a) :
    op == _H_ASINH ? _masinh(a) : op == _H_ACOSH ? _macosh(a) : op == _H_ATANH ? _matanh(a) : op == _H_ERF ? _merf(a) :
    op == _H_ERFC ? _merfc(a) : op == _H_CBRT ? _mcbrt(a) : op == _H_PDF ? _mexp(-(a * a) / 2) / 2.5066282746310002 :
    op == _H_POWD ? _het_power_deriv(a, b, Int(r[at+1])) : NaN
end

# ------------------------------------------------------------------------------------------------ building
"Registers and instructions of one group of functions. The elements of the input arrays are the first registers."
mutable struct HetBuilder
    first::Dict{String,Int}                   # array name -> registers before its first element
    sizes::Dict{String,Int}
    n_in::Int
    values::Vector{Float64}                   # start values: 0 for the inputs, the numbers for the constants
    ins::Vector{HetIns}
    known::Dict{Tuple{Int32,Int32,Int32},Int32}
    consts::Dict{UInt64,Int32}
    deps::Vector{BitSet}                      # the input registers a register depends on
end

function HetBuilder(inputs::Vector{Pair{String,Int}})
    first, n = Dict{String,Int}(), 0
    for (name, size) in inputs
        first[name] = n
        n += size
    end
    HetBuilder(first, Dict(inputs), n, zeros(n), HetIns[], Dict{Tuple{Int32,Int32,Int32},Int32}(), Dict{UInt64,Int32}(), [BitSet(i) for i in 1:n])
end

"The registers of the input array `name`."
_het_range(b::HetBuilder, name::String) = b.first[name]+1:b.first[name]+b.sizes[name]

function _het_reg(b::HetBuilder, name::String, i::Int)
    1 <= i <= b.sizes[name] || merr("index ($i): out of bound $(b.sizes[name]) ($name)")
    Int32(b.first[name] + i)
end

function _het_new!(b::HetBuilder, v::Float64, deps::BitSet)
    push!(b.values, v)
    push!(b.deps, deps)
    Int32(length(b.values))
end

_het_const!(b::HetBuilder, v::Float64) = get!(() -> _het_new!(b, v, BitSet()), b.consts, reinterpret(UInt64, v))

function _het_op!(b::HetBuilder, op::Int32, a::Int32, c::Int32=a)
    get!(b.known, (op, a, c)) do
        r = _het_new!(b, 0.0, union(b.deps[a], b.deps[c]))
        push!(b.ins, HetIns(op, r, a, c))
        r
    end
end

const _H_UNARY = Dict("exp" => _H_EXP, "log" => _H_LOG, "log10" => _H_LOG10, "sqrt" => _H_SQRT, "abs" => _H_ABS, "sign" => _H_SIGN,
    "sin" => _H_SIN, "cos" => _H_COS, "tan" => _H_TAN, "asin" => _H_ASIN, "acos" => _H_ACOS, "atan" => _H_ATAN, "sinh" => _H_SINH,
    "cosh" => _H_COSH, "tanh" => _H_TANH, "asinh" => _H_ASINH, "acosh" => _H_ACOSH, "atanh" => _H_ATANH, "erf" => _H_ERF, "erfc" => _H_ERFC)
const _H_BINARY = Dict("+" => _H_ADD, "-" => _H_SUB, "*" => _H_MUL, "/" => _H_DIV, "^" => _H_POW, "<" => _H_LT, "<=" => _H_LE,
    ">" => _H_GT, ">=" => _H_GE, "==" => _H_EQ, "~=" => _H_NE, "!=" => _H_NE)
const _H_CONSTANTS = Dict("Inf" => Inf, "inf" => Inf, "NaN" => NaN, "nan" => NaN, "pi" => Float64(pi))

_het_unknown() = merr("an equation of the model with heterogeneous agents holds an expression that JDyn does not know")

"The register of the MATLAB expression `e` (a node of src/matlab/parser.jl); `env`: (array, index) -> register."
function _het_expr!(b::HetBuilder, e, env::Dict{Tuple{String,Int},Int32})::Int32
    e isa Num && return _het_const!(b, Float64(e.v))
    e isa Id && haskey(_H_CONSTANTS, e.name) && return _het_const!(b, _H_CONSTANTS[e.name])
    if e isa Unop
        e.op == "()" && return _het_expr!(b, e.e, env)
        if e.op == "-" || e.op == "+"
            r = _het_expr!(b, e.e, env)
            return e.op == "-" ? _het_op!(b, _H_NEG, r) : r
        end
        _het_unknown()
    end
    if e isa Binop && haskey(_H_BINARY, e.op)
        l = _het_expr!(b, e.l, env)
        return _het_op!(b, _H_BINARY[e.op], l, _het_expr!(b, e.r, env))
    end
    if e isa IndexE && e.base isa Id && !e.brace
        f, a = String(e.base.name), e.args
        if f == "T" || haskey(b.first, f)
            i = Int(a[1].v)
            r = get(env, (f, i), Int32(0))
            r == 0 || return r
            f == "T" && merr("undefined temporary term T($i)")
            return _het_reg(b, f, i)
        end
        haskey(_H_UNARY, f) && length(a) == 1 && return _het_op!(b, _H_UNARY[f], _het_expr!(b, a[1], env))
        if (f == "max" || f == "min") && length(a) == 2
            l = _het_expr!(b, a[1], env)
            return _het_op!(b, f == "max" ? _H_MAX : _H_MIN, l, _het_expr!(b, a[2], env))
        end
        f == "nthroot" && length(a) == 2 && a[2] isa Num && a[2].v == 3 && return _het_op!(b, _H_CBRT, _het_expr!(b, a[1], env))
        if f == "getPowerDeriv" && length(a) == 3 && a[3] isa Num
            x = _het_expr!(b, a[1], env)
            p = _het_expr!(b, a[2], env)
            k = Float64(a[3].v)
            # the exponent and the order of the derivative stand side by side: a register for each (p, k)
            return get!(b.known, (-_H_POWD - Int32(k), x, p)) do
                q = _het_new!(b, 0.0, b.deps[p])
                _het_new!(b, k, BitSet())
                push!(b.ins, HetIns(_H_ADD, q, p, _het_const!(b, 0.0)))
                r = _het_new!(b, 0.0, union(b.deps[x], b.deps[p]))
                push!(b.ins, HetIns(_H_POWD, r, x, q))
                r
            end
        end
        if (f == "normcdf" || f == "normpdf") && (length(a) == 1 || length(a) == 3)
            x, s = _het_expr!(b, a[1], env), Int32(0)
            if length(a) == 3
                s = _het_expr!(b, a[3], env)
                x = _het_op!(b, _H_DIV, _het_op!(b, _H_SUB, x, _het_expr!(b, a[2], env)), s)
            end
            if f == "normcdf"
                z = _het_op!(b, _H_DIV, _het_op!(b, _H_NEG, x), _het_const!(b, 1.4142135623730951))
                return _het_op!(b, _H_DIV, _het_op!(b, _H_ERFC, z), _het_const!(b, 2.0))
            end
            r = _het_op!(b, _H_PDF, x)
            return s == 0 ? r : _het_op!(b, _H_DIV, r, s)
        end
        merr("the function $f in an equation of a model with heterogeneous agents is not supported by JDyn")
    end
    n = e isa IndexE ? e.base : e
    if n isa Id && startswith(String(n.name), "TEF")          # the preprocessor's variables for the values of external functions
        merr("external functions in the equations of a model with heterogeneous agents are not supported by JDyn")
    end
    _het_unknown()
end

"""
The assignments `target(i) = ...` of the generated functions `texts` (the files of the temporary terms first): `i => register`. `step >= 0`:
only the statements of `if step == <step>`. An assigned element of an input array replaces it in what follows.
"""
function _het_function!(b::HetBuilder, texts::Vector{String}, target::String; step::Int=-1)
    env, out = Dict{Tuple{String,Int},Int32}(), Dict{Int,Int32}()
    function stmts(body)
        for s in body
            if s isa IfS
                for (cond, sub) in s.clauses
                    step >= 0 && cond isa Binop && cond.l isa Id && cond.l.name == "step" && Int(cond.r.v) == step && stmts(sub)
                end
                continue
            end
            s isa Assign && length(s.targets) == 1 || continue
            x = s.targets[1]
            x isa IndexE && x.base isa Id && (x.base.name == "T" || x.base.name == target) || continue
            i = Int(x.args[1].v)
            r = _het_expr!(b, s.rhs, env)
            env[(String(x.base.name), i)] = r
            x.base.name == target && (out[i] = r)
        end
    end
    for text in texts
        _, funcs = mparse(text)
        for f in values(funcs)
            stmts(f.body)
        end
    end
    out
end

"""
The instructions that the registers `outputs` need, in order; `without`: registers computed before.
"""
function _het_tape(b::HetBuilder, outputs, without::BitSet=BitSet())
    need, keep = BitSet(outputs), HetIns[]
    for k in length(b.ins):-1:1
        q = b.ins[k]
        if Int(q.t) in need && !(Int(q.t) in without)
            push!(keep, q)
            push!(need, q.a)
            push!(need, q.b)
        end
    end
    reverse!(keep)
end

"The register file: the constants, and the arrays given."
function _het_registers(b::HetBuilder, inputs::Pair{String}...)
    r = copy(b.values)
    for (k, v) in inputs
        o = b.first[k]
        n = min(length(v), b.sizes[k])
        for i in 1:n
            r[o+i] = v[i]
        end
    end
    r
end

"""
The outputs (n_out x points) of the instructions `ins` for the registers `r`; the registers `rin` differ between the points: `X`
(length(rin) x points). The instructions that do not depend on them run once.
"""
function _het_eval(b::HetBuilder, ins::Vector{HetIns}, out::Vector{Int32}, r::Vector{Float64}, rin::Vector{Int}, X::Matrix{Float64})
    vary = BitSet(rin)
    once = [q for q in ins if isdisjoint(b.deps[q.t], vary)]
    each = [q for q in ins if !isdisjoint(b.deps[q.t], vary)]
    r = copy(r)
    Y = Matrix{Float64}(undef, length(out), size(X, 2))
    _het_run!(r, once)
    _het_points!(Y, each, out, r, rin, X)
    Y
end

function _het_points!(Y::Matrix{Float64}, each::Vector{HetIns}, out::Vector{Int32}, r::Vector{Float64}, rin::Vector{Int}, X::Matrix{Float64})
    @inbounds for p in axes(X, 2)
        for k in eachindex(rin)
            r[rin[k]] = X[k, p]
        end
        _het_run!(r, each)
        for k in eachindex(out)
            Y[k, p] = r[out[k]]
        end
    end
    nothing
end
