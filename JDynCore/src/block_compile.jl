# Compiled block functions: the preprocessor's `+<fname>/+block/dynamic_<k>.m` (and `static_<k>.m`) are straight-line scalar code (temporaries
# `T(i)=...`, recursive variables `y(i)=...`, residuals `residual(i)=...`, Jacobian entries `g1_v(i)=...` under `if nargout > 3`, then
# `g1 = sparse(rowval, colval, g1_v, m, n)`). Each file is parsed once (the interpreter's parser), translated once into a Julia function
# (generated Expr, evaluated at run time, called with `invokelatest`: world-age safe) and cached on the model's `BlockFunctions`.
#
# Bit-identity with the interpreter holds by construction: every operation is the very primitive the interpreter applies to two real
# scalars, in the same order (`a + b`, `a - b`, `a * b`, `a / b` are Float64 operations, `a ^ b` is `_pow` (glibc pow, the complex-result
# refusal), `exp` and `log` are `_mexp` and `_mlog` (glibc in Octave mode), `getPowerDeriv` is the builtin's own function). A file with
# anything else (a construct, a function, an index that is not a literal, an index beyond the length of a vector) is not compiled, and a
# call whose arguments are shorter than the indices read, or that raises anything, is re-run by the interpreter from scratch (so errors are
# the interpreter's own). `JDYN_BLOCK_COMPILE=0` turns the compilation off.

struct _BCFail <: Exception
    why::String
end

mutable struct _BCCtx
    reads::Dict{Symbol,Int}        # maximum literal index read from each argument array
    arrays::Set{Symbol}            # names of vectors (arguments and NaN(...) locals)
    sizes::Dict{Symbol,Int}        # declared sizes of the locals
    cplx::Bool                     # the variant that computes with Octave's complex scalars (`_OC`, src/octave_mode.jl)
end

const _BC_FUNCS = Dict("exp" => :_mexp, "log" => :_mlog, "sqrt" => :sqrt, "abs" => :abs)
const _BC_FUNCS_C = Dict("exp" => :_ocexp, "log" => :_oclog, "sqrt" => :_ocsqrt, "abs" => :abs)

_bc_lit_index(n) = (n isa Num && n.v == floor(n.v) && n.v >= 1 && n.v < 2^31) ? Int(n.v) : throw(_BCFail("index is not a positive integer literal"))

function _bc_expr(n, c::_BCCtx)
    if n isa Num
        return n.v
    elseif n isa Unop
        n.op == "()" && return _bc_expr(n.e, c)
        n.op == "+" && return _bc_expr(n.e, c)
        n.op == "-" && return Expr(:call, :-, _bc_expr(n.e, c))
        throw(_BCFail("unary operator $(n.op)"))
    elseif n isa Binop
        l, r = _bc_expr(n.l, c), _bc_expr(n.r, c)
        n.op in ("+", "-", "*", "/", ".*", "./") && return Expr(:call, Symbol(replace(n.op, "." => "")), l, r)
        n.op in ("^", ".^") && return Expr(:call, GlobalRef(@__MODULE__, c.cplx ? :_ocpow : :_pow), l, r)
        throw(_BCFail("binary operator $(n.op)"))
    elseif n isa IndexE && !n.brace && n.base isa Id
        nm = n.base.name
        if Symbol(nm) in c.arrays
            length(n.args) == 1 || throw(_BCFail("index with several subscripts"))
            k = _bc_lit_index(n.args[1])
            s = Symbol(nm)
            c.reads[s] = max(get(c.reads, s, 0), k)
            if haskey(c.sizes, s)
                k <= c.sizes[s] || throw(_BCFail("read beyond the declared size of $nm"))
            end
            return Expr(:ref, s, k)
        elseif haskey(_BC_FUNCS, nm)
            length(n.args) == 1 || throw(_BCFail("$nm with several arguments"))
            return Expr(:call, GlobalRef(@__MODULE__, (c.cplx ? _BC_FUNCS_C : _BC_FUNCS)[nm]), _bc_expr(n.args[1], c))
        elseif nm == "getPowerDeriv"
            length(n.args) == 3 || throw(_BCFail("getPowerDeriv arguments"))
            k = n.args[3]
            (k isa Num && k.v == floor(k.v) && 0 <= k.v < 100) || throw(_BCFail("getPowerDeriv order is not a literal"))
            return Expr(:call, GlobalRef(@__MODULE__, c.cplx ? :_bf_get_power_deriv_c : :_bf_get_power_deriv), _bc_expr(n.args[1], c), _bc_expr(n.args[2], c), Int(k.v))
        end
        throw(_BCFail("function or variable $nm"))
    end
    throw(_BCFail("expression $(typeof(n))"))
end

"`getPowerDeriv.m` (matlab/getPowerDeriv.m) statement by statement, with the interpreter's scalar primitives (`round`, `^`)."
function _bf_get_power_deriv(x::Float64, p::Float64, k::Int)
    if abs(x) < 1e-12 && p >= 0 && k > p && abs(p - _mround(p)) < 1e-12
        return 0.0
    end
    dxp = _pow(x, p - k)
    for _ in 0:k-1
        dxp = dxp * p
        p = p - 1
    end
    dxp
end

"`getPowerDeriv.m` on Octave's complex scalars (`_OC`): the same statements, `^` as Octave's xpow."
function _bf_get_power_deriv_c(x, p, k::Int)
    if abs(x) < 1e-12 && p >= 0 && k > p && abs(p - _mround(p)) < 1e-12
        return 0.0
    end
    dxp = _ocpow(x, p - k)
    for _ in 0:k-1
        dxp = dxp * p
        p = p - 1
    end
    dxp
end

"The assignment `name = NaN(a, b)` with literal sizes (a vector): its length, or nothing."
function _bc_nan_alloc(rhs)
    (rhs isa IndexE && !rhs.brace && rhs.base isa Id && rhs.base.name == "NaN" && length(rhs.args) == 2 &&
     all(a -> a isa Num && a.v == floor(a.v) && a.v >= 0, rhs.args)) || return nothing
    a, b = Int(rhs.args[1].v), Int(rhs.args[2].v)
    (a == 1 || b == 1) ? a * b : nothing
end

function _bc_is_nargout_gt3(cond)
    cond isa Binop && cond.op == ">" && cond.l isa Id && cond.l.name == "nargout" && cond.r isa Num && cond.r.v == 3
end

"Translate the statements of `body` (inside `if nargout > 3` when `in_g1`); statements that write vectors go to `out`."
function _bc_stmts!(out::Vector{Any}, body, c::_BCCtx, in_g1::Bool, st)
    for s in body
        if s isa Assign
            length(s.targets) == 1 || throw(_BCFail("multiple assignment"))
            t = s.targets[1]
            if t isa Id
                nm = Symbol(t.name)
                nel = _bc_nan_alloc(s.rhs)
                if nel !== nothing
                    push!(c.arrays, nm); c.sizes[nm] = nel
                    push!(out, (:alloc, nm, nel))
                    continue
                end
                if s.rhs isa IndexE && s.rhs.base isa Id && s.rhs.base.name == "sparse" && t.name == "g1" && in_g1
                    a = s.rhs.args
                    (length(a) == 5 && all(x -> x isa Id, a[1:3]) && a[4] isa Num && a[5] isa Num) || throw(_BCFail("sparse call"))
                    push!(out, (:sparse, Symbol(a[1].name), Symbol(a[2].name), Symbol(a[3].name), Int(a[4].v), Int(a[5].v)))
                    continue
                end
                throw(_BCFail("assignment to $(t.name)"))
            elseif t isa IndexE && !t.brace && t.base isa Id && Symbol(t.base.name) in c.arrays && length(t.args) == 1
                k = _bc_lit_index(t.args[1])
                nm = Symbol(t.base.name)
                haskey(c.sizes, nm) && k > c.sizes[nm] && throw(_BCFail("write beyond the declared size of $(t.base.name)"))
                c.reads[nm] = max(get(c.reads, nm, 0), k)
                push!(out, (:set, nm, k, _bc_expr(s.rhs, c), in_g1))
            else
                throw(_BCFail("assignment target"))
            end
        elseif s isa IfS
            (length(s.clauses) == 1 && isempty(s.orelse) && _bc_is_nargout_gt3(s.clauses[1][1]) && !in_g1) || throw(_BCFail("if statement"))
            _bc_stmts!(out, s.clauses[1][2], c, true, st)
        else
            throw(_BCFail("statement $(typeof(s))"))
        end
    end
end

const _BC_CHUNK = 50                               # statements per generated function
module _BlockCode end
# the complex variant runs for a few evaluations far from the solution: interpreted, since compiling it costs much more than running it
module _BlockCodeComplex
Base.Experimental.@compiler_options compile=min optimize=0 infer=false
end

"""
Up to `_BC_CHUNK` statements of a block function. They run on the register machine of tape.jl (the same operations in the same order) until they have run
`TAPE_CALLS[]` times and are compiled then: compiling takes 30 ms a chunk, and a model can have hundreds of blocks.
"""
mutable struct _BlockChunk
    g1only::Bool
    ex::Expr
    into::Module
    tape::Union{Nothing,Tape}
    g1out::Bool                    # the tape's output is g1_v (otherwise residual)
    calls::Int
    native::Union{Nothing,Function}
end
function _BlockChunk(g1only::Bool, body::Vector{Any}, real::Bool)
    ex = Expr(:function, Expr(:tuple, :y, :x, :params, :steady_state, :T, :residual, :g1_v),          # fixed signature: concretely typed calls
              Expr(:block, Expr(:inbounds, true), body..., Expr(:inbounds, :pop), nothing))
    t = real ? _tape_assignments(body) : nothing
    _BlockChunk(g1only, ex, real ? _BlockCode : _BlockCodeComplex, t === nothing ? nothing : t[1], t !== nothing && t[2] === :g1_v, 0, nothing)
end
_block_native!(f::_BlockChunk) = f.native === nothing ? (f.native = Core.eval(f.into, f.ex)::Function) : f.native::Function
function _run_chunk!(f::_BlockChunk, y::_TV, x::_TV, p::_TV, ss::_TV, T::_TV, residual::_TV, g1_v::_TV)
    t = f.tape
    if t === nothing || (f.calls += 1) > TAPE_CALLS[]
        Base.invokelatest(_block_native!(f), y, x, p, ss, T, residual, g1_v)
        return nothing
    end
    out = f.g1out ? g1_v : residual
    regs = zeros(t.nreg)
    GC.@preserve regs t T out y x p ss begin
        _run_tape!(t, (pointer(regs), pointer(t.consts), pointer(T), pointer(out), pointer(y), pointer(x), pointer(p), pointer(ss)))
    end
    nothing
end

"""
Build the Julia function of the parsed `FuncDef` `fd` (a block function; `rowval`, `colval` its sparse pattern). Throws `_BCFail`. The
function takes `(y, x, params, ss, T, want_g1; cplx=false)` and returns `(y, T, residual, g1)`, `nothing` when an argument is too short for
the literal indices, or throws (a complex result: `_pow` refuses it, `log` and `sqrt` of a negative number throw a DomainError). With
`cplx = true` the same statements run on Octave's complex scalars and every element with a non-zero imaginary part becomes NaN
(`cmplxToReal` of the MEX file perfect_foresight_block_problem).
"""
function _bc_build(fd, rowval::Vector{Int}, colval::Vector{Int})
    ins = [String(x) for x in fd.ins]
    outs = [String(x) for x in fd.outs]
    evaluation = outs == ["y", "T"]                      # an evaluation block: only the recursive variables and the temporary terms
    (evaluation || outs == ["y", "T", "residual", "g1"]) || throw(_BCFail("outputs $outs"))
    arrnames = [x for x in ins if !startswith(x, "sparse_")]
    all(x -> x in ("y", "x", "params", "steady_state", "T"), arrnames) || throw(_BCFail("inputs $ins"))
    function translate(cplx::Bool)
        c = _BCCtx(Dict{Symbol,Int}(), Set(Symbol.(arrnames)), Dict{Symbol,Int}(), cplx)
        items = Any[]
        _bc_stmts!(items, fd.body, c, false, nothing)
        evaluation || haskey(c.sizes, :residual) || throw(_BCFail("no residual vector"))
        c, items
    end
    c, items = translate(false)
    sparse_item = findfirst(it -> it[1] === :sparse, items)
    argsyms = [Symbol(x) for x in arrnames]
    all(k -> k in (:residual, :g1_v), keys(c.sizes)) || throw(_BCFail("local vectors $(collect(keys(c.sizes)))"))
    # the code of the statements, in chunks (the compile time of one huge function is superlinear)
    function chunk_functions(items, into::Module)
        chunks = Any[]
        cur, in_g1 = Any[], false
        for it in items
            it[1] === :set || continue
            g1 = it[5]
            if !isempty(cur) && (length(cur) >= _BC_CHUNK || g1 != in_g1)
                push!(chunks, (in_g1, cur)); cur = Any[]
            end
            in_g1 = g1
            push!(cur, Expr(:(=), Expr(:ref, it[2], it[3]), it[4]))
        end
        isempty(cur) || push!(chunks, (in_g1, cur))
        # no bounds checks: the wrapper has compared the length of every argument with the largest index, and the locals have the declared size
        _BlockChunk[_BlockChunk(g1, body, into === _BlockCode) for (g1, body) in chunks]
    end
    chunkfns = chunk_functions(items, _BlockCode)::Vector{_BlockChunk}
    cchunkfns = Ref{Any}(nothing)                      # the complex variant, built on first use
    # g1: the template of the sparse pattern
    template = nothing
    gdims = (0, 0)
    if sparse_item !== nothing
        it = items[sparse_item]
        it[4] == :g1_v || throw(_BCFail("sparse values vector"))
        K = c.sizes[:g1_v]
        (length(rowval) == K && length(colval) == K) || throw(_BCFail("sparse pattern length"))
        gdims = (it[5], it[6])
        (all(1 .<= rowval .<= gdims[1]) && all(1 .<= colval .<= gdims[2])) || throw(_BCFail("sparse pattern out of range"))
        length(Set(zip(rowval, colval))) == K || throw(_BCFail("duplicate entries in the sparse pattern"))
        S0 = sparse(rowval, colval, collect(1.0:K), gdims[1], gdims[2])
        template = (S0, Int.(S0.nzval))
    end
    reads = c.reads
    sizes = c.sizes
    function compiled(yin::AbstractVector{Float64}, xin::AbstractVector{Float64}, pin::AbstractVector{Float64}, ssin::AbstractVector{Float64},
                      Tin::AbstractVector{Float64}, want_g1::Bool; cplx::Bool=false)
        byname = Dict{Symbol,AbstractVector{Float64}}(:y => yin, :x => xin, :params => pin, :steady_state => ssin, :T => Tin)
        for (s, k) in reads
            haskey(sizes, s) && continue
            length(byname[s]) >= k || return nothing                # the interpreter raises the index error
        end
        conv(v) = cplx ? Vector{Any}(v) : (v isa Vector{Float64} ? v : Vector{Float64}(v))
        yv = cplx ? Vector{Any}(yin) : Vector{Float64}(yin)
        Tv = cplx ? Vector{Any}(Tin) : Vector{Float64}(Tin)
        xv, pv = conv(xin), conv(pin)
        sv = :steady_state in argsyms ? conv(ssin) : (cplx ? Any[] : Float64[])
        rv0 = cplx ? Vector{Any}(fill(NaN, get(sizes, :residual, 0))) : fill(NaN, get(sizes, :residual, 0))
        gv0 = cplx ? Vector{Any}(fill(NaN, get(sizes, :g1_v, 0))) : fill(NaN, get(sizes, :g1_v, 0))
        if cplx
            if cchunkfns[] === nothing
                cc, citems = translate(true)
                cchunkfns[] = chunk_functions(citems, _BlockCodeComplex)
            end
            fns = cchunkfns[]
        else
            fns = chunkfns
        end
        for f in fns
            f.g1only && !want_g1 && continue
            cplx ? Base.invokelatest(_block_native!(f), yv, xv, pv, sv, Tv, rv0, gv0) :
                _run_chunk!(f, yv::Vector{Float64}, xv::Vector{Float64}, pv::Vector{Float64}, sv::Vector{Float64}, Tv::Vector{Float64}, rv0::Vector{Float64}, gv0::Vector{Float64})
        end
        real(v) = cplx ? Float64[x isa _OC ? NaN : Float64(x) for x in v] : v          # cmplxToReal: a complex element is NaN
        yv, Tv = real(yv), real(Tv)
        rv = evaluation ? Float64[] : real(rv0)
        g1 = spzeros(0, 0)
        if want_g1 && template !== nothing
            S0, perm = template
            S = SparseMatrixCSC(gdims[1], gdims[2], copy(S0.colptr), copy(S0.rowval), real(gv0)[perm])
            g1 = dropzeros!(S)
        end
        yv, Tv, rv, g1
    end
    compiled
end

"""
The compiled Julia function of block `blk` of `B` (`f(y, x, params, ss, T, want_g1) -> (y, T, residual, g1)` or `nothing` when the arguments
are too short, in which case the interpreter must run), or `nothing` when the block's file is not straight-line code the translator knows.
"""
const _BLOCK_COMPILE_CACHE = Dict{Any,Any}()       # (file text, rowval, colval) -> wrapper function or nothing; shared by every model in the process
const _BLOCK_COMPILE_LOCK = ReentrantLock()

function block_compile_function(B, blk::Int, kind::Symbol=:dynamic)
    path = joinpath(B.dir, "+" * B.fname, "+block", "$(kind)_$blk.m")
    isfile(path) || return nothing
    ro, co, _ = B.pattern[(kind, blk)]
    key = (read(path, String), Int.(vec(ro)), Int.(vec(co)))
    lock(_BLOCK_COMPILE_LOCK) do
        haskey(_BLOCK_COMPILE_CACHE, key) && return _BLOCK_COMPILE_CACHE[key]
        _BLOCK_COMPILE_CACHE[key] = _block_compile_function(B, blk, kind)
    end
end

function _block_compile_function(B, blk::Int, kind::Symbol=:dynamic)
    get(ENV, "JDYN_BLOCK_COMPILE", "1") == "0" && return nothing
    path = joinpath(B.dir, "+" * B.fname, "+block", "$(kind)_$blk.m")
    isfile(path) || return nothing
    try
        u = parsed_unit(path)
        fd = u.main
        fd isa FuncDef || return nothing
        ro, co, _ = B.pattern[(kind, blk)]
        f = _bc_build(fd, Int.(vec(ro)), Int.(vec(co)))
        full(v) = v isa Vector{Float64} ? v : Vector{Float64}(v)
        function (@nospecialize(y), @nospecialize(x), params, ss, @nospecialize(T), want_g1, cplx::Bool=false)
            try
                f(full(y), full(x), full(params), full(ss), full(T), want_g1; cplx=cplx)
            catch e
                e isa InterruptException && rethrow()
                # a complex result (the refusal of `_pow`, the DomainError of log and sqrt): the caller decides
                (e isa Unsupported && e.kind == "complex") || e isa DomainError ? :complex : nothing
            end
        end
    catch e
        e isa _BCFail || e isa ParseError || rethrow()
        get(ENV, "JDYN_BLOCK_COMPILE_VERBOSE", "0") == "1" && @info "block $blk not compiled: $(e isa _BCFail ? e.why : e)"
        nothing
    end
end
