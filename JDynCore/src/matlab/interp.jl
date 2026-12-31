# Tree-walking evaluator for parsed MATLAB (port of pydyn/matlab.py's Interpreter).

struct BreakSig <: Exception end
struct ContinueSig <: Exception end
struct ReturnSig <: Exception end
struct MissingT end
const MISSING_ = MissingT()
const HOST_GLOBALS = ("M_", "options_", "oo_")

mutable struct Scope
    vars::Dict{String,Any}
    global_names::Set{String}
    funcs::Dict{String,Any}
    is_base::Bool
    nargin::Union{Nothing,Int}
    nargout::Union{Nothing,Int}
end
Scope(; vars=Dict{String,Any}(), funcs=Dict{String,Any}(), is_base=false) =
    Scope(vars, is_base ? Set(HOST_GLOBALS) : Set{String}(), funcs, is_base, nothing, nothing)
Scope(vars::Dict{String,Any}; funcs=Dict{String,Any}()) = Scope(; vars=vars, funcs=funcs)

"A parsed .m file."
struct Unit
    path::String
    body::Vector{Any}
    funcs::Dict{String,Any}
    main::Any
end
function Unit(path, body, funcs)
    main = (!isempty(funcs) && isempty(body)) ? _first_func(funcs) : nothing
    Unit(path, body, funcs, main)
end
is_script(u::Unit) = u.main === nothing

"Every syntax-tree node below (and including) `node`."
function walk(node)
    out = MNode[]
    stack = Any[node]
    while !isempty(stack)
        n = pop!(stack)
        if n isa MNode
            push!(out, n)
            for f in fieldnames(typeof(n))
                f === :line && continue
                push!(stack, getfield(n, f))
            end
        elseif n isa AbstractVector || n isa Tuple
            append!(stack, n)
        end
    end
    out
end

mutable struct Interp
    dir::Union{Nothing,String}
    host::Any
    globals::Dict{String,Any}
    base::Scope
    scope_stack::Vector{Scope}
    end_stack::Vector{Tuple{Any,Int,Int}}
    steps::Int
    depth::Int
    open_world::Bool
    units::Dict{String,Any}
    dir_files_::Union{Nothing,Dict{String,String}}
    empty_loop_value::Any
    load_hook::Any                 # function (I, args, sc) for `load`, or nothing
    func_order::Dict{String,Int}   # order in which functions appear in a file (first = main)
    jlfuncs::Dict{String,Any}      # Julia callables usable as MATLAB functions (numbers in, numbers out)
    session::Any                   # the ModSession running a .mod file, if any
    rng::Any                       # an OctaveRNG: the interpreter draws Octave's numbers (src/matlab/rng.jl); nothing: JDyn's default mode
end

function Interp(directory=nothing, host=nothing)
    base = Scope(; is_base=true)
    I = Interp(directory === nothing ? nothing : String(directory), host, Dict{String,Any}(), base, [base],
               Tuple{Any,Int,Int}[], 0, 0, false, Dict{String,Any}(), nothing, zeros(1, 0), nothing, Dict{String,Int}(),
               Dict{String,Any}(), nothing, nothing)
    if host !== nothing
        I.globals["M_"] = host_M(host)
        I.globals["options_"] = host_options(host)
        I.globals["oo_"] = host_oo(host)
    end
    I
end

# ---- files
function dir_files(I::Interp)
    if I.dir_files_ === nothing
        I.dir_files_ = Dict{String,String}()
        if I.dir !== nothing && isdir(I.dir)
            for f in readdir(I.dir)
                if endswith(f, ".m") && occursin(r"^[A-Za-z_]\w*\.m$", f)
                    I.dir_files_[f[1:end-2]] = joinpath(I.dir, f)
                end
            end
        end
    end
    I.dir_files_
end

"Functions of a parsed file in file order (Dict keeps no order: the parser records it)."
_first_func(funcs::Dict) = begin
    best = nothing; bl = typemax(Int)
    for f in values(funcs)
        if f.line < bl
            best, bl = f, f.line
        end
    end
    best
end

"Parsed `name.m` from the model directory (failing that, among Dynare's files shipped with JDyn), a ParseError, or nothing."
function unit(I::Interp, name)
    haskey(I.units, name) && return I.units[name]
    p = get(dir_files(I), name, nothing)
    p === nothing && is_shipped(name) && (p = joinpath(SHIPPED_DIR, name * ".m"))
    u = nothing
    if p !== nothing
        try
            u = parsed_unit(p)
        catch exc
            exc isa ParseError || rethrow()
            u = exc
        end
    end
    I.units[name] = u
    u
end

need_host(I::Interp, what) = I.host === nothing ? throw(Unsupported("$what needs a model", "function")) : I.host

function tick(I::Interp)
    I.steps += 1
    I.steps > MAX_STEPS[] && _unsup("step limit exceeded (endless loop?)")
end

# ---- variables
has_var(I::Interp, sc::Scope, name) = haskey(sc.vars, name) || (name in sc.global_names && haskey(I.globals, name))
function getvar(I::Interp, sc::Scope, name)
    v = get(sc.vars, name, MISSING_)
    if v === MISSING_ && name in sc.global_names
        v = get(I.globals, name, MISSING_)
    end
    v
end
function setvar(I::Interp, sc::Scope, name, value)
    if name in sc.global_names
        if name in HOST_GLOBALS && I.host !== nothing
            g = get(I.globals, name, nothing)
            value === g || restore!(g, value)       # M_ = M_saved: accepted for a copy made earlier
            return
        end
        I.globals[name] = value
    else
        sc.vars[name] = value
    end
    nothing
end

_snap(v) = v isa HostStruct ? snapshot(v) : v

# ---- expressions
ev(I::Interp, n::Num, sc) = n.v
ev(I::Interp, n::Str, sc) = n.v
function ev(I::Interp, n::Id, sc)
    v = get(sc.vars, n.name, MISSING_)
    if v === MISSING_
        if n.name in sc.global_names && haskey(I.globals, n.name)
            return _snap(I.globals[n.name])          # M_ used as a value is a copy
        end
        (n.name == "nargin" && sc.nargin !== nothing) && return Float64(sc.nargin)
        (n.name == "nargout" && sc.nargout !== nothing) && return Float64(sc.nargout)
        r = mcall(I, n.name, Any[], 1, sc)
        isempty(r) && merr("'$(n.name)' returns no value")
        return r[1]
    end
    v isa Tainted && throw(Unsupported("'$(n.name)' is unknown: $(v.why)", "tainted"))
    v
end
function ev(I::Interp, n::EndKw, sc)
    isempty(I.end_stack) && throw(Unsupported("'end' inside a call to an unknown function or variable", "function"))
    v, k, nargs = I.end_stack[end]
    v isa MDates && return Float64(length(v.time))
    v isa MDseries && return Float64(vobs(v))
    if is_nd(v)
        nargs == 1 && return Float64(length(v))
        sz = size(v)
        return Float64(k < nargs ? (k <= length(sz) ? sz[k] : 1) : (k <= length(sz) ? prod(sz[k:end]) : 1))
    end
    shp = v === nothing ? (0, 0) : shape_of(v)
    nargs == 1 && return Float64(shp[1] * shp[2])
    k <= 2 ? Float64(shp[k]) : 1.0
end
ev(I::Interp, n::Unop, sc) = _unop(I, n.op, ev(I, n.e, sc))
function _unop(I::Interp, op, v)
    op == "()" && return v
    v isa MObject && return obj_unop(I, op, v)
    op == "-" && return uminus(v)
    op == "+" && is_nd(v) && return ndret(Array{Float64}(v))
    op == "+" && return v isa Float64 ? v : ret(farr(v))
    op == "~" && return lnot(v)
    mtranspose(v)
end
const _BIN = Dict{String,Function}("+" => plus, "-" => minus, "*" => mtimes, "/" => mrdivide, "\\" => mldivide,
    "^" => mpower, ".*" => times, "./" => rdivide, ".\\" => ldivide, ".^" => power, "<" => mlt, ">" => mgt,
    "<=" => mle, ">=" => mge, "==" => meq, "~=" => mne, "&" => el_and, "|" => el_or)
function ev(I::Interp, n::Binop, sc)
    op = n.op
    if op == "&&" || op == "||"
        a = _sc_bool(ev(I, n.l, sc))
        (op == "&&") != a && return a
        return _sc_bool(ev(I, n.r, sc))
    end
    l, r = ev(I, n.l, sc), ev(I, n.r, sc)
    (l isa MObject || r isa MObject) && return obj_binop(I, op, l, r)
    _BIN[op](l, r)
end
function _sc_bool(v)
    v isa AbstractString && merr("operands of && and || must be logical scalars")
    a = arr(v)
    length(a) != 1 && merr("operands of && and || must be convertible to logical scalar values")
    truth(a[1])
end
function ev(I::Interp, n::RangeE, sc)
    a = ev(I, n.a, sc)
    c = ev(I, n.c, sc)
    b = n.b === nothing ? nothing : ev(I, n.b, sc)
    (a isa MObject || c isa MObject || b isa MObject) && return dates_colon(a, b === nothing ? c : b, b === nothing ? nothing : c)
    b === nothing ? colon(a, c) : colon(a, b, c)
end
function ev(I::Interp, n::MatrixLit, sc)
    rows = Any[]
    for row in n.rows
        for e in row
            (e isa Str && e.dq) && _unsup("string objects (double quotes) in a concatenation")
        end
        push!(rows, _mrow(I, ev_arglist(I, row, sc)))
    end
    length(rows) != 1 ? mvcat(rows) : rows[1]
end
function ev(I::Interp, n::CellLit, sc)
    isempty(n.rows) && return Cell(Any[], (0, 0))
    rows = [ev_arglist(I, row, sc) for row in n.rows]
    w = length(rows[1])
    any(r -> length(r) != w, rows) && merr("cell array rows must have the same length")
    Cell(Any[rows[i][j] for j in 1:w for i in 1:length(rows)], (length(rows), w))
end
function ev(I::Interp, n::AnonFunc, sc)
    names = setdiff(Set(x.name for x in walk(n.body) if x isa Id), Set(n.params))
    env = Dict{String,Any}()
    for nm in names
        v = getvar(I, sc, nm)
        v === MISSING_ || (env[nm] = _snap(v))       # captured by value
    end
    Handle(I, n.params, n.body, env, nothing, sc.funcs)
end
function ev(I::Interp, n::FuncHandle, sc)
    occursin(r"^[A-Za-z_]\w*$", n.name) || pkg_unit(I, sc, String.(split(n.name, '.'))) !== nothing ||    # @pkg.fn: a file +pkg/fn.m
        throw(Unsupported("handle to $(n.name)", "function"))
    Handle(I, nothing, nothing, nothing, n.name, sc.funcs)
end
ev(I::Interp, n::BadExpr, sc) = throw(Unsupported("cannot parse $(repr(first(n.text, 80))): $(n.why)", "syntax"))
ev(I::Interp, n::ColonAll, sc) = merr("':' used outside an index")

function index_args(I::Interp, v, argnodes, sc)
    out = Any[]
    n = length(argnodes)
    for (k, a) in enumerate(argnodes)
        if a isa ColonAll
            push!(out, COLON); continue
        end
        if a isa Num
            push!(out, a.v); continue
        end
        push!(I.end_stack, (v, k, n))
        try
            push!(out, ev(I, a, sc))
        finally
            pop!(I.end_stack)
        end
    end
    out
end
"Names of a chain `a.b.c` of field accesses over an identifier, or nothing."
function _pkg_chain(n)
    names = String[]
    while n isa FieldE
        n.name === nothing && return nothing
        pushfirst!(names, n.name); n = n.base
    end
    n isa Id || return nothing
    pushfirst!(names, n.name)
end

"The unit of the package function `+a/+b/c.m` (in the model directory) that the chain `a.b.c` names, or nothing."
function pkg_unit(I::Interp, sc, chain)
    (chain === nothing || I.dir === nothing || getvar(I, sc, chain[1]) !== MISSING_) && return nothing
    key = "+" * join(chain, ".")
    haskey(I.units, key) && return I.units[key]
    p = joinpath(I.dir, ["+" * c for c in chain[1:end-1]]..., chain[end] * ".m")
    u = nothing
    if isfile(p)
        try
            u = parsed_unit(p)
        catch exc
            exc isa ParseError || rethrow()
            throw(Unsupported("$(join(chain, ".")) cannot be parsed: $(exc.msg)", "syntax"))
        end
    end
    I.units[key] = u
end
"A package function implemented in Julia (PKG_FUNCS), called with the chain `a.b.c` and its argument nodes; nothing if there is none."
function _pkg_builtin(I::Interp, sc, base, argnodes, nargout)
    isempty(PKG_FUNCS) && return nothing
    chain = _pkg_chain(base)
    chain === nothing && return nothing
    f = get(PKG_FUNCS, join(chain, "."), nothing)
    f === nothing && length(chain) == 2 && (f = get(PKG_FUNCS, "*." * chain[2], nothing))     # <model name>.varmatrices, ...
    (f === nothing || getvar(I, sc, chain[1]) !== MISSING_) && return nothing
    args = ev_arglist(I, argnodes, sc)
    r = f(I, args, nargout)
    r isa Vector{Any} ? r : Any[r]
end
function pkg_call(I::Interp, u::Unit, argnodes, nargout, sc)
    is_script(u) && merr("$(u.path) is a script, not a package function")
    args = ev_arglist(I, argnodes, sc)
    call_user(I, u.main, u.funcs, args, nargout)
end

"""
Comma-separated lists: the arguments of a call, the elements of `[ ]` and of `{ }` evaluated in order, with `c{idx}` (a brace index on a cell)
contributing all its elements (`max(c{1:2})`, `[c{:}]`, `horzcat(c{:})`, `f(c{:}, 3)`).
"""
function ev_list(I::Interp, n, sc)
    n isa FieldE && return push_field!(Any[], I, n, sc)
    if n isa IndexE && n.brace
        base = n.base
        v = base isa Id ? getvar(I, sc, base.name) : (base isa FieldE || base isa IndexE ? ev(I, base, sc) : MISSING_)
        if v isa Cell
            args = index_args(I, _snap(v), n.args, sc)
            return Any[x for x in mindex(v, args).items]
        end
    end
    Any[ev(I, n, sc)]
end
function ev_arglist(I::Interp, argnodes, sc)
    out = Any[]
    for a in argnodes
        if a isa ColonAll
            push!(out, ":")
        elseif a isa IndexE && a.brace
            append!(out, ev_list(I, a, sc))
        elseif a isa FieldE
            push_field!(out, I, a, sc)
        else
            push!(out, ev(I, a, sc))              # ev_list's one-element vector, without the allocation
        end
    end
    out
end

function ev(I::Interp, n::IndexE, sc)
    base = n.base
    if base isa FieldE && !n.brace
        r = _pkg_builtin(I, sc, base, n.args, 1)
        if r !== nothing
            isempty(r) && merr("'$(base.name)' returns no value")
            return r[1]
        end
        u = pkg_unit(I, sc, _pkg_chain(base))
        if u !== nothing
            r = pkg_call(I, u, n.args, 1, sc)
            isempty(r) && merr("'$(base.name)' returns no value")
            return r[1]
        end
    end
    if base isa Id
        v = getvar(I, sc, base.name)
        if v === MISSING_
            n.brace && merr("'$(base.name)' undefined")
            r = call_node(I, base.name, n.args, 1, sc)
            isempty(r) && merr("'$(base.name)' returns no value")
            return r[1]
        end
        v isa Tainted && throw(Unsupported("'$(base.name)' is unknown: $(v.why)", "tainted"))
    elseif base isa FieldE && !n.brace && base.name !== nothing
        r = ev_index_fieldbase(I, n, sc, 1)
        isempty(r) && merr("'$(base.name)' returns no value")
        return r[1]
    else
        v = ev(I, base, sc)
    end
    if v isa Handle && !n.brace
        r = call_handle(I, v, ev_arglist(I, n.args, sc), 1)
        isempty(r) && merr("function handle returns no value")
        return r[1]
    end
    v = _snap(v)
    args = index_args(I, v, n.args, sc)
    v isa MObject && return n.brace ? obj_brace(I, v, args) : obj_index(I, v, args)
    n.brace ? index_brace(v, args) : mindex(v, args)
end
"`base.f(args)` where `base.f` is a field access: a method call or index of an object, a handle in a struct, an index."
function ev_index_fieldbase(I::Interp, n, sc, nargout)
    base = n.base
    _check_package_function(I, sc, base)
    bb = base.base isa FieldE ? nothing : field_base(I, base.base, sc)
    if bb isa MObject
        return obj_method_call(I, bb, base.name, n.args, sc, nargout)
    end
    if base.base isa FieldE                       # a chain: read oo_.a.b.c(k) without copying oo_.a (`_ev_borrow`)
        bb, borrowed = _ev_borrow(I, base.base, sc)
        bb isa MObject && return obj_method_call(I, bb, base.name, n.args, sc, nargout)
    else
        borrowed = false
    end
    if bb isa HostOO && bb.results !== nothing && haskey(bb.results, base.name)
        v, borrowed = peek_field(bb, base.name), true
    else
        v = getfield_(I, bb, base.name)
        borrowed = borrowed && bb isa MStruct
    end
    borrowed && (v isa MObject || v isa Handle) && ((v, borrowed) = (deepcopy(v), false))
    if v isa Handle
        return call_handle(I, v, ev_arglist(I, n.args, sc), nargout)
    end
    v = _snap(v)
    args = index_args(I, v, n.args, sc)
    r = v isa MObject ? obj_index(I, v, args) : mindex(v, args)
    Any[borrowed ? deepcopy(r) : r]
end
function getfield_(I::Interp, v, name)
    v isa MObject && return obj_field(I, v, name)
    v isa HostStruct && return get_field(v, name)
    if v isa MStruct
        if !haskey(v, name)
            v._kind !== nothing && _has_field(v, name)
            merr("reference to non-existent field '$name'")
        end
        x = v[name]
        return x isa MStruct && x._kind !== nothing ? _read_marked(x) : x
    end
    v isa Tainted && arr(v)
    v isa SArray && merr(name in v.names ? "a comma-separated list (field '$name' of a struct array) cannot be used here" :
                         "invalid use of an undefined value: the struct array has no member '$name'")
    throw(Unsupported("field access '.$name' on a $(mclass(v)) value (objects and packages are not supported)", "function"))
end
"""
A struct whose kind is `read:<id of a Dynare bug>` (with `:dynare` when it holds Dynare's values): the bug is reached when MATLAB lines read it. They get it
without the mark.
"""
function _read_marked(x::MStruct)
    startswith(x._kind, "read:") || return x
    parts = split(x._kind, ':')
    dynare_bug(parts[2], length(parts) > 2)
    MStruct(x._keys, x._vals, nothing)
end
function field_base(I::Interp, b, sc)
    if b isa Id
        v = getvar(I, sc, b.name)
        if v === MISSING_
            (I.host !== nothing && host_is_param(I.host, b.name) && !I.open_world) && merr("'$(b.name)' undefined")
            throw(Unsupported("unknown variable, package or object '$(b.name)'", b.name in HOST_GLOBALS ? "results" : "function"))
        end
        v isa Tainted && throw(Unsupported("'$(b.name)' is unknown: $(v.why)", "tainted"))
    else
        v = ev(I, b, sc)
    end
    v
end
function ev(I::Interp, n::FieldE, sc)
    v, borrowed = _ev_borrow(I, n, sc)
    borrowed ? deepcopy(v) : v
end

"""
`n` evaluated without the value-semantics copy where it is a chain of field accesses into oo_: `(value, borrowed)`. A borrowed value is
the object held by the workspace's oo_ (or part of it): it is only read, and whatever leaves the expression is copied by the caller.
(oo_.a.b.(c) used to copy all of oo_.a for every read.) Objects and function handles are copied at once, as their methods may write them.
"""
function _ev_borrow(I::Interp, n, sc)
    n isa FieldE || return ev(I, n, sc), false
    b = n.base
    v, borrowed = b isa FieldE ? _ev_borrow(I, b, sc) : (field_base(I, b, sc), false)
    _ev_member(I, n, sc, v, borrowed)
end
function _field_name(I::Interp, n, sc)
    name = n.name !== nothing ? n.name : ev(I, n.dyn, sc)
    name isa AbstractString || merr("dynamic field name must be a char array")
    name
end
"Push onto `out` what `n` stands for in a list: one value, or for a field of a struct array one value per element."
function push_field!(out::Vector{Any}, I::Interp, n::FieldE, sc)
    b = n.base
    v, borrowed = b isa FieldE ? _ev_borrow(I, b, sc) : (field_base(I, b, sc), false)
    if v isa SArray
        name = _field_name(I, n, sc)
        name in v.names || merr("invalid use of an undefined value: the struct array has no member '$name'")
        for s in v.items
            push!(out, borrowed ? deepcopy(s[name]) : s[name])
        end
    else
        r, borrowed = _ev_member(I, n, sc, v, borrowed)
        push!(out, borrowed ? deepcopy(r) : r)
    end
    out
end
function _ev_member(I::Interp, n, sc, v, borrowed)
    name = _field_name(I, n, sc)
    if v isa HostOO && v.results !== nothing && haskey(v.results, name)
        r, borrowed = peek_field(v, name), true
    else
        r = getfield_(I, v, name)
        borrowed = borrowed && v isa MStruct
    end
    borrowed && (r isa MObject || r isa Handle) && return deepcopy(r), false
    r isa Array{MStruct} && return _sa_from_julia(r), false      # a struct array that JDyn's own code put into oo_ or M_
    r, borrowed
end

"Evaluate an expression that may return several values (a call). Returns a Vector{Any}."
function ev_multi(I::Interp, n, sc, nargout)
    if n isa IndexE && !n.brace
        base = n.base
        if base isa Id && getvar(I, sc, base.name) === MISSING_
            return call_node(I, base.name, n.args, nargout, sc)
        end
        if base isa FieldE
            r = _pkg_builtin(I, sc, base, n.args, nargout)
            r !== nothing && return r
            u = pkg_unit(I, sc, _pkg_chain(base))
            u !== nothing && return pkg_call(I, u, n.args, nargout, sc)
        end
        if base isa FieldE && base.name !== nothing
            return ev_index_fieldbase(I, n, sc, nargout)
        end
        if !(base isa Id) || getvar(I, sc, base.name) isa Handle
            v = ev(I, base, sc)
            v isa Handle && return call_handle(I, v, ev_arglist(I, n.args, sc), nargout)
        end
    elseif n isa Id && getvar(I, sc, n.name) === MISSING_ && !(n.name in ("nargin", "nargout"))
        return mcall(I, n.name, Any[], nargout, sc)
    elseif n isa FieldE || (n isa IndexE && n.brace && nargout > 1)
        return ev_list(I, n, sc)
    end
    Any[ev(I, n, sc)]
end

# ---- calls
_aslist(r) = r isa Vector{Any} ? r : Any[r]

function call_node(I::Interp, name, argnodes, nargout, sc)
    if haskey(LAZY, name) && !haskey(sc.funcs, name) && !haskey(dir_files(I), name)
        return _aslist(LAZY[name](I, argnodes, sc, nargout))
    end
    args = ev_arglist(I, argnodes, sc)
    mcall(I, name, args, nargout, sc)
end

function mcall(I::Interp, name, args, nargout, sc)
    f = get(sc.funcs, name, nothing)
    f !== nothing && return call_user(I, f, sc.funcs, args, nargout)
    jf = get(I.jlfuncs, name, nothing)
    jf !== nothing && return _call_julia(jf, args, nargout)
    if haskey(dir_files(I), name)
        u = unit(I, name)
        u isa ParseError && throw(Unsupported("$name.m cannot be parsed: $(u.msg)", "syntax"))
        if is_script(u)
            (!isempty(args) || nargout > 1) && merr("$name is a script")
            run_script(I, u, sc)
            return Any[]
        end
        return call_user(I, u.main, u.funcs, args, nargout)
    end
    if !isempty(args)
        r = obj_dispatch(I, name, args, nargout)
        r === nothing || return r
    end
    f = get(BUILTINS, name, nothing)
    if f === nothing && !haskey(LAZY, name) && !haskey(_ND_NAMES, name) && is_shipped(name)
        u = unit(I, name)
        u isa ParseError && throw(Unsupported("Dynare's $name.m cannot be parsed: $(u.msg)", "syntax"))
        return call_user(I, u.main, u.funcs, args, nargout)
    end
    if f !== nothing || haskey(_ND_NAMES, name)
        push!(I.scope_stack, sc)
        r = try
            ndr = nd_hook(I, name, args, nargout)
            ndr === nothing && (ndr = rng_hook(I, name, args, nargout))
            if ndr === nothing && f === nothing
                throw(_unknown_function(name, args))
            end
            ndr === nothing ? f(I, args, nargout) : ndr
        catch e
            e isa _JULIA_ERRORS ? throw(matlab_error(e)) : rethrow()
        finally
            pop!(I.scope_stack)
        end
        return _aslist(r)
    end
    haskey(LAZY, name) && return _aslist(LAZY[name](I, Any[], sc, nargout))
    (I.host !== nothing && host_is_param(I.host, name) && !I.open_world) && merr("'$name' undefined (the parameter has no value yet)")
    throw(_unknown_function(name, args))
end

_to_julia(v::Real) = Float64(v)
_to_julia(v::AbstractMatrix) = Matrix{Float64}(v)
_to_julia(v) = merr("a $(mclass(v)) value was passed to a Julia function")
_to_matlab(v::Bool) = v
_to_matlab(v::Real) = Float64(v)
_to_matlab(v::AbstractString) = String(v)
_to_matlab(v::AbstractVector) = ret(reshape(Float64.(v), :, 1))
_to_matlab(v::AbstractMatrix) = ret(Matrix{Float64}(v))
"A Julia function called from MATLAB code: several outputs are returned as a tuple."
function _call_julia(f, args, nargout)
    out = f(map(_to_julia, args)...)
    out isa Tuple ? Any[_to_matlab(v) for v in out] : Any[_to_matlab(out)]
end

function call_user(I::Interp, f::FuncDef, funcs, args, nargout)
    varargin = !isempty(f.ins) && f.ins[end] == "varargin"
    nfixed = length(f.ins) - (varargin ? 1 : 0)
    (length(args) > nfixed && !varargin) && merr("$(f.name): called with too many inputs")
    (nargout > length(f.outs) && !(!isempty(f.outs) && f.outs[end] == "varargout")) && merr("$(f.name): called with too many outputs")
    (!isempty(f.outs) && f.outs[end] == "varargout") && _unsup("varargout")
    sc = Scope(; funcs=funcs)
    for (nm, v) in zip(f.ins[1:nfixed], args)
        nm != "~" && (sc.vars[nm] = v)
    end
    if varargin
        extra = args[nfixed+1:end]
        sc.vars["varargin"] = Cell(collect(Any, extra), (1, length(extra)))
    end
    sc.nargin, sc.nargout = length(args), nargout
    I.depth += 1
    if I.depth > 60
        I.depth -= 1
        merr("maximum recursion depth exceeded")
    end
    push!(I.scope_stack, sc)
    try
        run_body(I, f, sc)
    catch e
        if e isa ReturnSig
        elseif e isa BreakSig || e isa ContinueSig
            merr("break/continue outside a loop")
        else
            rethrow()
        end
    finally
        I.depth -= 1
        pop!(I.scope_stack)
    end
    outs = Any[]
    for (i, o) in enumerate(f.outs[1:min(end, max(nargout, 1))])
        v = get(sc.vars, o, MISSING_)
        if v === MISSING_
            (i == 1 && nargout == 0) && break
            merr("$(f.name): output argument '$o' is not assigned")
        end
        v isa Tainted && arr(v)
        push!(outs, v)
    end
    outs
end

function call_handle(I::Interp, h::Handle, args, nargout)
    tick(I)
    if h.name !== nothing
        sc0 = Scope(; funcs=something(h.files, Dict{String,Any}()))
        u = occursin('.', h.name) ? pkg_unit(I, sc0, String.(split(h.name, '.'))) : nothing
        u === nothing || return call_user(I, u.main, u.funcs, args, nargout)
        return mcall(I, h.name, args, nargout, sc0)
    end
    length(args) > length(h.params) && merr("anonymous function called with too many inputs")
    sc = Scope(copy(h.env); funcs=something(h.files, Dict{String,Any}()))
    for (nm, v) in zip(h.params, args)
        nm != "~" && (sc.vars[nm] = v)
    end
    push!(I.scope_stack, sc)
    try
        return run_multi(I, h.body, sc, nargout)
    finally
        pop!(I.scope_stack)
    end
end

"Julia callable for a function argument of fzero/fsolve (handle or function name)."
function mcallable(I::Interp, f)
    f isa Handle && return (a...) -> _one(call_handle(I, f, collect(Any, a), 1))
    if f isa AbstractString && occursin(r"^[A-Za-z_]\w*$", f)
        sc = I.scope_stack[end]
        return (a...) -> _one(mcall(I, f, collect(Any, a), 1, sc))
    end
    merr("a function handle or function name is required")
end
_one(r) = isempty(r) ? merr("function returns no value") : r[1]

# ---- statements
function run_script(I::Interp, u::Unit, sc::Scope)
    saved = sc.funcs
    sc.funcs = merge(saved, u.funcs)
    try
        exec_block(I, u.body, sc)
    catch e
        e isa ReturnSig || rethrow()
    finally
        sc.funcs = saved
    end
end
"Body of an `eval`."
function run_parsed(I::Interp, body, sc, nout)
    if nout > 0
        (length(body) != 1 || !(body[1] isa ExprStmt)) && merr("eval: the string must be an expression when outputs are requested")
        return ev_multi(I, body[1].e, sc, nout)
    end
    exec_block(I, body, sc)
    Any[]
end
function run_eval(I::Interp, code, sc, nout)
    code isa AbstractString || throw(Unsupported("eval of a non-string", "eval"))
    body, funcs = try
        mparse(String(code))
    catch e
        e isa ParseError || rethrow()
        throw(Unsupported("eval: cannot parse $(repr(first(code, 60))): $(e.msg)", "eval"))
    end
    run_parsed(I, body, sc, nout)
end

exec_block(I::Interp, stmts, sc) = (for s in stmts; mexec(I, s, sc); end)

function mexec(I::Interp, s, sc)
    tick(I)
    if s isa Assign || s isa ExprStmt || s isa CommandS || s isa GlobalS || s isa Unparsed
        return exec_simple(I, s, sc)
    end
    if s isa IfS
        for (cond, body) in s.clauses
            truth(ev(I, cond, sc)) && return exec_block(I, body, sc)
        end
        return exec_block(I, s.orelse, sc)
    end
    if s isa ForS
        values = for_values(I, s, sc)
        isempty(values) && setvar(I, sc, s.var, I.empty_loop_value)
        for v in values
            tick(I)
            setvar(I, sc, s.var, v)
            try
                exec_block(I, s.body, sc)
            catch e
                e isa BreakSig && break
                e isa ContinueSig && continue
                rethrow()
            end
        end
        return nothing
    end
    if s isa WhileS
        while truth(ev(I, s.cond, sc))
            tick(I)
            try
                exec_block(I, s.body, sc)
            catch e
                e isa BreakSig && break
                e isa ContinueSig && continue
                rethrow()
            end
        end
        return nothing
    end
    if s isa SwitchS
        body = switch_body(I, s, sc)
        return (body === nothing || isempty(body)) ? nothing : exec_block(I, body, sc)
    end
    if s isa TryS
        saved_scopes, saved_end, saved_depth = length(I.scope_stack), length(I.end_stack), I.depth
        try
            return exec_block(I, s.body, sc)
        catch e0
            e = matlab_error(e0)                 # a Julia exception from an operator is a MATLAB error too
            e isa MatlabError || (e === e0 ? rethrow() : throw(e))
            resize!(I.scope_stack, saved_scopes)
            resize!(I.end_stack, saved_end)
            I.depth = saved_depth
            if s.ident !== nothing
                setvar(I, sc, s.ident, MStruct(["message" => e.msg, "identifier" => e.id, "stack" => MStruct()]))
            end
            return exec_block(I, s.handler, sc)
        end
    end
    s isa BreakS && throw(BreakSig())
    s isa ContinueS && throw(ContinueSig())
    s isa ReturnS && throw(ReturnSig())
    s isa DynS && _unsup("Dynare statement inside a function")
    _unsup("statement $(typeof(s))")
end

for_values(I::Interp, s, sc) = for_values_of(I, ev(I, s.e, sc))
function for_values_of(I::Interp, v)
    I.empty_loop_value = (v isa AbstractMatrix && size(v) == (0, 0)) ? zeros(0, 0) : zeros(1, 0)
    v isa MStruct && return Any[v]
    if v isa SArray
        r, c = v.shape
        return r * c == 0 ? Any[] : Any[_sarray(v.names, v.items[(j-1)*r+1:j*r], (r, 1)) for j in 1:c]
    end
    if v isa Cell
        v.shape[1] <= 1 || _unsup("for over a cell matrix")
        return Any[Cell(Any[x], (1, 1)) for x in v.items]
    end
    v isa AbstractString && return Any[string(c) for c in v]
    is_nd(v) && (v = reshape(v, size(v, 1), :))
    a = arr(v)
    isempty(a) && return Any[]
    size(a, 1) == 1 && return Any[eltype(a) == Bool ? x : Float64(x) for x in a[1, :]]
    Any[ret(a[:, j:j]) for j in 1:size(a, 2)]
end

function switch_body(I::Interp, s, sc)
    v = ev(I, s.e, sc)
    function mmatch(c)
        c isa Cell && return any(mmatch(x) for x in c.items)
        if v isa AbstractString || c isa AbstractString
            return v isa AbstractString && c isa AbstractString && v == c
        end
        a, b = arr(v), arr(c)
        length(a) != 1 && _unsup("switch on an array")
        length(b) == 1 && a[1] == b[1]
    end
    for (ce, body) in s.cases
        mmatch(ev(I, ce, sc)) && return body
    end
    s.default
end

function exec_simple(I::Interp, s, sc)
    if s isa Assign
        tg = s.targets
        if length(tg) == 1 && !s.list
            rhs = s.rhs
            if rhs isa MatrixLit && isempty(rhs.rows) && tg[1] isa IndexE && !tg[1].brace
                return assign_to(I, tg[1], zeros(0, 0), sc)        # x(idx) = []
            end
            vals = ev_multi(I, rhs, sc, 1)
            isempty(vals) && merr("the right-hand side of the assignment returns no value")
            return assign_to(I, tg[1], vals[1], sc)
        end
        any(_cs_target, tg) && (tg = _expand_targets(I, tg, sc))
        vals = ev_multi(I, s.rhs, sc, length(tg))
        last = something(findlast(x -> x !== nothing, tg), 0)
        length(vals) < last && merr("the right-hand side returns $(length(vals)) value(s), $last requested")
        for (x, v) in zip(tg, vals)
            x === nothing || assign_to(I, x, v, sc)
        end
        return nothing
    end
    if s isa ExprStmt
        e = s.e
        vals = ev_multi(I, e, sc, 0)
        (!isempty(vals) && !(e isa Id)) && (sc.vars["ans"] = vals[1])
        return nothing
    end
    s isa CommandS && return command(I, s, sc)
    if s isa GlobalS
        for nm in s.names
            haskey(sc.vars, nm) && _unsup("global declaration of the existing local variable '$nm'")
            (nm in HOST_GLOBALS && I.host === nothing) && throw(Unsupported("global $nm without a model", "function"))
            push!(sc.global_names, nm)
            haskey(I.globals, nm) || (I.globals[nm] = zeros(0, 0))
        end
        return nothing
    end
    s isa Unparsed && throw(Unsupported("cannot parse: $(s.why)", "syntax"))
    _unsup("statement $(typeof(s))")
end

function command(I::Interp, s, sc)
    name, args = s.name, split(s.args)
    if name in ("clear", "clearvars")
        if any(a -> startswith(a, "-") || a in ("all", "global", "functions", "classes", "mex", "java", "import"), args)
            throw(Unsupported("'$(join(split(something(s.text, "clear")), " "))' (clears more than local variables)", "eval"))
        end
        if isempty(args) || args == ["variables"]
            empty!(sc.vars)
        else
            for a in args
                if occursin('*', a) || occursin('?', a)
                    pat = Regex("^" * replace(replace(replace(a, r"([.+^$()\[\]{}|\\])" => s"\\\1"), "*" => ".*"), "?" => ".") * "\$")
                    for k in [k for k in keys(sc.vars) if occursin(pat, k)]
                        delete!(sc.vars, k)
                    end
                elseif haskey(sc.vars, a)
                    delete!(sc.vars, a)
                end
            end
        end
        return nothing
    end
    name == "load" && return load_file(I, collect(String, args), sc)
    if name == "addpath"
        _addpath(I, Any[Str(String(strip(a, ['\'', '"'])), false) for a in args], sc, 0)
        return nothing
    end
    if name in ("save", "delete")          # `delete file.mat` as delete('file.mat') (run by dynare() only, src/matlab/builtins_extra.jl)
        push!(I.scope_stack, sc)
        try
            BUILTINS[name](I, Any[String(strip(a, ['\'', '"'])) for a in args], 0)
            return nothing
        finally
            pop!(I.scope_stack)
        end
    end
    if name == "dynare" && haskey(BUILTINS, "dynare")        # `dynare model noclearall` in a driver script (src/matlab_driver.jl)
        push!(I.scope_stack, sc)
        try
            return BUILTINS["dynare"](I, Any[String(a) for a in args], 0)
        finally
            pop!(I.scope_stack)
        end
    end
    if name == "prior" && haskey(BUILTINS, "prior")           # `prior plot table moments` (matlab/cli/prior.m: the words are its arguments)
        push!(I.scope_stack, sc)
        try
            return BUILTINS["prior"](I, Any[String(a) for a in args], 0)
        finally
            pop!(I.scope_stack)
        end
    end
    if name == "plot_contributions"                          # `plot_contributions eq ds1 ds0`: the dseries are variables of the caller
        push!(I.scope_stack, sc)
        try
            return BUILTINS[name](I, Any[String(strip(a, ['\'', '"'])) for a in args], 0)
        finally
            pop!(I.scope_stack)
        end
    end
    if name == "run"
        push!(I.scope_stack, sc)
        try
            return BUILTINS["run"](I, Any[strip(join(args, " "), ['\'', '"'])], 0)
        finally
            pop!(I.scope_stack)
        end
    end
    if name == "set_historical_values" && length(args) == 2   # command syntax: the dseries is a variable of the caller, the period a date literal
        v = getvar(I, sc, String(args[1]))
        v === MISSING_ && merr("'$(args[1])' undefined")
        push!(I.scope_stack, sc)
        try
            return BUILTINS["set_historical_values"](I, Any[v, String(strip(args[2], ['\'', '"']))], 0)
        finally
            pop!(I.scope_stack)
        end
    end
    if name in _GFX_COMMANDS         # `hold on`, `close all`, `axis tight`, `print -dpng f.png` (src/matlab/graphics.jl)
        push!(I.scope_stack, sc)
        try
            BUILTINS[name](I, Any[String(strip(x, ['\'', '"'])) for x in args], 0)
            return nothing
        finally
            pop!(I.scope_stack)
        end
    end
    if name == "rng"; mcall(I, "rng", Any[a for a in args], 0, sc); return nothing; end
    name in ("disp", "warning") && return _console_command(I, name, args)
    haskey(LAZY, name) && LAZY[name] === _noop && return nothing
    haskey(LAZY, name) && return LAZY[name](I, Any[], sc, 0)
    throw(Unsupported("command '$name'", "function"))
end

load_file(I::Interp, args, sc) = I.load_hook === nothing ? throw(Unsupported("load", "file")) : I.load_hook(I, args, sc)

_cs_target(t) = t isa FieldE || (t isa IndexE && t.brace)
"The value an assignment target starts from, for counting the elements of a comma-separated list; `nothing` if there is none."
function _cs_value(I::Interp, e, sc)
    if e isa Id
        v = getvar(I, sc, e.name)
        return v === MISSING_ ? nothing : v
    end
    v = _cs_value(I, e.base, sc)
    v === nothing && return nothing
    if e isa FieldE
        name = _field_name(I, e, sc)
        v isa MStruct && return get(v, name, nothing)
        v isa HostStruct && return try peek_field(v, name) catch; nothing end
        return nothing
    end
    args = index_args(I, v, e.args, sc)
    try
        e.brace ? index_brace(v, args) : mindex(v, args)
    catch x
        x isa MatlabError || rethrow()
        nothing
    end
end
"""
The targets of `[...] = rhs` with `s.name` of a struct array and `c{idx}` written out as one target per element: `[s.a] = deal(1, 2)`,
`[c{1:2}] = size(x)`.
"""
function _expand_targets(I::Interp, tgs, sc)
    out = Any[]
    for t in tgs
        if t isa FieldE
            b = t.base
            if b isa IndexE && !b.brace && length(b.args) == 1          # s(1:2).a: the elements the subscript names
                whole = _cs_value(I, b.base, sc)
                if whole === nothing || _is_struct(whole)
                    args = index_args(I, whole, b.args, sc)
                    n = whole === nothing ? 0 : prod(shape_of(whole))
                    ks = _lin_index(args[1], n; grow=true)
                    if length(ks) != 1
                        for k in ks
                            push!(out, FieldE(IndexE(b.base, Any[Num(Float64(k))], false), t.name, t.dyn))
                        end
                        continue
                    end
                    push!(out, t)
                    continue
                end
            end
            v = _cs_value(I, b, sc)
            if v isa SArray
                for k in 1:length(v)
                    push!(out, FieldE(IndexE(t.base, Any[Num(Float64(k))], false), t.name, t.dyn))
                end
                continue
            end
        elseif t isa IndexE && t.brace
            v = _cs_value(I, t.base, sc)
            args = index_args(I, v, t.args, sc)
            ks = if length(args) == 1
                args[1] === COLON ? (v === nothing ? _unsup("[c{:}] = ... for an undefined c") : collect(1:prod(shape_of(v)))) :
                                    _lin_index(args[1], 0; grow=true)
            else
                nothing
            end
            if ks !== nothing
                for k in ks
                    push!(out, IndexE(t.base, Any[Num(Float64(k))], true))
                end
                continue
            end
            _unsup("a comma-separated list on the left with several subscripts")
        end
        push!(out, t)
    end
    out
end

function assign_to(I::Interp, t, value, sc)
    value isa Tainted && arr(value)
    t isa Id && return setvar(I, sc, t.name, value)
    chain = Any[]
    e = t
    while !(e isa Id)
        push!(chain, e)
        e = e.base
    end
    reverse!(chain)
    cur = getvar(I, sc, e.name)
    cur === MISSING_ && (cur = nothing)
    new = _assign_chain(I, cur, chain, 1, value, sc)
    setvar(I, sc, e.name, new)
end

function _assign_chain(I::Interp, cur, chain, i, value, sc)
    cur isa Tainted && arr(cur)
    cur isa MObject && return obj_assign(I, cur, chain, i, value, sc)
    acc = chain[i]
    last = i == length(chain)
    if acc isa FieldE
        name = acc.name !== nothing ? acc.name : ev(I, acc.dyn, sc)
        name isa AbstractString || merr("dynamic field name must be a char array")
        if cur isa HostStruct
            cur isa HostOptions && cur.results !== nothing && return _assign_option!(I, cur, String(name), chain, i, value, sc)
            if !last && i == length(chain) - 1 && chain[i+1] isa IndexE && !chain[i+1].brace && can_assign_sub(cur)
                sub = peek_field(cur, name; raw=true)
                args = index_args(I, sub, chain[i+1].args, sc)
                assign_sub!(cur, name, args, value)
                return cur
            end
            # options_.<struct>.<leaf> = v after a Dynare command was given options of that struct (`unknown`): the assignment creates the struct
            # with the leaf alone; the workspace merges it into the struct the command left (_apply_matlab_options!), so a perfect-foresight
            # command's `homotopy_max_completion_share = 0.8` is overwritten by the file's own `options_.simul.homotopy_max_completion_share = 1`.
            # Without this the assignment was dropped silently and the stale value of the command stayed (pfwee_marginal_linearization).
            sub_of() = (cur isa HostOptions && name in cur.unknown && chain[i+1] isa FieldE) ? nothing : peek_field(cur, name)
            set_field!(cur, name, last ? value : _assign_chain(I, sub_of(), chain, i + 1, value, sc))
            return cur
        end
        (cur === nothing || (cur isa AbstractMatrix && isempty(cur))) && (cur = MStruct())
        cur isa SArray && merr("invalid use of a struct array in a field assignment: name the element, as in s(i).$name")
        cur isa MStruct || merr("field assignment to a $(mclass(cur)) value")
        s = clone(cur)
        s[name] = last ? value : _assign_chain(I, get(s, name, nothing), chain, i + 1, value, sc)
        return s
    end
    args = index_args(I, cur, acc.args, sc)
    if acc.brace
        last && return assign_brace(cur, args, value)
        sub = try
            cur isa Cell ? index_brace(cur, args) : nothing
        catch e
            e isa MatlabError || rethrow()
            nothing
        end
        return assign_brace(cur, args, _assign_chain(I, sub, chain, i + 1, value, sc))
    end
    blank = cur === nothing || (cur isa AbstractMatrix && size(cur) == (0, 0))
    if last
        (cur isa MStruct || cur isa SArray || (blank && _is_struct(value))) && return _sa_assign(cur, args, value)
        return assign_index(cur, args, value)
    end
    if (cur === nothing || cur isa MStruct) && all(x -> x isa Real && x == 1, args)
        return _assign_chain(I, cur, chain, i + 1, value, sc)
    end
    (blank || _is_struct(cur)) && return _sa_element(I, cur, args, chain, i, value, sc)
    merr("invalid use of an indexed field assignment on a $(mclass(cur)) value")
end

"Run MATLAB source in a fresh interpreter (no model); returns the workspace. `replicate_dynare_bugs`: as in `dynare()`, for the dseries functions."
function mrun(text; variables=Dict{String,Any}(), directory=nothing, rng=nothing, replicate_dynare_bugs::Bool=false)
    I = Interp(directory)
    replicate_dynare_bugs && (I.globals["replicate_dynare_bugs"] = true)
    rng === nothing || (I.rng = rng === :octave ? OctaveRNG(0) : rng isa OctaveRNG ? rng : throw(ArgumentError("rng must be :octave or an OctaveRNG")))
    merge!(I.base.vars, variables)
    body, funcs = mparse(text)
    I.base.funcs = funcs
    try
        exec_block(I, body, I.base)
    catch e
        e isa ReturnSig || rethrow()
    end
    I.base.vars
end

bi!("clear", "clearvars") do I, a, nout
    (nout > 0 || !all(x -> x isa AbstractString, a)) && merr("clear: arguments must be char arrays")
    c = CommandS("clear", join(a, " "), "clear " * join(a, " "))
    r = command(I, c, I.scope_stack[end])
    r === nothing ? Any[] : r
end
bi!("load") do I, a, nout
    if nout > 0 && !isempty(a) && all(x -> x isa AbstractString, a)
        return _load_to_struct(I, a)
    end
    (nout > 0 || isempty(a) || !all(x -> x isa AbstractString, a)) && throw(Unsupported("load with an output or computed arguments", "file"))
    r = load_file(I, collect(String, a), I.scope_stack[end])
    r === nothing ? Any[] : r
end

# host interface defaults (overridden for the Dynare host in session.jl)
function host_M end
function host_options end
function host_oo end
function host_is_param end
function host_set_param end
function host_get_param end
function host_set_shock_stderr end
function snapshot end
function restore! end
function get_field end
function has_field end
function field_names end
function peek_field end
function set_field! end
function assign_sub! end
can_assign_sub(::Any) = false
