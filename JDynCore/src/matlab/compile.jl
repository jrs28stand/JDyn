# Compiled MATLAB: hot user functions and anonymous functions run as Julia closures instead of being walked node by node.
#
# Design (docs/COMPILE_PROGRESS.md): the tree walker in interp.jl spends its time on dispatch over node types, `Dict{String}` look-ups of
# the operators and of `ev_list`'s one-element vectors, not in the arithmetic. A node here is turned ONCE into a closure
# `(I, sc) -> value` that calls the very same primitives (`plus`, `times`, `power`, `mindex`, `mcall`, `setvar`, `truth`, ... with the
# same arguments in the same order, the same `tick` per statement and loop pass, the same `end` stack, the same error texts), so the
# result is bit-identical to the interpreter in both modes: no arithmetic is re-implemented. A node kind or a shape this file does not
# treat is NOT translated: its closure calls the interpreter's `ev`/`ev_multi`/`mexec` on that node (per-node fallback), and the
# pieces around it stay compiled. Name resolution (variable, local function, `.m` file, builtin) stays dynamic exactly as in `mcall`.
#
# A function is compiled when it has been called `COMPILE_THRESHOLD` times (default 3; `JDYN_COMPILE_THRESHOLD`), so a file run once
# or twice is only interpreted. `JDYN_COMPILE_MATLAB=0` (or `set_compile_matlab!(false)`) turns compilation and the parse cache off.
# Caches: parsed units by file path (re-read and compared as text on each use, so an edited file is parsed again) and compiled closures by syntax-tree node
# identity (a re-parsed file has new nodes); `clear_compiled_matlab!()` (called by `release!()`) empties both.

const COMPILE_ON = Ref(true)
const COMPILE_THRESHOLD = Ref(3)
const _COMPILE_LOCK = ReentrantLock()

"Turn the compiled-MATLAB path (and the parse cache of function files) on or off; returns the previous setting."
function set_compile_matlab!(on::Bool)
    old = COMPILE_ON[]
    COMPILE_ON[] = on
    old
end

function _init_compile!()
    COMPILE_ON[] = get(ENV, "JDYN_COMPILE_MATLAB", "1") != "0"
    VERIFY[] = get(ENV, "JDYN_COMPILE_VERIFY", "0") == "1"
    t = tryparse(Int, get(ENV, "JDYN_COMPILE_THRESHOLD", "3"))
    COMPILE_THRESHOLD[] = t === nothing ? 3 : max(t, 1)
    nothing
end

mutable struct CEntry
    calls::Int
    fn::Any            # nothing (not yet), a closure, or false (compilation failed)
    native::Int        # nodes translated
    fallback::Int      # nodes left to the interpreter
end
CEntry() = CEntry(0, nothing, 0, 0)

const _CBODY = IdDict{Any,CEntry}()       # FuncDef -> compiled body
const _CMULTI = IdDict{Any,CEntry}()      # body expression of an anonymous function -> compiled `ev_multi`
const _UNIT_CACHE = Dict{String,Tuple{String,Any}}()
const _FALLBACK_KINDS = Dict{String,Int}()
const _COMPILE_STATS = Dict{Symbol,Int}()  # :compiled, :failed, :compile_ns

function clear_compiled_matlab!()
    lock(_COMPILE_LOCK) do
        empty!(_CBODY); empty!(_CMULTI); empty!(_UNIT_CACHE)
    end
    nothing
end

"Parsed `.m` file `path` (a `Unit`), shared by every interpreter while the file's text is unchanged; throws `ParseError`."
function parsed_unit(path::AbstractString)
    p = String(path)
    text = read(p, String)
    if COMPILE_ON[]
        c = lock(() -> get(_UNIT_CACHE, p, nothing), _COMPILE_LOCK)
        c !== nothing && c[1] == text && return c[2]
    end
    body, funcs = mparse(text)
    u = Unit(p, body, funcs)
    if COMPILE_ON[]
        lock(_COMPILE_LOCK) do
            length(_UNIT_CACHE) > 2000 && empty!(_UNIT_CACHE)
            _UNIT_CACHE[p] = (text, u)
        end
    end
    u
end

# ---------------------------------------------------------------------- compile-time bookkeeping
mutable struct CCtx
    native::Int
    fallback::Int
end
_nat!(c::CCtx) = (c.native += 1; nothing)
function _fb!(c::CCtx, n)
    c.fallback += 1
    k = string(nameof(typeof(n)))
    lock(_COMPILE_LOCK) do
        _FALLBACK_KINDS[k] = get(_FALLBACK_KINDS, k, 0) + 1
    end
    nothing
end

"An argument that cannot evaluate `end` (so that no entry of the `end` stack is needed): numbers, identifiers and operators on them."
_simple_arg(a) = a isa Num || a isa Id || (a isa Unop && _simple_arg(a.e)) || (a isa Binop && _simple_arg(a.l) && _simple_arg(a.r))

# ---------------------------------------------------------------------- expressions
function cx(n, c::CCtx)::Function
    if n isa Num
        _nat!(c); v = n.v
        return (I, sc) -> v
    elseif n isa Str
        _nat!(c); v = n.v
        return (I, sc) -> v
    elseif n isa Id
        _nat!(c)
        name = n.name
        return function (I, sc)
            v = get(sc.vars, name, MISSING_)
            (v !== MISSING_ && !(v isa Tainted)) && return v
            ev(I, n, sc)
        end
    elseif n isa Unop
        _nat!(c)
        ce = cx(n.e, c); op = n.op
        return (I, sc) -> _unop(I, op, ce(I, sc))
    elseif n isa Binop
        op = n.op
        if op == "&&" || op == "||"
            _nat!(c)
            cl, cr = cx(n.l, c), cx(n.r, c)
            isand = op == "&&"
            return function (I, sc)
                a = _sc_bool(cl(I, sc))
                isand != a && return a
                _sc_bool(cr(I, sc))
            end
        end
        haskey(_BIN, op) || (_fb!(c, n); return (I, sc) -> ev(I, n, sc))
        _nat!(c)
        cl, cr = cx(n.l, c), cx(n.r, c)
        f = _BIN[op]
        # Float64 op Float64 for + - * / .* ./ is `_ew(op, a, b)` = `op(Float64(a), Float64(b))` in values.jl: the same IEEE operation
        fast = op == "+" ? (+) : op == "-" ? (-) : (op == "*" || op == ".*") ? (*) : (op == "/" || op == "./") ? (/) : nothing
        if fast !== nothing
            return function (I, sc)
                l = cl(I, sc)
                r = cr(I, sc)
                (l isa Float64 && r isa Float64) && return fast(l, r)
                (l isa MObject || r isa MObject) && return obj_binop(I, op, l, r)
                f(l, r)
            end
        end
        return function (I, sc)
            l = cl(I, sc)
            r = cr(I, sc)
            (l isa MObject || r isa MObject) && return obj_binop(I, op, l, r)
            f(l, r)
        end
    elseif n isa MatrixLit
        _nat!(c)
        hasdq = [any(e -> e isa Str && e.dq, row) for row in n.rows]
        cls = [carglist(row, c) for row in n.rows]
        nrows = length(n.rows)
        return function (I, sc)
            rows = Any[]
            for i in 1:nrows
                hasdq[i] && _unsup("string objects (double quotes) in a concatenation")
                push!(rows, _mrow(I, cls[i](I, sc)))
            end
            length(rows) != 1 ? mvcat(rows) : rows[1]
        end
    elseif n isa AnonFunc
        _nat!(c)
        names = setdiff(Set(x.name for x in walk(n.body) if x isa Id), Set(n.params))
        return function (I, sc)
            env = Dict{String,Any}()
            for nm in names
                v = getvar(I, sc, nm)
                v === MISSING_ || (env[nm] = _snap(v))
            end
            Handle(I, n.params, n.body, env, nothing, sc.funcs)
        end
    elseif n isa IndexE && n.base isa Id && !n.brace
        _nat!(c)
        name = n.base.name
        argc = cindexargs(n.args, c)
        alc = carglist(n.args, c)
        argnodes = n.args
        return function (I, sc)
            v = getvar(I, sc, name)
            if v === MISSING_
                r = call_node_c(I, name, argnodes, alc, 1, sc)
                isempty(r) && merr("'$name' returns no value")
                return r[1]
            end
            (v isa Tainted || v isa Handle) && return ev(I, n, sc)
            v = _snap(v)
            args = argc(I, v, sc)
            v isa MObject && return obj_index(I, v, args)
            mindex(v, args)
        end
    end
    _fb!(c, n)
    (I, sc) -> ev(I, n, sc)
end

"The arguments of a call or of `[ ]`: `ev_arglist` with each argument compiled."
function carglist(argnodes, c::CCtx)::Function
    kinds = UInt8[]
    cls = Function[]
    nodes = Any[]
    for a in argnodes
        if a isa ColonAll
            push!(kinds, 1); push!(cls, (I, sc) -> nothing); push!(nodes, a)
        elseif a isa FieldE                       # a comma-separated list when its base is a struct array
            _fb!(c, a)
            push!(kinds, 3); push!(cls, (I, sc) -> nothing); push!(nodes, a)
        elseif a isa IndexE && a.brace
            _fb!(c, a)
            push!(kinds, 2); push!(cls, (I, sc) -> nothing); push!(nodes, a)
        else
            push!(kinds, 0); push!(cls, cx(a, c)); push!(nodes, a)
        end
    end
    na = length(kinds)
    return function (I, sc)
        out = Any[]
        for i in 1:na
            k = kinds[i]
            if k == 0
                push!(out, cls[i](I, sc))
            elseif k == 1
                push!(out, ":")
            elseif k == 3
                push_field!(out, I, nodes[i], sc)
            else
                append!(out, ev_list(I, nodes[i], sc))
            end
        end
        out
    end
end

"`index_args(I, v, argnodes, sc)` with each argument compiled: `(I, v, sc) -> Vector{Any}`."
function cindexargs(argnodes, c::CCtx)::Function
    n = length(argnodes)
    kinds = UInt8[]                    # 0 colon, 1 number, 2 simple expression, 3 expression that may use `end`
    vals = Any[]
    cls = Function[]
    for a in argnodes
        if a isa ColonAll
            push!(kinds, 0); push!(vals, nothing); push!(cls, (I, sc) -> nothing)
        elseif a isa Num
            push!(kinds, 1); push!(vals, a.v); push!(cls, (I, sc) -> nothing)
        else
            push!(kinds, _simple_arg(a) ? 2 : 3); push!(vals, nothing); push!(cls, cx(a, c))
        end
    end
    return function (I, v, sc)
        out = Any[]
        for k in 1:n
            kd = kinds[k]
            if kd == 0
                push!(out, COLON)
            elseif kd == 1
                push!(out, vals[k])
            elseif kd == 2
                push!(out, cls[k](I, sc))
            else
                push!(I.end_stack, (v, k, n))
                try
                    push!(out, cls[k](I, sc))
                finally
                    pop!(I.end_stack)
                end
            end
        end
        out
    end
end

"`call_node` with the arguments compiled (`alc`)."
function call_node_c(I::Interp, name, argnodes, alc, nargout, sc)
    if haskey(LAZY, name) && !haskey(sc.funcs, name) && !haskey(dir_files(I), name)
        return _aslist(LAZY[name](I, argnodes, sc, nargout))
    end
    args = alc(I, sc)
    mcall(I, name, args, nargout, sc)
end

"`ev_multi` compiled: `(I, sc, nargout) -> Vector{Any}`."
function cmulti(n, c::CCtx)::Function
    if n isa IndexE && !n.brace && n.base isa Id
        name = n.base.name
        alc = carglist(n.args, c)
        ce = cx(n, c)
        argnodes = n.args
        return function (I, sc, nargout)
            v = getvar(I, sc, name)
            v === MISSING_ && return call_node_c(I, name, argnodes, alc, nargout, sc)
            v isa Handle && return call_handle(I, v, alc(I, sc), nargout)
            Any[ce(I, sc)]
        end
    elseif n isa IndexE && !n.brace
        _fb!(c, n)
        return (I, sc, nargout) -> ev_multi(I, n, sc, nargout)
    elseif n isa FieldE
        _fb!(c, n)
        return (I, sc, nargout) -> ev_list(I, n, sc)
    elseif n isa IndexE && n.brace
        ce = cx(n, c)
        return (I, sc, nargout) -> nargout > 1 ? ev_list(I, n, sc) : Any[ce(I, sc)]
    elseif n isa Id
        name = n.name
        ce = cx(n, c)
        special = name in ("nargin", "nargout")
        return function (I, sc, nargout)
            if !special && getvar(I, sc, name) === MISSING_
                return mcall(I, name, Any[], nargout, sc)
            end
            Any[ce(I, sc)]
        end
    end
    ce = cx(n, c)
    (I, sc, nargout) -> Any[ce(I, sc)]
end

# ---------------------------------------------------------------------- statements
function cstmt(s, c::CCtx)::Function
    if s isa Assign && length(s.targets) == 1 && !s.list
        tg = s.targets[1]
        rhs = s.rhs
        if rhs isa MatrixLit && isempty(rhs.rows) && tg isa IndexE && !tg.brace
            _fb!(c, s)
            return (I, sc) -> mexec(I, s, sc)
        end
        _nat!(c)
        cm = cmulti(rhs, c)
        if tg isa Id
            name = tg.name
            return function (I, sc)
                tick(I)
                vals = cm(I, sc, 1)
                isempty(vals) && merr("the right-hand side of the assignment returns no value")
                value = vals[1]
                value isa Tainted && arr(value)
                setvar(I, sc, name, value)
                nothing
            end
        end
        return function (I, sc)
            tick(I)
            vals = cm(I, sc, 1)
            isempty(vals) && merr("the right-hand side of the assignment returns no value")
            assign_to(I, tg, vals[1], sc)
            nothing
        end
    elseif s isa Assign
        _nat!(c)
        targets = s.targets
        cm = cmulti(s.rhs, c)
        cs = any(_cs_target, targets)
        return function (I, sc)
            tick(I)
            tgs = cs ? _expand_targets(I, targets, sc) : targets
            last = something(findlast(x -> x !== nothing, tgs), 0)
            vals = cm(I, sc, length(tgs))
            length(vals) < last && merr("the right-hand side returns $(length(vals)) value(s), $last requested")
            for (x, v) in zip(tgs, vals)
                x === nothing || assign_to(I, x, v, sc)
            end
            nothing
        end
    elseif s isa ExprStmt
        _nat!(c)
        cm = cmulti(s.e, c)
        isid = s.e isa Id
        return function (I, sc)
            tick(I)
            vals = cm(I, sc, 0)
            (!isempty(vals) && !isid) && (sc.vars["ans"] = vals[1])
            nothing
        end
    elseif s isa IfS
        _nat!(c)
        conds = Function[cx(cd, c) for (cd, _) in s.clauses]
        bodies = Function[cblock(b, c) for (_, b) in s.clauses]
        orelse = cblock(s.orelse, c)
        nc = length(conds)
        return function (I, sc)
            tick(I)
            for i in 1:nc
                truth(conds[i](I, sc)) && return bodies[i](I, sc)
            end
            orelse(I, sc)
        end
    elseif s isa ForS
        _nat!(c)
        ce = cx(s.e, c); body = cblock(s.body, c); var = s.var
        return function (I, sc)
            tick(I)
            values = for_values_of(I, ce(I, sc))
            isempty(values) && setvar(I, sc, var, I.empty_loop_value)
            for v in values
                tick(I)
                setvar(I, sc, var, v)
                try
                    body(I, sc)
                catch e
                    e isa BreakSig && break
                    e isa ContinueSig && continue
                    rethrow()
                end
            end
            nothing
        end
    elseif s isa WhileS
        _nat!(c)
        cc = cx(s.cond, c); body = cblock(s.body, c)
        return function (I, sc)
            tick(I)
            while truth(cc(I, sc))
                tick(I)
                try
                    body(I, sc)
                catch e
                    e isa BreakSig && break
                    e isa ContinueSig && continue
                    rethrow()
                end
            end
            nothing
        end
    end
    _fb!(c, s)
    (I, sc) -> mexec(I, s, sc)
end

function cblock(stmts, c::CCtx)::Function
    cs = Function[cstmt(s, c) for s in stmts]
    n = length(cs)
    n == 0 && return (I, sc) -> nothing
    n == 1 && return cs[1]
    return function (I, sc)
        for f in cs
            f(I, sc)
        end
        nothing
    end
end

# ---------------------------------------------------------------------- entry points used by the interpreter
function _compile_entry!(tbl, key, builder)
    COMPILE_ON[] || return nothing
    e = lock(_COMPILE_LOCK) do
        length(tbl) > 20000 && empty!(tbl)
        get!(CEntry, tbl, key)
    end
    e.fn === false && return nothing
    e.fn === nothing || return e.fn
    e.calls += 1
    e.calls < COMPILE_THRESHOLD[] && return nothing
    t0 = time_ns()
    c = CCtx(0, 0)
    try
        e.fn = builder(c)
        e.native, e.fallback = c.native, c.fallback
        lock(_COMPILE_LOCK) do
            _COMPILE_STATS[:compiled] = get(_COMPILE_STATS, :compiled, 0) + 1
            _COMPILE_STATS[:compile_ns] = get(_COMPILE_STATS, :compile_ns, 0) + Int(time_ns() - t0)
        end
    catch err
        e.fn = false
        lock(_COMPILE_LOCK) do
            _COMPILE_STATS[:failed] = get(_COMPILE_STATS, :failed, 0) + 1
        end
        @debug "MATLAB compilation failed; interpreting" exception = err
        return nothing
    end
    e.fn
end

"Run the body of a user function (compiled when it is hot)."
function run_body(I::Interp, f::FuncDef, sc::Scope)
    fn = _compile_entry!(_CBODY, f, c -> cblock(f.body, c))
    fn === nothing && return exec_block(I, f.body, sc)
    VERIFY[] && return _verify_body(I, f, sc, fn)
    fn(I, sc)
end

"`ev_multi(I, body, sc, nargout)` of an anonymous function's body (compiled when it is hot)."
function run_multi(I::Interp, body, sc::Scope, nargout)
    fn = _compile_entry!(_CMULTI, body, c -> cmulti(body, c))
    fn === nothing && return ev_multi(I, body, sc, nargout)
    VERIFY[] && return _verify_multi(I, body, sc, nargout, fn)
    fn(I, sc, nargout)
end

# ---------------------------------------------------------------------- verification mode (JDYN_COMPILE_VERIFY=1, development)
# Every compiled call is also run by the interpreter on a copy of the scope; the local variables, the step count and the error (if any)
# must agree bit for bit. Functions with side effects outside their scope (random numbers, output) can report false differences.
const VERIFY = Ref(false)
const VERIFY_LOG = Tuple{String,String}[]
const VERIFY_COUNT = Ref(0)

_beq(a::Float64, b::Float64) = (isnan(a) && isnan(b)) || reinterpret(UInt64, a) == reinterpret(UInt64, b)
_beq(a::Bool, b::Bool) = a == b
_beq(a::AbstractString, b::AbstractString) = a == b
function _beq(a::AbstractArray, b::AbstractArray)
    (size(a) == size(b) && eltype(a) == eltype(b)) || return false
    all(_beq(x, y) for (x, y) in zip(a, b))
end
_beq(a::Cell, b::Cell) = a.shape == b.shape && length(a.items) == length(b.items) && all(_beq(x, y) for (x, y) in zip(a.items, b.items))
_beq(a::MStruct, b::MStruct) = a === b || (a._keys == b._keys && _beq(a._vals, b._vals))
_beq(a::SArray, b::SArray) = a === b || (a.shape == b.shape && a.names == b.names && all(_beq(x, y) for (x, y) in zip(a.items, b.items)))
_beq(a::Handle, b::Handle) = a.body === b.body && a.name == b.name
_beq(a, b) = typeof(a) == typeof(b) && (a === b || (try; isequal(a, b); catch; false; end))
function _beq(a::Dict, b::Dict)
    keys(a) == keys(b) || return false
    all(_beq(a[k], b[k]) for k in keys(a))
end
_beq(a::Tuple, b::Tuple) = length(a) == length(b) && all(_beq(x, y) for (x, y) in zip(a, b))

function _try_run(f)
    try
        (f(), nothing)
    catch e
        (nothing, e)
    end
end
_errtxt(e) = e === nothing ? "" : e isa MatlabError ? "MatlabError: " * e.msg : e isa Unsupported ? "Unsupported: " * e.msg : sprint(showerror, e)

function _verify_report(what, msg)
    VERIFY_COUNT[] += 1
    push!(VERIFY_LOG, (what, msg))
    @warn "JDYN_COMPILE_VERIFY: $what: $msg"
    nothing
end

function _verify_body(I::Interp, f::FuncDef, sc::Scope, fn)
    vars0 = copy(sc.vars); sc2 = Scope(copy(sc.vars), copy(sc.global_names), sc.funcs, sc.is_base, sc.nargin, sc.nargout)
    st0 = I.steps; depth = I.depth; nstk = length(I.scope_stack); nend = length(I.end_stack)
    r1, e1 = _try_run(() -> fn(I, sc))
    st1 = I.steps - st0
    I.steps = st0; I.depth = depth; resize!(I.scope_stack, nstk); resize!(I.end_stack, nend)
    r2, e2 = _try_run(() -> exec_block(I, f.body, sc2))
    st2 = I.steps - st0
    ok = _errtxt(e1) == _errtxt(e2) && (e1 === nothing || typeof(e1) == typeof(e2)) && st1 == st2 && _beq(sc.vars, sc2.vars)
    ok || _verify_report(f.name, "compiled/interpreted differ: error \"$(_errtxt(e1))\" vs \"$(_errtxt(e2))\", steps $st1 vs $st2, vars equal=$(_beq(sc.vars, sc2.vars)); keys differing: " *
                                join([k for k in union(keys(sc.vars), keys(sc2.vars)) if !(haskey(sc.vars, k) && haskey(sc2.vars, k) && _beq(sc.vars[k], sc2.vars[k]))], ","))
    e1 === nothing || throw(e1)
    r1
end

function _verify_multi(I::Interp, body, sc::Scope, nargout, fn)
    sc2 = Scope(copy(sc.vars), copy(sc.global_names), sc.funcs, sc.is_base, sc.nargin, sc.nargout)
    st0 = I.steps; depth = I.depth; nstk = length(I.scope_stack); nend = length(I.end_stack)
    r1, e1 = _try_run(() -> fn(I, sc, nargout))
    st1 = I.steps - st0
    I.steps = st0; I.depth = depth; resize!(I.scope_stack, nstk); resize!(I.end_stack, nend)
    r2, e2 = _try_run(() -> ev_multi(I, body, sc2, nargout))
    st2 = I.steps - st0
    ok = _errtxt(e1) == _errtxt(e2) && st1 == st2 && _beq(r1, r2) && _beq(sc.vars, sc2.vars)
    ok || _verify_report("anonymous", "compiled/interpreted differ: error \"$(_errtxt(e1))\" vs \"$(_errtxt(e2))\", steps $st1 vs $st2, result equal=$(_beq(r1, r2))")
    e1 === nothing || throw(e1)
    r1
end

"What the compiler did so far: functions compiled / failed, nodes translated and left to the interpreter, compile time."
function compile_report()
    nat = fb = 0
    for tbl in (_CBODY, _CMULTI), e in values(tbl)
        e.fn === nothing || e.fn === false || (nat += e.native; fb += e.fallback)
    end
    (compiled=get(_COMPILE_STATS, :compiled, 0), failed=get(_COMPILE_STATS, :failed, 0), native_nodes=nat, fallback_nodes=fb,
     compile_ms=get(_COMPILE_STATS, :compile_ns, 0) / 1e6, fallback_kinds=copy(_FALLBACK_KINDS))
end
