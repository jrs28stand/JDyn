# Occasionally binding constraints: piecewise-linear solution (Guerrieri and Iacoviello, 2015).
#
# Julia port of pydyn/occbin.py, which is a port of Dynare 7.2's matlab/+occbin/{solve_one_constraint,
# solve_two_constraints, mkdatap_anticipated_dyn, mkdatap_anticipated_2constraints_dyn, map_regime, mkdata}.m
# (public domain: original authors Luca Guerrieri and Matteo Iacoviello, adapted by the Dynare Team). The
# option handling (set_default_options.m, setup.m, solver.m), the IRF routine (irf.m) and the constraint-error
# defaults (preprocessor ComputingTasks.cc, occbin_difference) follow Dynare Team files, GPL-3.0-or-later.
# See NOTICE.md.
#
# For each period in which an unanticipated shock arrives, the solver guesses the periods in which each
# constraint binds, builds the implied time-varying decision rules by backward recursion from the
# reference-regime rule, simulates, checks the constraints and updates the guess until it is verified.
#
# The 7.2 preprocessor has already folded the regime-specific equations into the model: each equation tagged
# [bind='X'] / [relax='X'] is multiplied by the parameter occbin_X_bind (or 1 - occbin_X_bind), so a regime is
# a vector of 0/1 values of those parameters, and the constraints themselves are strings in the
# occbin_constraints statement (m.occbin_constraints: name, bind, relax, error_bind, error_relax).

# ---------------------------------------------------------------------- errors
"""
Failure of the OccBin solver. `error_flag(e)` is Dynare's code: 310 (guesses alternate between two regimes
and `periodic_solution` is off), 311 (no convergence within `maxit`), 312 (a constraint still binds at the end
of the check-ahead horizon: increase `check_ahead_periods`), 313 (infinite loop of regime guesses).
`e.period` is the 1-based shock period that failed.
"""
abstract type OccbinError <: Exception end
struct OccbinPeriodicError <: OccbinError; msg::String; period::Int; end
struct OccbinMaxitError <: OccbinError; msg::String; period::Int; end
struct OccbinHorizonError <: OccbinError; msg::String; period::Int; end
struct OccbinLoopError <: OccbinError; msg::String; period::Int; end
"The decision rules of a regime guess explode (`max_rule_size`); 314 is JDyn's and pydyn's own code."
struct OccbinExplosionError <: OccbinError; msg::String; period::Int; end
error_flag(::OccbinPeriodicError) = 310
error_flag(::OccbinMaxitError) = 311
error_flag(::OccbinHorizonError) = 312
error_flag(::OccbinLoopError) = 313
error_flag(::OccbinExplosionError) = 314
Base.showerror(io::IO, e::OccbinError) = print(io, typeof(e), " (error_flag ", error_flag(e), "): ", e.msg)

"""
A case in which Dynare 7.2's OccBin fails (a defect of Dynare), raised only with `replicate_dynare_bugs=true`;
by default JDyn does what Dynare evidently intends (see docs/STATUS.md).
"""
struct OccbinDynareBug <: Exception
    msg::String
end
Base.showerror(io::IO, e::OccbinDynareBug) = print(io, "OccbinDynareBug (Dynare 7.2 fails here): ", e.msg)

# ---------------------------------------------------------------------- results
const _Diag = NamedTuple{(:max_err, :violates, :n_viol, :selected),Tuple{Vector{Float64},Vector{Bool},Vector{Float64},Union{Nothing,Int}}}

"""
    OccbinResult

Result of `simulate(ob, shocks; ...)`: `piecewise` and `linear` are `(periods, n_endo)` paths in levels (the
linear one ignores the constraints), `regime_history[t][j] = (regime, start)` for shock period `t` and constraint
`j` (vectors of 0/1 regimes and their 1-based start periods, Dynare's `oo_.occbin.simul.regime_history`),
`exo_pos` the (1-based) positions of the columns of `shocks` among the exogenous variables, `iterations` the
number of iterations per shock period, `periodic[t]` whether a periodic solution was selected, and
`diagnostics[t]` the per-iteration `max_err`, `violates`, `n_viol` and the 1-based `selected` iteration.
`ss[t] = (T, R, C)` is the rule of shock period `t` under its verified regime, `y_t - ys = T (y_{t-1} - ys) + R u_t + C`
(declaration order, `R` on all shocks; Dynare's `ss.T/R/C(:,:,1)` of `occbin.solver`, used by the OccBin filters).
"""
struct OccbinResult
    piecewise::Matrix{Float64}
    linear::Matrix{Float64}
    shocks::Matrix{Float64}
    regime_history::Vector{Vector{Tuple{Vector{Int},Vector{Int}}}}
    ys::Vector{Float64}
    iterations::Vector{Int}
    exo_pos::Vector{Int}
    periodic::Vector{Bool}
    diagnostics::Vector{_Diag}
    endo_names::Vector{String}
    exo_names::Vector{String}
    ss::Vector{Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}}}   # per shock period: (T, R, C), see below
    news::Any                    # obc_method minnorm / news: an ObcNews (src/obc.jl); nothing for occbin
    moments::Any                 # obc_moments = true: `obc_simulated_moments` of `piecewise` and binding_share (src/obc_irf.jl)
end
OccbinResult(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12) = OccbinResult(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, nothing, nothing)
OccbinResult(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13) = OccbinResult(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, nothing)

"""
    OccbinIRF

OccBin impulse responses (Dynare's `occbin.irf`): `res[(shock, sign)]` is a named tuple `(piecewise, linear)` of
`(periods + 1, n_endo)` deviations from the steady state; `res.shocks`, `res.signs` give the order, `res.size`
the shock sizes.
"""
struct OccbinIRF
    model::String
    periods::Int
    shocks::Vector{String}
    signs::Vector{String}
    size::Vector{Float64}
    variables::Vector{String}
    responses::Dict{Tuple{String,String},NamedTuple{(:piecewise, :linear),Tuple{Matrix{Float64},Matrix{Float64}}}}
    offsets::Union{Nothing,Dict{Tuple{String,String},Vector{Float64}}}    # obc_irf fast/mean/median: the centre in levels
end
OccbinIRF(a1, a2, a3, a4, a5, a6, a7) = OccbinIRF(a1, a2, a3, a4, a5, a6, a7, nothing)
Base.getindex(r::OccbinIRF, k::Tuple{<:AbstractString,<:AbstractString}) = r.responses[(String(k[1]), String(k[2]))]
Base.keys(r::OccbinIRF) = [(s, g) for g in r.signs for s in r.shocks]
Base.haskey(r::OccbinIRF, k) = haskey(r.responses, (String(k[1]), String(k[2])))

# ---------------------------------------------------------------------- the solver object
struct _Constraint
    bind::Function
    ebind::Function
    relax::Union{Nothing,Function}
    erelax::Function
    all::Function                                          # the four conditions for every row of a matrix (`_condition_rows`)
    flags::Function                                        # the bind or relax test along a path of the condition variables (`_condition_flags`)
    margin::Function                                       # the distance to the other side of the constraint (`_condition_margin`)
end

"""
    Occbin(m::Model; params=nothing, qz_criterium=nothing)

Piecewise-linear solver for a model with an `occbin_constraints` block. The reference regime is the one with all
the `occbin_X_bind` parameters at 0 (steady state and first-order rules of that regime are computed here, from
the parameters at construction time: build a new `Occbin` after `set_param!`).
"""
mutable struct Occbin
    model::Model
    names::Vector{String}
    k::Int
    switch::Vector{Int}
    ys::Vector{Float64}
    params::Vector{Float64}
    ref::FirstOrderSolution
    P::Matrix{Float64}
    Q::Matrix{Float64}
    n::Int
    n_exo::Int
    regimes::Dict{Tuple,Any}
    cons::Vector{_Constraint}
    # caches whose values reach this object (a regime formulation object, an LCP object hold `ob`): kept here, not in a
    # WeakKeyDict keyed by `ob`, where such a value keeps its own key alive for ever (docs/MEMSAVE.md)
    extra::Dict{Symbol,Any}
end

function Occbin(m::Model; params=nothing, qz_criterium=nothing)
    isempty(m.occbin_constraints) && throw(ModelError("the model has no occbin_constraints block"))
    names = String[c["name"] for c in m.occbin_constraints]
    k = length(names)
    k <= 2 || throw(ModelError("only up to two constraints are supported in OccBin (as in Dynare)"))
    switch = Int[]
    for nm in names
        pn = "occbin_$(nm)_bind"
        haskey(m.ip, pn) || throw(ModelError("parameter $pn not found: no equation tagged for constraint '$nm' in the model"))
        push!(switch, m.ip[pn])
    end
    base = Vector{Float64}(params === nothing ? m.params : params)
    base[switch] .= 0.0
    ys, p = steady_state(m; params=base)
    ref = first_order(m; ys=ys, params=p, loglinear=false, qz_criterium=qz_criterium,
                      reduction=_REDUCTION_OVERRIDE[] === nothing ? nothing : :ambient, aim=_ambient_aim(m))       # the piecewise rules are in levels
    ob = Occbin(m, names, k, switch, ys, p, ref, ref.G, ref.H, m.n_endo, m.n_exo, Dict{Tuple,Any}(), _Constraint[], Dict{Symbol,Any}())
    _compile_constraints!(ob)
    if _api_route(m)                                 # options_.occbin.simul.max_rule_size = ...; of the .mod file (the filters set their own)
        x = _getpath(m.matlab_options, "occbin.simul.max_rule_size", nothing)
        x === nothing || _set_max_rule_size!(ob, _check_rule_size(x, "options_.occbin.simul.max_rule_size"))
    end
    ob
end

"""
Dynare's `(C, B, A, J, D)` for a regime (a tuple of 0/1 values of the binding-indicator parameters): the
derivatives of the dynamic model at the reference steady state with respect to y(-1), y, y(+1) and the shocks, and
the residual (zero in the reference regime).
"""
function regime_matrices(ob::Occbin, regime::Tuple)
    get!(ob.regimes, regime) do
        p = copy(ob.params)
        for (s, on) in zip(ob.switch, regime)
            p[s] = on ? 1.0 : 0.0
        end
        n, m = ob.n, ob.model
        yy = vcat(ob.ys, ob.ys, ob.ys)
        x0 = _derivatives_exo(m, "occbin-zero-exogenous", ob.ys, p)
        J = dynamic_jac(m, yy, x0, p, ob.ys)
        D = any(regime) ? dynamic_resid(m, yy, x0, p, ob.ys) : zeros(n)
        (J[:, 1:n], J[:, n+1:2n], J[:, 2n+1:3n], J[:, 3n+1:end], D)
    end
end

# ---------------------------------------------------------------------- constraints
const _COMPARISONS = (:<, :>, :<=, :>=, :(==), :(!=))

"Translate the Julia-parsed text of a constraint into code on `z` (levels of the endogenous variables in one period), `p`, `ss`."
function _translate(ex, m::Model)
    if ex isa Symbol
        s = String(ex)
        haskey(m.ie, s) && return :(z[$(m.ie[s])])
        haskey(m.ip, s) && return :(p[$(m.ip[s])])
        haskey(m.ix, s) && throw(ModelError("exogenous variable $s in an occbin constraint is not supported"))
        return ex
    elseif ex isa Expr
        if ex.head == :call && ex.args[1] isa Symbol
            f = String(ex.args[1])
            if lowercase(f) == "steady_state"
                length(ex.args) == 2 && ex.args[2] isa Symbol && haskey(m.ie, String(ex.args[2])) ||
                    throw(ModelError("STEADY_STATE in an occbin constraint takes an endogenous variable"))
                return :(ss[$(m.ie[String(ex.args[2])])])
            elseif haskey(m.ie, f) || haskey(m.ip, f)
                throw(ModelError("leads and lags of variables in occbin constraints are not supported ($f)"))
            end
            return Expr(:call, ex.args[1], (_translate(a, m) for a in ex.args[2:end])...)
        end
        return Expr(ex.head, (_translate(a, m) for a in ex.args)...)
    end
    ex
end

_parse_constraint(s::AbstractString) = Meta.parse(replace(String(s), "~=" => "!=", "~" => "!"))

# Compiled constraint conditions are a function of the model's text only: memoise them per model (Core.eval costs milliseconds,
# and a new Occbin is built for every parameter set of an estimation).
const _CONDITION_CACHE = WeakKeyDict{Any,Dict{Expr,Function}}()          # by the model's compiled functions, which the model cache keeps
function _compiled_condition(m::Model, mod, body)
    cache = get!(() -> Dict{Expr,Function}(), _CONDITION_CACHE, m.fns)
    ex = _translate(body, m)
    get!(cache, ex) do
        Base.invokelatest(Core.eval, mod, :((z, p, ss) -> $ex))
    end
end

"""
One function for the four conditions of a constraint over all periods: `f(Z, p, ss, z, B, R, Eb, Er)`, `z` a work vector. A condition that has no
real value (DomainError) counts as NaN: false, or an error of NaN.
"""
function _condition_rows(m::Model, mod, bind, ebind, relax, erelax)
    cache = get!(() -> Dict{Expr,Function}(), _CONDITION_CACHE, m.fns)
    val(ex) = :(try; $(_translate(ex, m)); catch e; e isa DomainError || rethrow(); NaN; end)
    truth(v) = :($v === true || ($v isa Number && !isnan($v) && $v != 0))
    rel = relax === nothing ? :(R[t] = !B[t]) : :(r = $(val(relax)); R[t] = $(truth(:r)))
    ex = :((Z, p, ss, z, B, R, Eb, Er) -> begin
        for t in axes(Z, 1)
            for i in eachindex(z); z[i] = Z[t, i]; end
            b = $(val(bind)); B[t] = $(truth(:b))
            $rel
            Eb[t] = $(val(ebind)); Er[t] = $(val(erelax))
        end
        nothing
    end)
    get!(() -> Base.invokelatest(Core.eval, mod, ex), cache, ex)
end

_truth_expr(v) = :($v === true || ($v isa Number && !isnan($v) && $v != 0))
"`ex` with every `z[i]` replaced by a local variable; the indices go to `used`."
function _named_z(ex, used::Vector{Int})
    ex isa Expr || return ex
    if ex.head == :ref && ex.args[1] === :z
        i = ex.args[2]::Int
        i in used || push!(used, i)
        return Symbol(:z_, i)
    end
    Expr(ex.head, (_named_z(a, used) for a in ex.args)...)
end

"""
`f(vb, vr, j, reg, P, col, nk, N, at, ys, p, ss)`: OccBin's test in each of the periods `1:N` of the path in column `col` of `P` (`nk` condition variables
a period, deviations from `ys`; variable `i` is the `at[i]`-th of them). Where the regime `reg[t, j]` binds, `vr[t, j]` says that it can be relaxed;
elsewhere `vb[t, j]` says that it must bind. Only `true` is written. Returns whether anything was. A condition without a real value throws its DomainError.
"""
function _condition_flags(m::Model, mod, bind, relax)
    cache = get!(() -> Dict{Expr,Function}(), _CONDITION_CACHE, m.fns)
    ub, ur = Int[], Int[]
    eb = _named_z(_translate(bind, m), ub)
    er = relax === nothing ? eb : _named_z(_translate(relax, m), ur)
    relax === nothing && (ur = ub)
    vars = sort(union(ub, ur))
    setup = [:($(Symbol(:o_, i)) = at[$i]; $(Symbol(:y_, i)) = ys[$i]) for i in vars]
    load(u) = [:($(Symbol(:z_, i)) = P[o+$(Symbol(:o_, i)), col] + $(Symbol(:y_, i))) for i in u]
    ex = :((vb, vr, j, reg, P, col, nk, N, at, ys, p, ss) -> begin
        hit = false
        $(setup...)
        @inbounds for t in 1:N
            o = (t - 1) * nk
            if reg[t, j]
                $(load(ur)...)
                r = $er
                if $(relax === nothing ? :(!$(_truth_expr(:r))) : _truth_expr(:r)); vr[t, j] = true; hit = true; end
            else
                $(load(ub)...)
                b = $eb
                if $(_truth_expr(:b)); vb[t, j] = true; hit = true; end
            end
        end
        hit
    end)
    get!(() -> Base.invokelatest(Core.eval, mod, ex), cache, ex)
end

"""
`f(z, p, ss, binding)`: the signed distance to the side of the constraint opposite to `binding`, positive while on this side (the error of the bind condition,
in a binding period that of the relax condition where there is one). DomainErrors are the caller's.
"""
function _condition_margin(m::Model, mod, bind, ebind, relax, erelax)
    cache = get!(() -> Dict{Expr,Function}(), _CONDITION_CACHE, m.fns)
    rel = relax === nothing ? :(return binding ? -nb : nb) :
          :(binding || return nb; r = $(_translate(relax, m)); er = abs(Float64($(_translate(erelax, m)))); return $(_truth_expr(:r)) ? -er : er)
    ex = :((z, p, ss, binding) -> begin
        b = $(_translate(bind, m)); eb = abs(Float64($(_translate(ebind, m)))); nb = $(_truth_expr(:b)) ? -eb : eb
        $rel
    end)
    get!(() -> Base.invokelatest(Core.eval, mod, ex), cache, ex)
end

# ... and so are the constraints with all their functions, for the constraints block that they were made from
const _CONSTRAINT_CACHE = WeakKeyDict{Any,Tuple{Any,Vector{_Constraint}}}()
function _compile_constraints!(ob::Occbin)
    m = ob.model
    kept = get(_CONSTRAINT_CACHE, m.fns, nothing)
    if kept !== nothing && kept[1] == m.occbin_constraints
        append!(ob.cons, kept[2])
        return ob
    end
    _make_constraints!(ob)
    _CONSTRAINT_CACHE[m.fns] = (deepcopy(m.occbin_constraints), copy(ob.cons))
    ob
end
function _make_constraints!(ob::Occbin)
    m = ob.model
    mod = m.fns.mod
    mk(body) = _compiled_condition(m, mod, body)
    function absdiff(ex)
        (ex isa Expr && ex.head == :call && length(ex.args) == 3 && ex.args[1] in _COMPARISONS) ||
            throw(ModelError("occbin bind/relax condition must be a comparison: $ex"))
        Expr(:call, :abs, Expr(:call, :-, ex.args[2], ex.args[3]))
    end
    empty(s) = isempty(strip(string(s)))
    for c in m.occbin_constraints
        bind = _parse_constraint(c["bind"])
        relax = empty(get(c, "relax", "")) ? nothing : _parse_constraint(c["relax"])
        eb = empty(get(c, "error_bind", "")) ? nothing : _parse_constraint(c["error_bind"])
        er = empty(get(c, "error_relax", "")) ? nothing : _parse_constraint(c["error_relax"])
        # the defaults of ComputingTasks.cc (OccbinConstraintsStatement::writeOutput)
        ebind = eb !== nothing ? eb : absdiff(bind)
        erelax = er !== nothing ? er : relax !== nothing ? absdiff(relax) : absdiff(bind)
        push!(ob.cons, _Constraint(mk(bind), mk(ebind), relax === nothing ? nothing : mk(relax), mk(erelax),
                                   _condition_rows(m, mod, bind, ebind, relax, erelax), _condition_flags(m, mod, bind, relax),
                                   _condition_margin(m, mod, bind, ebind, relax, erelax)))
    end
    ob
end

_call(f, args...) = try
    Base.invokelatest(f, args...)
catch e
    e isa DomainError || rethrow()
    NaN
end

"""
    check_constraints(ob, zlevels) -> (binding, relax, err_bind, err_relax)

Dynare's `occbin_difference` on a `(T, n_endo)` array of levels: boolean `(T, k)` arrays saying where each constraint
binds and where it can be relaxed, and the errors `err.binding_constraint_j` / `err.relax_constraint_j` (the
`error_bind` / `error_relax` expressions of the block, by default the absolute difference between the two sides of
the bind / relax condition).
"""
function check_constraints(ob::Occbin, z::AbstractMatrix)
    # the compiled conditions live in a newer world than this method: run the whole loop in the latest world once, instead of
    # one Base.invokelatest per evaluation
    Base.invokelatest(_check_constraints_loop, ob, z)
end

@inline function _call_now(f, args...)
    try
        f(args...)
    catch e
        e isa DomainError || rethrow()
        NaN
    end
end

function _check_constraints_loop(ob::Occbin, z::AbstractMatrix)
    T, k = size(z, 1), ob.k
    binding, relax = falses(T, k), falses(T, k)
    eb, er = zeros(T, k), zeros(T, k)
    Z, row, B, R, E1, E2 = z isa Matrix{Float64} ? z : Matrix{Float64}(z), zeros(size(z, 2)), zeros(Bool, T), zeros(Bool, T), zeros(T), zeros(T)
    for (j, c) in enumerate(ob.cons)
        c.all(Z, ob.params, ob.ys, row, B, R, E1, E2)
        binding[:, j] = B; relax[:, j] = R; eb[:, j] = E1; er[:, j] = E2
    end
    binding, relax, eb, er
end

# ---------------------------------------------------------------------- path for a given guess
"1-based start of the last regime of a 0/1 column (`regime_start(end)` in map_regime)."
function _last_regime_start(col)
    j = findlast(i -> col[i+1] != col[i], 1:length(col)-1)
    j === nothing ? 1 : j + 1
end

"Dynare's `Tmax = max(regime_start(end)) - 1`: last period of the last binding regime."
_tmax(ind::AbstractMatrix) = maximum(_last_regime_start(view(ind, :, j)) for j in 1:size(ind, 2)) - 1

# The rule of period i depends only on the regimes of periods i..Tmax (backward recursion from the reference rule), so rules are
# memoised per Occbin object in a trie keyed from the end: node (parent, regime code) -> rule. Every rule is computed by exactly
# the arithmetic of the uncached recursion, so results are bit for bit the same.
#
# The trie is bounded: at extreme parameter vectors the inversion filter's root search visits hundreds of thousands of distinct regime
# guesses (soak test: 231,000 nodes, 1.3 GB, 23 s in one evaluation). `OCCBIN_RULE_MEMO_BYTES` is the budget per Occbin object (bytes of
# the stored rules); a rule that would exceed it is computed and used but not stored, and so is every rule further up that guess (its
# parent is not a node), exactly as the un-memoised code computes it. The memo is only a memo: results do not depend on the budget.
# Ordinary use stores far less than 1% of the default (docs/OBC_HO_PROGRESS.md, "Rule memo budget").
const OCCBIN_RULE_MEMO_BYTES = Ref(128 * 2^20)
mutable struct _RuleTrie
    child::Dict{Tuple{Int,Int},Int}
    rules::Vector{Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}}}
    bytes::Int                  # bytes held by the stored rules
    refused::Int                # rules computed but not stored because the budget was reached (for diagnostics)
    large::Dict{Int,NamedTuple} # the stored rules above the limit `max_rule_size`: which entry (`_rule_size`)
end
const _RULE_TRIES = WeakKeyDict{Occbin,_RuleTrie}()
"High-water mark of one trie since start-up (or the last `reset_rule_memo_peak!`): `[nodes, bytes]`."
const _RULE_MEMO_PEAK = [0, 0]
reset_rule_memo_peak!() = (_RULE_MEMO_PEAK .= 0; nothing)

"The memo trie of `ob` and its size: `(nodes, bytes, refused)`; `nodes` counts stored rules."
function rule_memo_stats(ob::Occbin)
    t = get(_RULE_TRIES, ob, nothing)
    t === nothing ? (nodes=0, bytes=0, refused=0) : (nodes=length(t.rules), bytes=t.bytes, refused=t.refused)
end

# ---- max_rule_size: with a constraint in force for long the backward recursion for the rules can grow without limit
const MAX_RULE_SIZE = 1e10
function _check_rule_size(v, name="max_rule_size")
    x = v isa AbstractArray && length(v) == 1 ? first(v) : v
    x isa Union{Real,AbstractString} && (x = try _asnum(x) catch; NaN end)
    x isa Float64 && x > 1 || throw(ArgumentError("$name must be a number above 1 (Inf: no limit), not $(repr(v))"))
    x
end
_max_rule_size(ob::Occbin) = get(ob.extra, :max_rule_size, MAX_RULE_SIZE)::Float64
"The limit for the solutions that follow. The rules kept so far were tested with the old one: they go."
function _set_max_rule_size!(ob::Occbin, v)
    x = _check_rule_size(v)
    x == _max_rule_size(ob) && return ob
    ob.extra[:max_rule_size] = x
    delete!(ob.extra, :rule_limit)
    delete!(_RULE_TRIES, ob)
    f = get(ob.extra, :fast, nothing)
    f === nothing || _fast_limit!(f)
    ob
end
"""
The largest entry that the row of each variable may have in the rules (T, R, C) of a regime guess, or nothing: no limit. `max_rule_size` times the largest entry of the variable's
ordinary rule, where that is above 1: the units of a variable do not matter.
"""
function _rule_limit(ob::Occbin)::Union{Nothing,Vector{Float64}}
    get!(ob.extra, :rule_limit) do
        x = _max_rule_size(ob)
        (isinf(x) || _model_replicate_bugs(ob.model)) && return nothing
        [x * max(1.0, maximum(abs, view(ob.P, i, :); init=0.0), maximum(abs, view(ob.Q, i, :); init=0.0)) for i in 1:ob.n]
    end
end
"The variable whose row of the rule `X` is furthest above its limit, or nothing (NaN is not above)."
function _rule_size(ob::Occbin, X::AbstractMatrix{Float64}, limit::Vector{Float64}, periods::Int)
    worst, at, size_ = 1.0, 0, 0.0
    for i in axes(X, 1)
        s = 0.0
        @inbounds for j in axes(X, 2); a = abs(X[i, j]); a > s && (s = a); end
        s / limit[i] > worst && ((worst, at, size_) = (s / limit[i], i, s))
    end
    at == 0 ? nothing : (periods=periods, size=size_, variable=ob.model.endo_names[at], limit=limit[at])
end
"The message for the last regime guess whose rules exploded."
function _explosion_text(ob::Occbin)
    e = get(ob.extra, :explosion, nothing)
    e === nothing && return "the decision rules of a regime guess explode (error 314)"
    @sprintf("the decision rules of a regime guess explode (error 314): with the constraint in force for %d periods the rule of %s has an entry of %.1e, above the limit of %.1e. The constraint does not let go at these parameters, or the model has no stable path back. The limit is the option max_rule_size (Inf: none, as in Dynare)",
             e.periods, e.variable, e.size, e.limit)
end

"""
Time-varying rules `y_t = T_t y_{t-1} + R_t u_t + C_t` for t = 1..Tmax (vector of tuples). `limited`: a rule above `max_rule_size` ends in an `OccbinExplosionError` (the methods with news
shocks do not use the recursion and only report its rules).
"""
function _rules(ob::Occbin, ind::AbstractMatrix, Tmax::Int; limited::Bool=true)
    limit = _rule_limit(ob)
    explode(e) = (ob.extra[:explosion] = e; throw(OccbinExplosionError(_explosion_text(ob), 0)))
    n, k = ob.n, ob.k
    trie = get!(() -> _RuleTrie(Dict{Tuple{Int,Int},Int}(), Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}}[], 0, 0, Dict{Int,NamedTuple}()), _RULE_TRIES, ob)
    out = Vector{Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}}}(undef, Tmax)
    node = 0                                  # -1: the previous rule was not stored (budget reached), `prev` holds it
    prev = (ob.P, ob.P, zeros(n))
    rule_bytes = 8 * (n * n + n * ob.n_exo + n)
    for i in Tmax:-1:1
        reg = ntuple(j -> Bool(ind[i, j]), k)
        if i == Tmax
            # Dynare takes the regime of the last binding period from the guess for two constraints
            # (10, 11, else 01) and as "binding" for one constraint
            reg = k == 1 ? (true,) : (any(reg) ? reg : (false, true))
        end
        code = 0
        for (j, r) in enumerate(reg)
            r && (code |= 1 << (j - 1))
        end
        id = node >= 0 ? get(trie.child, (node, code), 0) : 0
        if id == 0
            Tn, Cn = node == 0 ? (ob.P, zeros(n)) : node > 0 ? (trie.rules[node][1], trie.rules[node][3]) : (prev[1], prev[3])
            C, B, A, J, D = regime_matrices(ob, reg)
            sol = -_rule_solve(B + A * Tn, hcat(C, J, A * Cn + D))
            rule = (sol[:, 1:n], sol[:, n+1:n+ob.n_exo], sol[:, end])
            large = limit === nothing ? nothing : _rule_size(ob, sol, limit, Tmax - i + 1)
            if node >= 0 && trie.bytes + rule_bytes <= OCCBIN_RULE_MEMO_BYTES[]
                push!(trie.rules, rule)
                trie.bytes += rule_bytes
                id = length(trie.rules)
                trie.child[(node, code)] = id
                large === nothing || (trie.large[id] = large)
                id > _RULE_MEMO_PEAK[1] && (_RULE_MEMO_PEAK[1] = id; _RULE_MEMO_PEAK[2] = max(_RULE_MEMO_PEAK[2], trie.bytes))
            else
                trie.refused += 1
                large === nothing || !limited || explode(large)
                out[i] = prev = rule
                node = -1
                continue
            end
        end
        limited && !isempty(trie.large) && haskey(trie.large, id) && explode(trie.large[id])
        out[i] = trie.rules[id]
        node = id
    end
    out
end

"Deviations from steady state for `size(ind, 1)` periods given a regime guess `ind` (periods x constraints)."
_path(ob::Occbin, ind::AbstractMatrix, init::AbstractVector, shock::AbstractVector, Tmax::Int) = _path_rules(ob, ind, init, shock, Tmax)[1]

"""
`A \\ B` of a regime's rule. A singular matrix (two bounds on one variable, both binding) gives the minimum-norm least-squares solution, as in
Octave (mkdatap_anticipated_dyn.m: "otherwise it yields the minimum state solution"): that regime guess then fails and the next one is tried.
"""
function _rule_solve(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    F = lu(A; check=false)
    issuccess(F) && return F \ B
    (all(isfinite, A) && all(isfinite, B)) || return fill(NaN, size(A, 2), size(B, 2))
    octave_exact() ? _rlssolve(A, B) : LinearAlgebra.LAPACK.gelsd!(copy(A), copy(B), -1.0)[1]
end

"`_path` and the time-varying rules it used (Dynare's `ss.T/R/C` of `occbin.solver`)."
function _path_rules(ob::Occbin, ind::AbstractMatrix, init::AbstractVector, shock::AbstractVector, Tmax::Int)
    rules = _rules(ob, ind, Tmax)
    N = size(ind, 1)
    z = Matrix{Float64}(undef, N, ob.n)
    y = Vector{Float64}(init)
    tmp = similar(y)
    for t in 1:N
        if t <= length(rules)
            T, R, C = rules[t]
            mul!(tmp, T, y); tmp .+= C                 # = T * y + C, without the temporaries
            y, tmp = tmp, y
            t == 1 && (y .+= R * shock)
        else
            mul!(tmp, ob.P, y)
            y, tmp = tmp, y
            t == 1 && (y .+= ob.Q * shock)
        end
        z[t, :] = y
    end
    z, rules
end

"Dynare's `map_regime`: regimes and their 1-based start periods for a 0/1 column."
function _map_regime(col)
    regime, start = [Int(col[1])], [1]
    for i in 2:length(col)
        if Int(col[i]) != regime[end]
            push!(regime, Int(col[i])); push!(start, i)
        end
    end
    regime, start
end

"Dynare's `init_regime` guess for one shock period: fill the columns of `bi` from [(regime, start), ...], one pair per constraint."
function _apply_regime_guess(bi::BitMatrix, per, whole::Bool=false)
    k = size(bi, 2)
    length(per) == k || throw(ArgumentError("init_regime needs one (regime, start) pair per constraint"))
    bi = copy(bi)
    for (j, (regime, start)) in enumerate(per)
        bi[:, j] .= regime[end] != 0
        for ir in 1:length(regime)-1
            a, b = Int(start[ir]), Int(start[ir+1]) - 1
            if b > size(bi, 1)                  # like MATLAB's indexed assignment, a start beyond the rows grows the matrix
                bi = vcat(bi, falses(b - size(bi, 1), k))
            end
            bi[a:b, j] .= regime[ir] != 0
        end
    end
    last_start = whole ? maximum(p -> Int(p[2][end]), per) : 0          # the first period in which nothing binds any more is part of the window
    last_start > size(bi, 1) ? vcat(bi, falses(last_start - size(bi, 1), k)) : bi
end
"The last start of a regime in the guesses for the first `S` periods."
_last_start(init_regime, S) = maximum((Int(p[2][end]) for per in Iterators.take(init_regime, S) for p in per); init=0)

# index of the smallest non-NaN value (first one on ties; the first element when all are NaN), as MATLAB's min
function _argmin_nan(v)
    best = 0
    for i in eachindex(v)
        isnan(v[i]) && continue
        (best == 0 || v[i] < v[best]) && (best = i)
    end
    best == 0 ? 1 : best
end

_exo_index(m::Model, p::AbstractString) = (haskey(m.ix, p) ? m.ix[p] : throw(ArgumentError("unknown exogenous variable $p")))
_exo_index(m::Model, p::Integer) = (1 <= p <= m.n_exo ? Int(p) : throw(ArgumentError("exo_pos $p out of range")))

# ---------------------------------------------------------------------- simulation
# The keywords of `simulate` with their defaults. The method body takes them in this struct, so it is compiled once and not again for every
# combination of keywords and types (2-5 s each).
mutable struct _SimulateOptions
    periods::Int
    check_ahead_periods::Int
    maxit::Int
    init::Any
    curb_retrench::Bool
    periodic_solution::Bool
    periodic_solution_threshold::Int
    periodic_solution_strict::Bool
    init_regime::Any
    init_binding_indicator::Any
    max_check_ahead_periods::Float64
    reset_check_ahead_periods_in_new_period::Bool
    reset_regime_in_new_period::Bool
    exo_pos::Any
    algo_truncation::Int
    replicate_dynare_bugs::Bool
    obc_method::Any
    obc_horizon::Any
    obc_tol::Float64
    obc_raise::Bool
    obc_solver_options::Any
    obc_fast_path::Bool
    obc_order::Any
    obc_cubature::Bool
    obc_periods_of_uncertainty::Any
    obc_qmc_level::Any
    obc_cubature_regions::Any
    obc_check_ahead::Any
    obc_selection::Any
    obc_m_diagnostic::Any
    obc_cubature_milp_time_limit::Any
    obc_cubature_failure_tolerance::Any
    obc_cubature_undecided_tolerance::Any
    obc_cubature_undecided_min_points::Any
    obc_cubature_undecided_period_tolerance::Any
    obc_cubature_undecided_run_start::Any
    obc_formulation::Any
    obc_milp_time_limit::Any
    obc_linearisation::Any
    obc_pruning::Any
    obc_moments::Any
    obc_moments_drop::Any
    max_rule_size::Any
    whole_guess::Bool
end
_SimulateOptions() = _SimulateOptions(
    100, 200, 30, nothing, false, false, 1, true, nothing, nothing, Inf, false, false, nothing, 1, false, :occbin, 40, 1e-10, true,
    NamedTuple(), true, 1, false, 16, 11, "all", nothing, :occbin, :s, nothing, 0.0, 0.005, 3, nothing, OBC_CUB_RUN_START, :auto, nothing, :steady_state, :dynare, false, 100, nothing, true)

"""
    simulate(ob::Occbin, shocks; periods=100, check_ahead_periods=200, maxit=30, init=nothing, curb_retrench=false,
             periodic_solution=false, periodic_solution_threshold=1, periodic_solution_strict=true, init_regime=nothing,
             init_binding_indicator=nothing, max_check_ahead_periods=Inf, reset_check_ahead_periods_in_new_period=false,
             reset_regime_in_new_period=false, exo_pos=nothing, algo_truncation=1, replicate_dynare_bugs=false) -> OccbinResult

Piecewise-linear simulation under a sequence of unanticipated shocks (Dynare's `occbin.solver` with the `simul`
options, defaults as in `set_default_options.m`). `shocks` is `(n_shock_periods, n_exo)`, or
`(n_shock_periods, length(exo_pos))` when `exo_pos` (1-based positions or names of the exogenous variables,
Dynare's `exo_pos`) is given. The simulation runs for `periods` periods (at least the number of shock periods).
`init` is `endo_init`, deviations from the steady state in declaration order.

`init_regime` (Dynare's `init_regime`) is one entry per leading shock period, each a vector of `(regime, start)`
pairs, one per constraint (the format of `OccbinResult.regime_history`); `init_binding_indicator` is a
`(rows, n_constraints)` 0/1 array, the initial guess for the first shock period.
A guess of `init_regime` that ends after `check_ahead_periods` lengthens that window (`whole_guess=false`, and Dynare: cut, with error 312).

Failures throw an `OccbinError` whose `error_flag` is Dynare's (310-313), or 314: a regime guess whose decision rules have an entry above `max_rule_size` (JDyn's and pydyn's own, default
1e10 or `options_.occbin.simul.max_rule_size` of the .mod file; `Inf`: no limit, as in Dynare and with `replicate_dynare_bugs`; times the largest entry of the variable's ordinary rule where
that is above 1).

Dynare 7.2 crashes when `check_ahead_periods` exceeds `max_check_ahead_periods` (its message refers to an undefined
variable `simul`); JDyn does what the message announces and lowers `check_ahead_periods` to the maximum, unless
`replicate_dynare_bugs=true`, which throws `OccbinDynareBug`.
"""
function simulate(ob::Occbin, shocks_in::AbstractMatrix; kw...)
    o = _SimulateOptions()
    for (k, v) in kw
        hasfield(_SimulateOptions, k) || check_names((k,), String.(fieldnames(_SimulateOptions)), "simulate")
        setfield!(o, k, convert(fieldtype(_SimulateOptions, k), v))
    end
    _simulate(ob, shocks_in, o)
end
# `obc_milp_time_limit` (seconds, default 30; 0: no integer programme; Inf: none) holds for every integer programme of one simulation
function _simulate(ob::Occbin, shocks_in::AbstractMatrix, o::_SimulateOptions)
    _obc_flag(o.obc_moments) && return _simulate_with_moments(ob, shocks_in, o)
    _simulate_time_limited(ob, shocks_in, o)
end
function _simulate_time_limited(ob::Occbin, shocks_in::AbstractMatrix, o::_SimulateOptions)
    before = _max_rule_size(ob)
    if o.replicate_dynare_bugs && isfinite(before)               # Dynare has no limit
        _set_max_rule_size!(ob, Inf)
        try
            return _simulate_in_time(ob, shocks_in, o)
        finally
            _set_max_rule_size!(ob, before)
        end
    end
    o.max_rule_size === nothing || _set_max_rule_size!(ob, o.max_rule_size)
    _simulate_in_time(ob, shocks_in, o)
end
function _simulate_in_time(ob::Occbin, shocks_in::AbstractMatrix, o::_SimulateOptions)
    lim = _obc_time_limit(o.obc_milp_time_limit)
    lim === nothing && return _simulate_limited(ob, shocks_in, o)
    _obc_method(o.obc_method) == :occbin && throw(ArgumentError("obc_milp_time_limit needs obc_method = news"))
    old = REGIME_MILP_TIME_LIMIT[]
    REGIME_MILP_TIME_LIMIT[] = lim
    try
        return _simulate_limited(ob, shocks_in, o)
    finally
        REGIME_MILP_TIME_LIMIT[] = old
    end
end
function _simulate_limited(ob::Occbin, shocks_in::AbstractMatrix, o::_SimulateOptions)
    (;periods, check_ahead_periods, maxit, init, curb_retrench, periodic_solution, periodic_solution_threshold, periodic_solution_strict,
       init_regime, init_binding_indicator, max_check_ahead_periods, reset_check_ahead_periods_in_new_period, reset_regime_in_new_period, exo_pos,
       algo_truncation, replicate_dynare_bugs, obc_method, obc_horizon, obc_tol, obc_raise, obc_solver_options, obc_fast_path, obc_order,
       obc_cubature, obc_periods_of_uncertainty, obc_qmc_level, obc_cubature_regions, obc_check_ahead, obc_selection, obc_m_diagnostic,
       obc_cubature_milp_time_limit, obc_cubature_failure_tolerance, obc_cubature_undecided_tolerance, obc_cubature_undecided_min_points,
       obc_cubature_undecided_period_tolerance, obc_cubature_undecided_run_start, obc_formulation, obc_linearisation, obc_pruning) = o
    method = _obc_method(obc_method)
    selection = _obc_selection(obc_selection)
    formulation = _obc_formulation(obc_formulation)
    formulation != :auto && method != :news && throw(ArgumentError("obc_formulation = $formulation needs obc_method = news"))
    selection != :occbin && method != :news && throw(ArgumentError("obc_selection = $selection needs obc_method = news"))
    linearisation, pruning = _obc_linearisation(obc_linearisation), _obc_pruning(obc_pruning)
    method != :news && pruning != :dynare && throw(ArgumentError("obc_pruning needs obc_method = news"))
    method != :news && linearisation != :steady_state && throw(ArgumentError("obc_linearisation needs obc_method = news"))
    _obc_regions(obc_cubature_regions)                  # validates (1 or all)
    if _obc_order(obc_order) != 1 || obc_cubature || linearisation != :steady_state || pruning != :dynare   # src/obc_ho.jl (news only)
        method == :news || throw(ArgumentError("obc_order = 2 or 3 and obc_cubature need obc_method = news"))
        linearisation != :steady_state && _obc_order(obc_order) < 2 &&
            throw(ArgumentError("obc_linearisation = $linearisation needs obc_order = 2 or 3 (the order of the solution the point of approximation is " *
                                "computed from; the simulation itself is first order around it)"))
        pruning != :dynare && (_obc_order(obc_order) < 2 || linearisation != :steady_state) &&
            throw(ArgumentError("obc_pruning = $pruning needs a pruned simulation of order 2 or 3 (obc_order), and no obc_linearisation"))
        form, note = _resolve_formulation(ob, formulation)           # lcp on a model that is not an exact pair is an error; auto: regime for the approximate class and non-complementarity
        isempty(note) || info_once(ob.model, note)
        # what the loop does not support is refused, not ignored
        obc_raise || throw(ArgumentError("obc_raise = false is not supported with obc_order = 2 or obc_cubature (a failing period raises an ObcError)"))
        obc_fast_path || throw(ArgumentError("obc_fast_path = false is not supported with obc_order = 2 or obc_cubature"))
        isempty(obc_solver_options) || throw(ArgumentError("obc_solver_options are not supported with obc_order = 2 or obc_cubature"))
        selection == :occbin || throw(ArgumentError("obc_selection = $selection is not implemented with obc_order = 2 or obc_cubature"))
        ro = _cub_rule_options(obc_cubature_failure_tolerance, obc_cubature_undecided_tolerance, obc_cubature_undecided_period_tolerance,
                               obc_cubature_undecided_min_points, obc_cubature_undecided_run_start)
        tolc = ro.tolerance
        tolc > 0 && !obc_cubature && throw(ArgumentError("obc_cubature_failure_tolerance > 0 needs obc_cubature = true"))
        # gap periods beyond the horizon: obc_check_ahead; else an explicit check_ahead_periods (OccBin's default, 200, is not meant for this); else 40 (pydyn's default)
        ca = obc_check_ahead !== nothing ? _obc_int_option(obc_check_ahead, "obc_check_ahead"; min=0) : (check_ahead_periods != 200 ? check_ahead_periods : 40)
        return _simulate_obc_ho(ob, shocks_in; horizon=_obc_horizon(obc_horizon), tol=obc_tol, periods=periods, check_ahead_periods=ca,
                                max_check_ahead_periods=max_check_ahead_periods, init=init, exo_pos=exo_pos, order=_obc_order(obc_order),
                                cubature=obc_cubature, periods_of_uncertainty=_obc_int_option(obc_periods_of_uncertainty, "obc_periods_of_uncertainty"),
                                qmc_level=_obc_int_option(obc_qmc_level, "obc_qmc_level"; min=0), regions=_obc_regions(obc_cubature_regions),
                                m_diagnostic=_obc_mdiag(obc_m_diagnostic), failure_tolerance=tolc, undecided_tolerance=ro.undecided_tolerance, undecided_min_points=ro.undecided_min_points,
                                undecided_period_tolerance=obc_cubature_undecided_period_tolerance === nothing ? nothing : ro.undecided_period_tolerance,
                                undecided_run_start=ro.undecided_run_start, formulation=form, note=note, linearisation=linearisation, pruning=pruning,
                                milp_time_limit=obc_cubature_milp_time_limit === nothing ? nothing : _obc_float_option(obc_cubature_milp_time_limit, "obc_cubature_milp_time_limit"; lo=0.0),
                                ignored=(maxit=maxit, curb_retrench=curb_retrench, periodic_solution=periodic_solution,
                                         periodic_solution_threshold=periodic_solution_threshold, periodic_solution_strict=periodic_solution_strict,
                                         init_regime=init_regime, init_binding_indicator=init_binding_indicator,
                                         reset_check_ahead_periods_in_new_period=reset_check_ahead_periods_in_new_period,
                                         reset_regime_in_new_period=reset_regime_in_new_period, algo_truncation=algo_truncation))
    end
    if method == :news                              # LCP or regime formulation (obc_formulation; src/obc.jl)
        form, note = _resolve_formulation(ob, formulation; selection=selection)
        if form == :regime
            obc_solver_options = merge(obc_solver_options, (formulation=:regime, formulation_note=note))
        end
        isempty(note) || (form == :regime ? info_once(ob.model, note) : warn_once(ob.model, note))
    end
    if method != :occbin                            # src/obc.jl: the same loop with an LCP solver instead of the regime iteration
        return _simulate_obc(ob, shocks_in; method=method, horizon=_obc_horizon(obc_horizon), tol=obc_tol, raise=obc_raise,
                             periods=periods, check_ahead_periods=check_ahead_periods, max_check_ahead_periods=max_check_ahead_periods,
                             init=init, exo_pos=exo_pos, solver_options=obc_solver_options, fast_path=obc_fast_path, selection=selection,
                             ignored=(maxit=maxit, curb_retrench=curb_retrench, periodic_solution=periodic_solution,
                                      periodic_solution_threshold=periodic_solution_threshold, periodic_solution_strict=periodic_solution_strict,
                                      init_regime=init_regime, init_binding_indicator=init_binding_indicator,
                                      reset_check_ahead_periods_in_new_period=reset_check_ahead_periods_in_new_period,
                                      reset_regime_in_new_period=reset_regime_in_new_period, algo_truncation=algo_truncation))
    end
    k, n, n_exo, m = ob.k, ob.n, ob.n_exo, ob.model
    exo_idx = exo_pos === nothing ? collect(1:n_exo) : Int[_exo_index(m, p) for p in (exo_pos isa Union{AbstractString,Integer} ? [exo_pos] : exo_pos)]
    size(shocks_in, 2) == length(exo_idx) ||
        throw(ArgumentError("shocks have $(size(shocks_in, 2)) columns but exo_pos selects $(length(exo_idx)) shocks"))
    S = size(shocks_in, 1)
    S >= 1 || throw(ArgumentError("at least one shock period is needed"))
    shocks = zeros(S, n_exo)
    shocks[:, exo_idx] = Float64.(shocks_in)
    n_periods = max(Int(periods), S)
    max_check = max_check_ahead_periods
    if check_ahead_periods > max_check
        dynare_bug("occbin-check-ahead-periods", replicate_dynare_bugs) && throw(OccbinDynareBug("simul_check_ahead_periods ($check_ahead_periods) exceeds simul_max_check_ahead_periods ($max_check): " *
                                                       "Dynare 7.2's occbin.solver references an undefined variable 'simul' when it prints its warning"))
        check_ahead_periods = Int(max_check)
    end
    n0 = max(Int(check_ahead_periods), n_periods - S)                  # nperiods_0
    # a guess that ends after the window: Dynare cuts it one period before its end, and stops with error 312
    whole_guess = o.whole_guess && init_regime !== nothing && maxit > 1 && !isfinite(max_check) && !reset_regime_in_new_period && _last_start(init_regime, S) > n0 + 1 &&
                  !dynare_bug("occbin-window-cuts-guess", replicate_dynare_bugs)
    y0 = init === nothing || isempty(init) ? zeros(n) : Float64.(vec(collect(init)))
    length(y0) == n || throw(ArgumentError("init needs $n values (declaration order)"))
    init_orig = copy(y0)

    bi = init_binding_indicator === nothing ? falses(0, k) : BitMatrix(reshape(Bool.(collect(init_binding_indicator)), :, k))
    size(bi, 1) > n0 + 1 && throw(ArgumentError("init_binding_indicator has more rows than check_ahead_periods + 1"))
    size(bi, 1) < n0 + 1 && (bi = vcat(bi, falses(n0 + 1 - size(bi, 1), k)))

    piecewise = zeros(n_periods, n)
    history = Vector{Vector{Tuple{Vector{Int},Vector{Int}}}}()
    iters, periodic_flags, diag = Int[], Bool[], _Diag[]
    z = zeros(0, n)
    used = bi
    ss_out = Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}}[]
    rules_cur = Tuple{Matrix{Float64},Matrix{Float64},Vector{Float64}}[]
    first_rule(r) = isempty(r) ? (ob.P, ob.Q, zeros(n)) : r[1]

    for sp in 1:S
        _obc_tick()
        changed, it, increased = true, 0, false
        is_periodic = is_loop = false
        guess_it = init_regime !== nothing && sp <= length(init_regime)
        hist = BitMatrix[]
        max_err = fill(NaN, maxit)
        viol_exp = falses(maxit)
        n_viol = zeros(maxit)
        shock_here = sp == 1 || any(!iszero, view(shocks, sp, :))
        chosen_periodic, selected = false, nothing

        while changed && it < maxit && !is_periodic && !is_loop
            it += 1
            if any(view(bi, size(bi, 1), :)) && n0 < max_check
                bi = vcat(bi, falses(1, k))
                n0 += 1
                increased = true
            elseif n0 >= max_check
                bi = bi[1:min(size(bi, 1), Int(max_check) + 1), :]
                bi[end, :] .= false
            end
            size(bi, 1) < n0 + 1 && (bi = vcat(bi, falses(n0 + 1 - size(bi, 1), k)))
            if it == 1 && guess_it
                bi = _apply_regime_guess(bi, init_regime[sp], whole_guess)
                n0 = size(bi, 1) - 1
            end
            used = copy(bi)
            push!(hist, used)

            if shock_here
                if it == 1 && reset_regime_in_new_period
                    if reset_check_ahead_periods_in_new_period
                        n0 = max(Int(check_ahead_periods), n_periods - S)
                        bi = falses(n0 + 1, k)
                    else
                        bi = falses(size(bi)...)
                    end
                    used = copy(bi)
                    hist[end] = used
                end
                z, rules_cur = try
                    _path_rules(ob, used, y0, view(shocks, sp, :), _tmax(used))
                catch e
                    e isa OccbinExplosionError || rethrow()
                    throw(OccbinExplosionError("period $sp: " * e.msg, sp))
                end
                binding, relax, eb, er = check_constraints(ob, z .+ ob.ys')
                L = size(bi, 1)
                if isfinite(max_check) && max_check < L
                    E, pad = Int(max_check), L - Int(max_check)
                else
                    E, pad = L, 0
                end
                new_viol = binding[1:E, :] .& .!bi[1:E, :]
                new_rel = relax[1:E, :] .& bi[1:E, :]
                if any(new_viol) || any(new_rel)
                    max_err[it] = maximum(abs.(vcat(eb[1:E, :][new_viol], er[1:E, :][new_rel])))
                    changed = true
                    viol_exp[it] = any(new_viol)
                else
                    changed = false
                    max_err[it] = 0.0
                end
                # enforce the unconstrained regime beyond max_check_ahead_periods
                bind_new = vcat(binding[1:E, :], falses(pad, k))
                rel_new = vcat(relax[1:E, :], trues(pad, k))
                if k == 1     # solve_one_constraint: sum(bi - next guess), can be negative
                    n_viol[it] = sum(Int.(bi) .- Int.((bi .| bind_new) .& .!(bi .& rel_new)))
                else          # solve_two_constraints: newly binding periods, the larger of the two constraints
                    n_viol[it] = maximum(sum(.!bi[:, c] .& bind_new[:, c]) for c in 1:k)
                end
                if curb_retrench
                    # slow the update down: release at most the last binding period per constraint
                    retrench = falses(size(bi)...)
                    for j in 1:k
                        rb = findall(relax[1:E, j] .& bi[1:E, j])
                        r_all, b_all = findall(relax[1:E, j]), findall(bi[1:E, j])
                        isempty(rb) && continue
                        # Dynare asks for a slack period after the last binding one, and takes a multiplier of rounding size (-1e-18) for a slack constraint: the last period that
                        # violates its regime is then not released (`occbin-curb-retrench-rounding`)
                        r_all[end] >= b_all[end] || !dynare_bug("occbin-curb-retrench-rounding", replicate_dynare_bugs || _model_replicate_bugs(ob.model)) || continue
                        retrench[rb[end], j] = true
                    end
                    bi = (bi .| bind_new) .& .!retrench
                else
                    bi = (bi .| bind_new) .& .!(bi .& rel_new)
                end

                if it > 1 && changed && !increased
                    is_loop = any(h -> size(h) == size(bi) && h == bi, hist[1:it-1])
                    prev = hist[it-1]
                    same = size(prev) == size(bi) && prev == bi
                    small = all(sum(Int.(used[:, c]) .- Int.(bi[:, c])) <= periodic_solution_threshold for c in 1:k)
                    is_periodic = same && small
                    is_per_all = falses(it - 1)
                    is_per_all[it-1] = is_periodic
                    strict = is_periodic
                    if is_loop && !is_periodic && !periodic_solution_strict
                        cand = n_viol[1:it][.!viol_exp[1:it]]
                        ok = k == 1 ? any(c -> c <= periodic_solution_threshold, cand) : any(c -> c < periodic_solution_threshold, cand)
                        if ok
                            is_periodic = true
                            is_per_all = falses(it - 1)
                            is_per_all[1] = true         # consider all guesses
                        end
                    end
                    if is_periodic && periodic_solution
                        inx = collect(findfirst(is_per_all):it)
                        inx1 = [i for i in inx if !viol_exp[i]]
                        isempty(inx1) || (inx = inx1)
                        vals = (strict || isempty(inx1)) ? max_err[inx] : n_viol[inx]
                        best = inx[_argmin_nan(vals)]
                        bi = copy(hist[best])
                        chosen_periodic, selected = true, best
                        if best < it
                            used = copy(bi)
                            z, rules_cur = _path_rules(ob, used, y0, view(shocks, sp, :), _tmax(used))
                        end
                    end
                end
            else
                changed = false
                rules_cur = rules_cur[2:end]          # Dynare: SS = SS(2:end), the rule of the next period
                z = vcat(z[2:end, :], (ob.P * z[end, :])')
                size(z, 1) < size(bi, 1) && (z = vcat(z, (ob.P * z[end, :])'))
            end
        end

        if changed
            if maxit > algo_truncation
                if is_periodic
                    periodic_solution || throw(OccbinPeriodicError("period $sp: regime guesses alternate between two regimes (error 310); " *
                                                                   "use periodic_solution=true to pick the guess with the smallest error", sp))
                elseif is_loop
                    throw(OccbinLoopError("period $sp: regime guesses cycle without converging (error 313)", sp))
                else
                    throw(OccbinMaxitError("period $sp: no convergence in $maxit iterations (error 311)", sp))
                end
            else
                bi = copy(hist[end])
            end
        end
        any(view(used, size(used, 1), :)) &&
            throw(OccbinHorizonError("period $sp: a constraint binds at the end of the horizon; increase check_ahead_periods (error 312)", sp))
        push!(history, [_map_regime(view(used, :, j)) for j in 1:k])
        push!(iters, it)
        push!(ss_out, first_rule(rules_cur))
        push!(periodic_flags, changed && chosen_periodic)
        push!(diag, (max_err=max_err[1:it], violates=Vector{Bool}(viol_exp[1:it]), n_viol=n_viol[1:it], selected=selected))
        y0 = z[1, :]
        piecewise[sp, :] = y0
        bi = vcat(bi[2:end, :], falses(1, k))
    end
    _obc_tick()
    n_periods > S && (piecewise[S+1:end, :] = z[2:n_periods-S+1, :])

    linear = Matrix{Float64}(undef, n_periods, n)
    y = init_orig
    for t in 1:n_periods
        y = ob.P * y + (t <= S ? ob.Q * shocks[t, :] : zeros(n))
        linear[t, :] = y
    end
    OccbinResult(piecewise .+ ob.ys', linear .+ ob.ys', Matrix{Float64}(shocks_in), history, ob.ys, iters, exo_idx, periodic_flags,
                 diag, m.endo_names, m.exo_names, ss_out)
end
simulate(ob::Occbin, shocks::AbstractVector; kw...) = simulate(ob, reshape(Float64.(shocks), :, 1); kw...)

# ---------------------------------------------------------------------- options of the .mod file
# option names of occbin_setup / occbin_solver (JSON keys) -> simulate keywords
const _OCCBIN_MOD_OPTIONS = Dict{String,Tuple{Symbol,Type}}(
    "simul.periods" => (:periods, Int),
    "simul.maxit" => (:maxit, Int),
    "simul.curb_retrench" => (:curb_retrench, Bool),
    "simul.check_ahead_periods" => (:check_ahead_periods, Int),
    "simul.max_check_ahead_periods" => (:max_check_ahead_periods, Float64),
    "simul.periodic_solution" => (:periodic_solution, Bool),
    "simul.periodic_solution_threshold" => (:periodic_solution_threshold, Int),
    "simul.periodic_solution_strict" => (:periodic_solution_strict, Bool),
    "simul.reset_check_ahead_periods_in_new_period" => (:reset_check_ahead_periods_in_new_period, Bool),
    "simul.reset_regime_in_new_period" => (:reset_regime_in_new_period, Bool),
    "simul.max_rule_size" => (:max_rule_size, Float64),                  # JDyn's and pydyn's own
)

_asbool(v::Bool) = v
_asbool(v::Real) = v != 0
_asbool(v::AbstractString) = lowercase(strip(v)) in ("true", "1")
_asnum(v::Real) = Float64(v)
_asnum(v::AbstractString) = lowercase(strip(v)) in ("inf", "+inf") ? Inf : parse(Float64, v)

"""
    mod_options(ob) -> NamedTuple

`simulate` keywords set by the `.mod` file's `occbin_setup` / `occbin_solver` statements (applied in order, as Dynare
does: a later statement overrides an earlier one). Unset options keep Dynare's defaults. `simul_debug` only prints diagnostics in Dynare and is accepted;
the options of OccBin estimation and smoothing (`smoother_*`, `likelihood_*`, `filter_*`) are read by `occbin_filter_options`
(a warning says the simulation does not use them);
other options produce a warning.
"""
function mod_options(ob::Occbin)
    m = ob.model
    o = get(m.options, "occbin_options", Dict{String,Any}())     # every occbin_setup / occbin_solver statement, in order
    out = Dict{Symbol,Any}()
    unused, filt = String[], String[]
    for (key, v) in o
        if haskey(_OCCBIN_MOD_OPTIONS, key)
            kw, T = _OCCBIN_MOD_OPTIONS[key]
            out[kw] = T === Bool ? _asbool(v) : T === Int ? Int(round(_asnum(v))) : _asnum(v)
        elseif any(pre -> startswith(key, pre), ("smoother.", "likelihood.", "filter."))
            push!(filt, key)                          # read by occbin_filter_options (estimation, smoother)
        elseif key != "simul.debug"
            push!(unused, key)
        end
    end
    if _api_route(m)                                 # options_.occbin.simul.maxit = ... (dynare() passes its options_ itself)
        for (key, v) in line_fields(m, "occbin")
            haskey(_OCCBIN_MOD_OPTIONS, key) || continue
            kw, T = _OCCBIN_MOD_OPTIONS[key]
            v isa AbstractArray && length(v) == 1 && (v = first(v))
            out[kw] = T === Bool ? _asbool(v) : T === Int ? Int(round(_asnum(v))) : _asnum(v)
        end
    end
    merge!(out, _obc_mod_options(m))                 # options_.occbin.obc_method / obc_horizon (native lines, src/obc.jl)
    dobc = _obc_dobc_native(m)                       # with obc_moments_periods occbin_solver runs its own simulation for the moments
    if get(dobc, :obc_moments_periods, 0) == 0
        for k in (:obc_moments, :obc_moments_drop)
            haskey(dobc, k) && (out[k] = dobc[k])
        end
    end
    isempty(unused) || warn_once(m, "occbin_setup/occbin_solver options not implemented in JDyn (ignored): $(join(sort(unused), ", "))")
    isempty(filt) || warn_once(m, "occbin_setup options of the OccBin filters and smoother, not used by the simulation (they apply to " *
                                  "estimation and smoothing): $(join(sort(filt), ", "))")
    (; (k => out[k] for k in sort(collect(keys(out))))...)
end

"""
    surprise_shocks(ob) -> (shocks, exo_pos)

The shock sequence of the model's `shocks(surprise)` blocks as Dynare's `occbin.setup` builds it: the columns that
are not entirely zero, and their (1-based) positions among the exogenous variables.
"""
surprise_shocks(ob::Occbin) = surprise_shocks(ob.model)
function surprise_shocks(m::Model)
    blocks = [st for st in get(m.options, "shock_paths", Any[]) if get(st, "surprise", false) == true]
    isempty(blocks) && throw(ModelError("the model has no shocks(surprise) block"))
    used = [_shock_use(m, e, "surprise_shocks") for e in _shock_entries(m, "surprise_shocks")]
    out = zeros(maximum(p2 for u in used for (_, p2, _) in u.runs; init=0), m.n_exo)
    for u in used, (q1, q2, val) in u.runs
        out[q1:q2, u.exo] .= val
    end
    cols = [j for j in 1:m.n_exo if any(!iszero, out[:, j])]
    out[:, cols], cols
end

"""
    simulate(ob; kw...) -> OccbinResult

Simulate as the `.mod` file specifies: its `shocks(surprise)` blocks and the options given to `occbin_setup` /
`occbin_solver` (`simul_periods`, `simul_maxit`, `simul_curb_retrench`, `simul_check_ahead_periods`,
`simul_max_check_ahead_periods`, `simul_periodic_solution`, `simul_periodic_solution_threshold`,
`simul_periodic_solution_strict`, `simul_reset_check_ahead_periods_in_new_period`,
`simul_reset_regime_in_new_period`). Keyword arguments override them.
"""
function simulate(ob::Occbin; kw...)
    opts = Dict{Symbol,Any}(pairs(mod_options(ob)))
    merge!(opts, Dict{Symbol,Any}(kw))
    sh, pos = surprise_shocks(ob)
    haskey(opts, :exo_pos) || (opts[:exo_pos] = pos)
    simulate(ob, sh; opts...)
end

# ---------------------------------------------------------------------- impulse responses
"""
    irf(ob::Occbin, impulse; periods=40, baseline_shocks=nothing, kw...) -> (periods, n_endo)

Piecewise-linear impulse response: the simulation with `impulse` added to the first period's shocks minus the
simulation without it. Unlike a linear IRF this depends on the size and sign of the impulse and on the baseline.
See `irf_occbin` for Dynare's own definition (shock size, signs, horizon).
"""
function irf(ob::Occbin, impulse::AbstractVector; periods::Integer=40, baseline_shocks=nothing, kw...)
    base = baseline_shocks === nothing ? zeros(1, ob.n_exo) : copy(Float64.(baseline_shocks isa AbstractVector ? reshape(baseline_shocks, 1, :) : baseline_shocks))
    hit = copy(base)
    hit[1, :] .+= Float64.(impulse)
    a = simulate(ob, hit; periods=periods, kw...)
    b = simulate(ob, base; periods=periods, kw...)
    a.piecewise .- b.piecewise
end

"""
    irf_occbin(ob; periods=40, shocksize=nothing, exo_names=nothing, shocksigns=("pos","neg"), check_ahead_periods=30,
               maxit=30, init_regime=nothing, replicate_dynare_bugs=false, kw...) -> OccbinIRF

OccBin IRFs as Dynare's `occbin.irf` computes them (`t0 = 0`, no smoother). For each shock in `exo_names` (default
all) and each sign: one simulation with `+/- shocksize` in period 1 and zero shocks for `periods + 1` shock periods
(Dynare passes `options_.irf + 1` rows of shocks), minus the simulation without the shock. `shocksize` defaults to
the shock's standard deviation (0.01 if that is below 1e-9) and may be a scalar or one value per shock.
`check_ahead_periods` (30) and `maxit` (30) are the `irf` options, which replace the `simul` ones; further keywords
(`curb_retrench`, `periodic_solution`, ...) go to `simulate`. Each response has `periods + 1` rows, in deviations
from the steady state.

Dynare 7.2's `occbin.irf` fails for a model with more than one shock when `occbin_setup` had set `exo_pos` from a
`shocks(surprise)` block covering fewer shocks (SHOCKS then has one column per shock but `exo_pos` is stale).
JDyn computes the responses regardless; `replicate_dynare_bugs=true` throws `OccbinDynareBug` in that case.

Responses in a given state (Dynare's `options_.occbin.irf.t0`): `init`, the deviations of the variables from the steady state in the period before, and `first_shocks`, the shocks that
happen anyway in the first period; the responses are the differences from the path without the extra shock.
"""
function irf_occbin(ob::Occbin; periods::Integer=40, shocksize=nothing, exo_names=nothing, shocksigns=("pos", "neg"),
                    check_ahead_periods::Integer=30, maxit::Integer=30, init_regime=nothing, first_shocks=nothing,
                    replicate_dynare_bugs::Bool=false, obc_irf=nothing, obc_irf_replications=nothing, obc_irf_drop=nothing,
                    obc_irf_shock_scale=nothing, obc_irf_around_zero=nothing, obc_irf_seed=nothing, obc_irf_shocks=nothing, kw...)
    m = ob.model
    s = _obc_irf_settings(_obc_dobc_native(m); obc_irf=obc_irf, replications=obc_irf_replications, drop=obc_irf_drop,
                          shock_scale=obc_irf_shock_scale, around_zero=obc_irf_around_zero, seed=obc_irf_seed)
    if s.method != :occbin                             # DynareOBC's definitions (src/obc_irf.jl): `periods` rows
        (shocksize === nothing && init_regime === nothing && first_shocks === nothing) ||
            throw(ArgumentError("shocksize, init_regime and first_shocks are options of OccBin's IRFs: with obc_irf='fast', 'mean' or 'median' " *
                                "the size of the shock is set by obc_irf_shock_scale"))
        nms = String.(exo_names === nothing ? m.exo_names : (exo_names isa AbstractString ? [exo_names] : collect(exo_names)))
        sg = String.(shocksigns isa AbstractString ? [shocksigns] : collect(shocksigns))
        all(x -> occursin("pos", x) || occursin("neg", x), sg) || throw(ArgumentError("unknown shock sign in $sg"))
        out, offsets = _obc_averaged_irfs(ob, s, nms, sg, Int(periods), obc_irf_shocks, merge(_obc_mod_options(m), Dict{Symbol,Any}(kw)))
        return OccbinIRF(m.name, Int(periods), nms, sg, fill(s.shock_scale, length(nms)), copy(m.endo_names), out, offsets)
    end
    given = [k for (k, v) in (("obc_irf_replications", obc_irf_replications), ("obc_irf_drop", obc_irf_drop),
                              ("obc_irf_shock_scale", obc_irf_shock_scale), ("obc_irf_around_zero", obc_irf_around_zero),
                              ("obc_irf_seed", obc_irf_seed), ("obc_irf_shocks", obc_irf_shocks)) if v !== nothing]
    isempty(given) || throw(ArgumentError("$(join(given, ", ")) need obc_irf='fast', 'mean' or 'median' (OccBin's IRFs do not use them)"))
    names = String.(exo_names === nothing ? m.exo_names : (exo_names isa AbstractString ? [exo_names] : collect(exo_names)))
    idx = [_exo_index(m, nm) for nm in names]
    if haskey(m.options, "shock_paths") && (replicate_dynare_bugs || any(st -> get(st, "surprise", false) == true, m.options["shock_paths"]))
        _, stale = surprise_shocks(ob)
        length(stale) != m.n_exo && dynare_bug("occbin-irf-exo-pos", replicate_dynare_bugs) && throw(OccbinDynareBug("occbin.irf passes SHOCKS with $(m.n_exo) columns but exo_pos (set by occbin_setup from the " *
                                                          "shocks(surprise) block) has $(length(stale)) entries"))
    end
    if shocksize === nothing
        size_ = sqrt.(diag(m.Sigma_e)[idx])
        size_[size_ .< 1e-9] .= 0.01
    else
        size_ = Float64.(shocksize isa Real ? [shocksize] : collect(shocksize))
        length(size_) == 1 && (size_ = fill(size_[1], length(idx)))
        length(size_) == length(idx) || throw(ArgumentError("shocksize needs one value or one per shock"))
    end
    signs = String.(shocksigns isa AbstractString ? [shocksigns] : collect(shocksigns))
    for s in signs
        (occursin("pos", s) || occursin("neg", s)) || throw(ArgumentError("unknown shock sign $s"))
    end
    sim = (; periods=periods, check_ahead_periods=check_ahead_periods, maxit=maxit, init_regime=init_regime,
           replicate_dynare_bugs=replicate_dynare_bugs, _obc_mod_options(m)..., kw...)
    base_shocks = zeros(periods + 1, ob.n_exo)
    first_shocks === nothing || (base_shocks[1, :] = first_shocks)
    base = simulate(ob, base_shocks; sim...)
    out = Dict{Tuple{String,String},NamedTuple{(:piecewise, :linear),Tuple{Matrix{Float64},Matrix{Float64}}}}()
    for sign in signs, (nm, j, sz) in zip(names, idx, size_)
        sh = copy(base_shocks)
        sh[1, j] += occursin("pos", sign) ? sz : -sz
        r = simulate(ob, sh; sim...)
        out[(nm, sign)] = (piecewise=r.piecewise .- base.piecewise, linear=r.linear .- base.linear)
    end
    OccbinIRF(m.name, periods, names, signs, size_, copy(m.endo_names), out)
end

# ---------------------------------------------------------------------- plotted content
"""
    irf_table(res::OccbinIRF; variables=nothing)

The OccBin responses in long format, one row per shock, sign, variable, solution and period, as a vector of
named tuples `shock, sign, variable, period, solution, value`; `solution` is `"piecewise"` or `"linear"`. Periods
count from 1, the impact period (Dynare's `occbin.plot_irfs` plots the same arrays against 1:periods+1). Write it
with `write_csv`. `variables` selects variables (default all).
"""
function irf_table(res::OccbinIRF; variables=nothing)
    vars = variables === nothing ? res.variables : String.(variables)
    cols = [findfirst(==(v), res.variables) for v in vars]
    any(isnothing, cols) && throw(ArgumentError("unknown variable(s): $(join(vars[isnothing.(cols)], ", "))"))
    rows = NamedTuple{(:shock, :sign, :variable, :period, :solution, :value),Tuple{String,String,String,Int,String,Float64}}[]
    for sign in res.signs, shock in res.shocks
        r = res.responses[(shock, sign)]
        for (v, c) in zip(vars, cols), (sol, arr) in (("piecewise", r.piecewise), ("linear", r.linear)), t in 1:size(arr, 1)
            push!(rows, (shock=shock, sign=sign, variable=v, period=t, solution=sol, value=arr[t, c]))
        end
    end
    rows
end

"""
    irf_table(res::OccbinResult; variables=nothing, noconstant=false)

The simulated paths of `simulate(ob, ...)` in long format, `variable, period, solution, value` with `solution` equal
to `"piecewise"` or `"linear"`, plus the shock sequence of each requested exogenous variable (`solution = "shock"`),
the content of Dynare's `occbin_graph`. Values are levels, or deviations from the steady state with
`noconstant=true` (Dynare's `graph.steady_state` option). Exogenous variables among `variables` must be among the
shocks of the simulation, as in Dynare.
"""
function irf_table(res::OccbinResult; variables=nothing, noconstant::Bool=false)
    vars = variables === nothing ? res.endo_names[1:min(end, length(res.endo_names))] : String.(variables)
    rows = NamedTuple{(:variable, :period, :solution, :value),Tuple{String,Int,String,Float64}}[]
    T = size(res.piecewise, 1)
    for v in vars
        if (c = findfirst(==(v), res.endo_names)) !== nothing
            off = noconstant ? res.ys[c] : 0.0
            for (sol, arr) in (("piecewise", res.piecewise), ("linear", res.linear)), t in 1:T
                push!(rows, (variable=v, period=t, solution=sol, value=arr[t, c] - off))
            end
        elseif (e = findfirst(==(v), res.exo_names)) !== nothing
            col = findfirst(==(e), res.exo_pos)
            col === nothing && throw(ArgumentError("$v was not part of the shocks for OccBin"))
            for t in 1:T
                push!(rows, (variable=v, period=t, solution="shock", value=t <= size(res.shocks, 1) ? res.shocks[t, col] : 0.0))
            end
        else
            throw(ArgumentError("unknown variable $v"))
        end
    end
    rows
end

"""
    occbin_graph_table(ob, res) -> rows

`irf_table(res)` for the variable list and options of the `.mod` file's `occbin_graph` statement (all original
endogenous variables when the list is empty; `noconstant` is honoured).
"""
function occbin_graph_table(ob::Occbin, res::OccbinResult)
    m = ob.model
    st = findlast(s -> get(s, "statementName", "") == "occbin_graph", executed(m))
    list = st === nothing ? String[] : String.(get(executed(m)[st], "symbol_list", String[]))
    opts = st === nothing ? Dict{String,Any}() : get(executed(m)[st], "options", Dict{String,Any}())
    noconst = any(kv -> (occursin("steady_state", kv[1]) && kv[2] == false) || (occursin("noconstant", kv[1]) && kv[2] != false), opts)
    isempty(list) && (list = orig_endo_names(m))
    irf_table(res; variables=list, noconstant=noconst)
end
