# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# Heterogeneous agents (docs/HETEROGENEITY.md): what the functions of Dynare 7.2's matlab/+heterogeneity take from M_, and
# check_steady_state_input.m and load_steady_state.m (Copyright (C) 2025-2026 Dynare Team, author Normann Rion, GPL-3.0-or-later),
# ported from pydyn/heterogeneity/{context,check,load}.py, modified in 2026. Dynare's faults corrected here are the ids `het-...` of dynare_bugs.jl.

# ------------------------------------------------------------------------------------------------ values
const _HETBAD = "Misspecified steady-state input `steady_state`"

_het_names(v) = v isa AbstractString ? String[v] : v isa Cell ? String[string(x) for x in v.items] : String[]
_het_vector(v) = v isa Real ? Float64[v] : v isa AbstractArray ? (isempty(v) ? Float64[] : Float64.(vec(Array(v)))) : Float64[]
_het_scalar(v) = v isa Real ? Float64(v) : Float64(first(v))
_het_elements(v) = v isa MStruct ? MStruct[v] : v isa SArray ? v.items : MStruct[]

"The value as a dense real array with MATLAB's size (`isnumeric && isreal && ~issparse`), or nothing."
function _het_number(v)
    v isa Float64 && return fill(v, 1, 1)
    v isa Array{Float64} && return v
    v isa AbstractMatrix{Float64} && !(v isa AbstractSparseMatrix) && return Matrix{Float64}(v)
    nothing
end
"`number(v)` where the value is known to be numeric."
_het_num(v)::Array{Float64} = (a = _het_number(v); a === nothing ? merr("a dense real array was expected") : a)

_het_value(a::AbstractArray{Float64}) = ndret(Array(a))
_het_col(a) = isempty(a) ? zeros(0, 1) : ret(reshape(Float64.(vec(a)), :, 1))
_het_row(a) = ret(reshape(Float64.(vec(a)), 1, :))
_het_cellstr(names; row::Bool=false) = Cell(Any[names...], isempty(names) ? (0, 0) : row ? (1, length(names)) : (length(names), 1))
_het_clone(s::MStruct) = clone(s)

# ------------------------------------------------------------------------------------------------ the model
"""
The generated functions of the model as registers of builders: `agg` the aggregate block, `aux` its auxiliary variables, `het` the agents'
equations, `bounds` the bounds of ⟂.
"""
struct HetEquations
    agg::Union{Nothing,HetBuilder}
    agg_resid::Dict{Int,Int32}
    agg_g1::Dict{Int,Int32}
    aux::Union{Nothing,HetBuilder}
    agg_aux::Dict{Int,Int32}
    het::HetBuilder
    het_aux::Vector{Dict{Int,Int32}}
    het_resid::Dict{Int,Int32}
    het_g1::Dict{Int,Int32}
    bounds::HetBuilder
    lb::Dict{Int,Int32}
    ub::Dict{Int,Int32}
end

function HetEquations(f::Dict{String,String}, na, nx, npar, nix, nh, nhx)
    agg, aux = nothing, nothing
    agg_resid, agg_g1, agg_aux = Dict{Int,Int32}(), Dict{Int,Int32}(), Dict{Int,Int32}()
    if haskey(f, "dynamic_resid")
        agg = HetBuilder(["y" => 3na, "x" => nx, "params" => npar, "steady_state" => na, "yagg" => nix])
        agg_resid = _het_function!(agg, String[f["dynamic_resid_tt"], f["dynamic_resid"]], "residual")
        agg_g1 = _het_function!(agg, String[f["dynamic_resid_tt"], f["dynamic_g1_tt"], f["dynamic_g1"]], "g1_v")
    end
    if haskey(f, "set_auxiliary_variables")
        aux = HetBuilder(["y" => na, "x" => nx, "yagg" => nix, "params" => npar])
        agg_aux = _het_function!(aux, String[f["set_auxiliary_variables"]], "y")
    end
    het = HetBuilder(["y" => 3na, "x" => nx, "params" => npar, "steady_state" => 3na, "paramsh" => npar, "yh" => 3nh, "xh" => nhx])
    het_aux = Dict{Int,Int32}[]
    text = get(f, "dynamic_het1_set_auxiliary_variables", "")
    if !isempty(text)
        for lv in 0:15
            out = _het_function!(het, String[text], "yh"; step=lv)
            isempty(out) && break
            push!(het_aux, out)
        end
    end
    het_resid = _het_function!(het, String[f["dynamic_het1_resid_tt"], f["dynamic_het1_resid"]], "residual")
    het_g1 = _het_function!(het, String[f["dynamic_het1_resid_tt"], f["dynamic_het1_g1_tt"], f["dynamic_het1_g1"]], "g1_v")
    bounds = HetBuilder(["params" => npar])
    lb = _het_function!(bounds, String[f["dynamic_het1_complementarity_conditions"]], "lb")
    ub = _het_function!(bounds, String[f["dynamic_het1_complementarity_conditions"]], "ub")
    HetEquations(agg, agg_resid, agg_g1, aux, agg_aux, het, het_aux, het_resid, het_g1, bounds, lb, ub)
end

"What the functions of +heterogeneity take from M_, and the equations."
mutable struct HetContext
    model::Model
    nh::Int
    n_orig::Int
    nx::Int
    names::Vector{String}
    shocks::Vector{String}
    state_var::Vector{Int}
    states::Vector{String}
    n_agg::Int
    n_agg_orig::Int
    n_exo::Int
    agg_names::Vector{String}
    exo_names::Vector{String}
    param_names::Vector{String}
    params::Vector{Float64}
    g1_row::Vector{Int}
    g1_col::Vector{Int}
    agg_row::Vector{Int}
    agg_col::Vector{Int}
    aux_vars::Vector{Tuple{Int,Int}}
    aggregates::Vector{Tuple{String,Int,Int}}
    n_Ix::Int
    mult::Vector{Int}
    eq::Vector{Int}
    levels::Vector{Vector{Int}}
    set_auxiliary::Bool
    agg_auxiliary::Bool
    tags::Dict{Int,String}
    het_tags::Dict{Int,String}
    lead_lag::Matrix{Float64}
    eqs::HetEquations
    last_solver::Any                                      # what compute_steady_state's solver returned
end

"{equation number => its name tag}"
function _het_tags(t)
    out = Dict{Int,String}()
    if t isa Cell && !isempty(t.items)
        n = t.shape[1]
        for i in 1:n
            startswith(string(t.items[i+n]), "name") && get!(out, Int(_het_scalar(t.items[i])), string(t.items[i+2n]))
        end
    end
    out
end

"The generated functions of the model (the sidecar written by the preprocessor step, `_heterogeneity_sidecar`)."
function _het_files(m::Model)
    get!(m.cache, :het_files) do
        p = joinpath(m.json_dir, HET_M_FILE)
        isfile(p) || merr("the functions of the heterogeneous-agent model are missing: Dynare's preprocessor could not write them")
        Dict{String,String}(JSON.parsefile(p; dicttype=Dict{String,Any}))
    end::Dict{String,String}
end

function HetContext(m::Model, M::MStruct)
    het = _het_elements(get(M, "heterogeneity", nothing))
    length(het) == 1 || merr("Heterogeneous-agent models with more than one heterogeneity dimension are not allowed yet!")
    H = het[1]
    num(s, k) = Int(_het_scalar(s[k]))
    nh, n_orig, nx = num(H, "endo_nbr"), num(H, "orig_endo_nbr"), num(H, "exo_nbr")
    names, shocks = _het_names(H["endo_names"]), _het_names(H["exo_names"])
    state_var = Int.(_het_vector(H["state_var"]))
    n_agg, n_agg_orig, n_exo = num(M, "endo_nbr"), num(M, "orig_endo_nbr"), num(M, "exo_nbr")
    agg_names, exo_names, param_names = (_het_names(M[k]) for k in ("endo_names", "exo_names", "param_names"))
    params = _het_vector(M["params"])
    ints(s, k) = Int.(_het_vector(get(s, k, zeros(0, 0))))
    aux_vars = Tuple{Int,Int}[(num(a, "type"), num(a, "endo_index")) for c in (get(M, "aux_vars", nothing),) for a in (c isa Cell ? c.items : _het_elements(c))]
    ag = get(M, "heterogeneity_aggregates", nothing)
    n_Ix = ag isa Cell && !isempty(ag.items) ? ag.shape[1] : 0
    aggregates = Tuple{String,Int,Int}[(string(ag.items[i]), Int(_het_scalar(ag.items[i+n_Ix])), Int(_het_scalar(ag.items[i+2n_Ix]))) for i in 1:n_Ix]
    haux = get(H, "aux_vars", nothing)
    mult = Int[num(a, "endo_index") for a in (haux isa Cell ? haux.items : _het_elements(haux)) if num(a, "type") == 15]
    lv = get(H, "het_aux_levels", nothing)
    levels = lv isa Cell ? Vector{Int}[Int.(_het_vector(x)) for x in lv.items] : Vector{Int}[]
    eqs = get!(m.cache, :het_equations) do
        HetEquations(_het_files(m), n_agg, n_exo, length(param_names), n_Ix, nh, nx)
    end::HetEquations
    lli = get(M, "lead_lag_incidence", zeros(1, 0))
    lli = lli isa Real ? fill(Float64(lli), 1, 1) : isempty(lli) ? zeros(1, 0) : Matrix{Float64}(lli)
    HetContext(m, nh, n_orig, nx, names, shocks, state_var, names[state_var], n_agg, n_agg_orig, n_exo, agg_names, exo_names, param_names, params,
               ints(H, "dynamic_g1_sparse_rowval"), ints(H, "dynamic_g1_sparse_colval"), ints(M, "dynamic_g1_sparse_rowval"),
               ints(M, "dynamic_g1_sparse_colval"), aux_vars, aggregates, n_Ix, mult, Int.(_het_vector(H["dynamic_mcp_equations_reordering"])), levels,
               get(H, "set_auxiliary_variables", false) == true, get(M, "set_auxiliary_variables", false) == true && n_agg > 0,
               _het_tags(get(M, "equations_tags", nothing)), _het_tags(get(H, "equations_tags", nothing)), lli, eqs, nothing)
end

# ------------------------------------------------------------------------------------------------ evaluation
"load_steady_state.m hands [] as `steady_state` to the generated functions: STEADY_STATE() stops there."
function _het_check_steady(b::HetBuilder, ins::Vector{HetIns}, replicate::Bool)
    used = typemax(Int)
    rng = _het_range(b, "steady_state")
    for q in ins, c in (q.a, q.b), i in b.deps[c]
        i in rng && (used = min(used, i - first(rng) + 1))
    end
    used != typemax(Int) && dynare_bug("het-steady-state-operator", replicate) && merr("steady_state($used): out of bound 0 (dimensions are 0x0) (Dynare evaluates the equations of a model with " *
                                 "heterogeneous agents without the steady state, so STEADY_STATE() stops)")
end

"set_auxiliary_variables(y, x, yagg, params)"
function _het_set_aux(H::HetContext, y::Vector{Float64}, x::Vector{Float64}, yagg::Vector{Float64})
    b, out = H.eqs.aux, H.eqs.agg_aux
    y = copy(y)
    (!H.agg_auxiliary || b === nothing) && return y
    keys_ = collect(keys(out))
    regs = Int32[out[k] for k in keys_]
    r = _het_registers(b, "y" => y, "x" => x, "yagg" => yagg, "params" => H.params)
    _het_run!(r, _het_tape(b, regs))
    for (k, i) in enumerate(keys_)
        y[i] = r[regs[k]]
    end
    y
end

function _het_agg(H::HetContext, out::Dict{Int,Int32}, yy, x, yagg)
    b = H.eqs.agg::HetBuilder
    regs = Int32[out[i] for i in sort!(collect(keys(out)))]
    ins = _het_tape(b, regs)
    _het_check_steady(b, ins, _model_replicate_bugs(H.model))
    r = _het_registers(b, "y" => yy, "x" => x, "params" => H.params, "steady_state" => yy, "yagg" => yagg)
    _het_run!(r, ins)
    Float64[r[q] for q in regs]
end
_het_agg_resid(H, yy, x, yagg) = _het_agg(H, H.eqs.agg_resid, yy, x, yagg)

function _het_agg_g1(H::HetContext, yy, x, yagg)
    v = _het_agg(H, H.eqs.agg_g1, yy, x, yagg)
    n = 3 * H.n_agg + H.n_exo
    S = sparse(H.agg_row[1:length(v)], H.agg_col[1:length(v)], v, H.n_agg, n)
    dropzeros!(S)
end

"""
The outputs at every point for the agents' equations: the registers `outputs`, with `yh` and `xh` differing between the points.
`params`, `steady`: the parameters and steady state as compute_steady_state_tensor hands them to the functions.
"""
function _het_points(H::HetContext, outputs::Vector{Int32}, yy, x, yh::Matrix{Float64}, xh::Matrix{Float64}; params=nothing, steady=nothing)
    b = H.eqs.het
    ins = _het_tape(b, outputs)
    ph = _het_range(b, "paramsh")
    steady === nothing && any(o -> any(in(ph), b.deps[o]), outputs) &&
        merr("index (1): out of bound; value 1 out of bound 0 (Dynare 7.2 has no values for parameters declared with parameters(heterogeneity=...))")
    steady === nothing && _het_check_steady(b, ins, _model_replicate_bugs(H.model))
    p = params === nothing ? H.params : params
    r = _het_registers(b, "y" => yy, "x" => x, "params" => p, "steady_state" => steady === nothing ? yy : steady)
    rin = vcat(collect(_het_range(b, "yh")), collect(_het_range(b, "xh")))
    X = H.nx > 0 ? vcat(yh, xh) : yh
    _het_eval(b, ins, outputs, r, rin, X)
end

"dynamic_het1_set_auxiliary_variables(..., level) at every point: changes `yh`."
function _het_aux!(H::HetContext, level::Int, yy, x, yh, xh)
    level < length(H.eqs.het_aux) || return
    out = H.eqs.het_aux[level+1]
    keys_ = sort!(collect(keys(out)))
    yh[keys_, :] = _het_points(H, Int32[out[k] for k in keys_], yy, x, yh, xh)
    nothing
end

"The residuals (nh x points) and the derivatives (nh x columns x points) of the agents' equations."
function _het_resid_g1(H::HetContext, yy, x, yh, xh)
    R, J = H.eqs.het_resid, H.eqs.het_g1
    nj = length(J)
    regs = Int32[[R[i] for i in sort!(collect(keys(R)))]; [J[i] for i in sort!(collect(keys(J)))]]
    v = _het_points(H, regs, yy, x, yh, xh)
    n = size(yh, 2)
    dF = zeros(H.nh, 3 * H.nh + H.nx + 3 * H.n_agg + H.n_exo, n)
    @inbounds for k in 1:nj, p in 1:n
        dF[H.g1_row[k], H.g1_col[k], p] = v[H.nh+k, p] + 0.0
    end
    v[1:H.nh, :], dF
end

"The bounds of ⟂ on the agents' variables."
function _het_complementarity(H::HetContext)
    b = H.eqs.bounds
    bound(d, v0) = begin
        v = fill(v0, H.nh)
        if !isempty(d)
            keys_ = collect(keys(d))
            regs = Int32[d[k] for k in keys_]
            r = _het_registers(b, "params" => H.params)
            _het_run!(r, _het_tape(b, regs))
            v[keys_] = r[regs]
        end
        v
    end
    bound(H.eqs.lb, -Inf), bound(H.eqs.ub, Inf)
end

# ------------------------------------------------------------------------------------------------ check_steady_state_input.m
_hetbad(text) = merr("$_HETBAD: $text")

_het_isfield(f, s, name) = (s isa MStruct && haskey(s, f)) || _hetbad("the `$name` field is missing.")
_het_isstruct(v, name) = v isa Union{MStruct,SArray} || _hetbad("the `$name` field should be a structure.")

function _het_fun(f, name, symbs, fun, text, eq=nothing)
    bad = String[s for s in symbs if (eq === nothing ? !fun(f[s]) : fun(f[s]) != eq)]
    isempty(bad) || _hetbad("the following fields in `$name` $text: $(join(bad, ' ')).")
end

function _het_redundant(f, name, symbs, quiet, warn)
    more = quiet ? String[] : String[s for s in keys(f) if !(s in symbs)]
    isempty(more) || warn("Steady-state input `steady_state`. The following fields are redundant in `$name`: $(join(more, ' ')).")
end

function _het_missing(f, name, symbs, quiet, warn)
    bad = String[s for s in symbs if !haskey(f, s)]
    isempty(bad) || merr("$_HETBAD. The following fields are missing in `$name`: $(join(bad, ' ')).")
    _het_redundant(f, name, symbs, quiet, warn)
end

_het_size(v, d) = d <= ndims(v) ? size(_het_num(v), d) : 1
_het_ndims(v) = ndims(_het_num(v))
_het_isvec(v) = (a = _het_number(v); a !== nothing && ndims(a) == 2 && 1 in size(a))
_het_nonan(v) = !any(isnan, _het_num(v))
_het_increasing(v) = (a = vec(_het_num(v)); all(i -> a[i+1] - a[i] > 0, 1:length(a)-1))

"The entries of `s.order`; nothing where the field is absent."
function _het_permutation(s, name, symbs)
    haskey(s, "order") || return nothing
    f = s["order"]
    (f isa Cell && all(x -> x isa AbstractString, f.items)) ||
        _hetbad("the `$name.order` field should be a cell array of character vectors or a string array.")
    bad = sort!(unique(String[x for x in f.items if !(x in symbs)]))
    isempty(bad) || _hetbad("the set of variables of the `$name.order` field is not consistent with the information in M_ and the other " *
                            "fields in the steady-state structure `steady_state`. Problematic variables: $(join(bad, ' ')).")
    String[x for x in f.items]
end

function _het_positions(order, names)
    map(names) do n
        at = findall(==(n), order)
        length(at) == 1 || merr("cellfun: all values must be scalars when UniformOutput = true; use the 'UniformOutput', false option")
        at[1]
    end
end

function _het_permute(v, order)
    a = _het_number(v)
    a === nothing && return v
    ndims(a) > length(order) && merr("permute: PERM is too short")
    b = reshape(a, ntuple(d -> size(a, d), length(order)))
    ndret(Array(permutedims(b, order)))
end

_het_column(a) = ret(reshape(Vector{Float64}(vec(a)), :, 1))

"validate_d_grids"
function _het_dgrids!(ss, sizes, states, pol, opt, required, warn, replicate::Bool)
    d = get(ss, "d", nothing)
    grids = d isa MStruct ? get(d, "grids", nothing) : nothing
    shared = "no distribution-specific grid is set for states $(join(states, ' ')). The policy grids in `steady_state.pol.grids` shall be used."
    function default()
        sizes["d"] = _het_clone(sizes["pol"])
        dd = get(ss, "d", nothing)
        dd = dd isa MStruct ? _het_clone(dd) : MStruct()
        ss["d"] = dd
        dd["grids"] = ss["pol"]["grids"]
        nothing
    end
    if grids === nothing
        required && !opt.no_warning_d_grids && warn("In the steady-state input `steady_state.d.grids`, " * shared)
        return default()
    end
    _het_isstruct(grids, "steady_state.d.grids")
    symbs = String[keys(grids)...]
    if isempty(symbs)
        opt.no_warning_redundant || warn("In the steady-state input `steady_state.d.grids`, " * shared)
        return default()
    end
    more = String[s for s in symbs if !(s in states)]
    if !isempty(more)
        opt.no_warning_redundant || warn("In the steady-state input `steady_state.d.grids`, the following specification for the states grids in " *
                                         "the distribution structure are not useful: $(join(more, ' ')).")
        filter!(in(states), symbs)
    end
    name = "steady_state.d.grids"
    _het_fun(grids, name, symbs, _het_isvec, "are not dense real vectors")
    _het_fun(grids, name, symbs, _het_nonan, "contain NaN elements")
    _het_fun(grids, name, symbs, _het_increasing, "are not strictly increasing")
    for s in symbs
        a, b = vec(_het_num(grids[s])), vec(_het_num(pol["grids"][s]))
        for (x, y, word) in ((a[1], b[1], "minimum"), (a[end], b[end], "maximum"))
            x == y || _hetbad(@sprintf("`steady_state.d.grids.%s` has %s value %.6f which differs from `steady_state.pol.grids.%s` %s %.6f.",
                                       s, word, x, s, word, y))
        end
    end
    ss["d"] = _het_clone(ss["d"])
    new = _het_clone(grids)
    ss["d"]["grids"] = new
    sd = MStruct()
    sd["states"] = MStruct()
    sizes["d"] = sd
    for s in symbs
        a = _het_num(grids[s])
        sd["states"][s] = Float64(length(a))
        size(a, 1) == 1 && (new[s] = _het_column(a))
    end
    left = sort!(String[s for s in states if !(s in symbs)])
    if !isempty(left)
        required && !opt.no_warning_d_grids && warn("heterogeneity.het_stoch_simul: in the steady-state structure, no distribution-specific grid " *
            "set for states $(join(left, ' ')). The policy grids specified in pol.grids shall be used.")
        for s in left
            sd["states"][s] = sizes["pol"]["states"][s]
            given, column = pol["grids"][s], ss["pol"]["grids"][s]
            new[s] = size(given) != size(column) && dynare_bug("het-d-grid-row", replicate) ? given : column       # Dynare: a row stays a row
        end
    end
    nothing
end

"""
    `[steady_state, sizes, indices] = check_steady_state_input(M_, options_het_check, steady_state, flag_initial_guess)`

`opt`: the fields of options_.heterogeneity.check.
"""
function _het_check(H::HetContext, opt, given, guess::Bool, warn)
    given isa SArray && merr("steady_state must be one structure, not an array of structures")
    given isa MStruct || _hetbad("the steady-state input `steady_state` is not a structure.")
    ss, sizes, quiet = _het_clone(given), MStruct(), opt.no_warning_redundant
    states, shocks = H.states, H.shocks
    order = vcat(shocks, states)
    indices = MStruct()
    indices["states"], indices["shocks"], indices["order"] = _het_cellstr(states), _het_cellstr(shocks), _het_cellstr(order)

    # aggregate variables
    H.n_agg_orig == 0 && (ss["agg"] = MStruct())
    _het_isfield("agg", ss, "steady_state.agg")
    agg = ss["agg"]
    _het_isstruct(agg, "steady_state.agg")
    names = H.agg_names[1:H.n_agg_orig]
    _het_missing(agg, "steady_state.agg", names, quiet, warn)
    sizes["agg"] = Float64(length(agg))
    _het_fun(agg, "steady_state.agg", names, x -> (x isa Real) || (x isa AbstractArray{<:Real} && length(x) == 1), "are not real scalars")
    _het_fun(agg, "steady_state.agg", names, x -> !isnan(Float64(first(x))), "contain NaN values")

    # individual shocks
    _het_isfield("shocks", ss, "steady_state.shocks")
    sh = ss["shocks"]
    _het_isstruct(sh, "steady_state.shocks")
    _het_isfield("Pi", sh, "Pi")
    _het_isstruct(sh["Pi"], "steady_state.shocks.Pi")
    _het_isfield("grids", sh, "grids")
    _het_isstruct(sh["grids"], "steady_state.shocks.grids")
    sh = _het_clone(sh)
    ss["shocks"] = sh
    sh["grids"] = _het_clone(sh["grids"])
    for s in shocks
        (haskey(sh["grids"], s) && haskey(sh["Pi"], s)) ||
            _hetbad("shock $s requires both `steady_state.shocks.grids.$s` and `steady_state.shocks.Pi.$s` to be provided.")
        _het_isvec(sh["grids"][s]) || _hetbad("`steady_state.shocks.grids.$s` is not a dense real vector.")
        g = _het_num(sh["grids"][s])
        sh["grids"][s] = _het_column(g)
        _het_fun(sh["grids"], "steady_state.shocks.grids", (s,), _het_nonan, "contain NaN elements")
        _het_fun(sh["grids"], "steady_state.shocks.grids", (s,), _het_increasing, "are not strictly increasing")
        P = _het_number(sh["Pi"][s])
        (P === nothing || ndims(P) != 2) && _hetbad("`steady_state.shocks.Pi.$s` is not a dense real matrix.")
        for (d, word) in ((1, "row"), (2, "column"))
            size(P, d) == length(g) || _hetbad("`steady_state.shocks.Pi.$s` $word count does not match `steady_state.shocks.grids.$s` size.")
        end
        any(isnan, P) && _hetbad("`steady_state.shocks.Pi.$s` contains NaN elements.")
        any(<(0), P) && _hetbad("`steady_state.shocks.Pi.$s` contains negative elements.")
        for i in axes(P, 1)
            t = 0.0
            for j in axes(P, 2)
                t += P[i, j]
            end
            abs(t - 1) > opt.tol_check_sum && _hetbad("`steady_state.shocks.Pi.$s` has row sums different from 1.")
        end
    end
    _het_redundant(sh["grids"], "steady_state.shocks.grids", shocks, quiet, warn)
    _het_redundant(sh["Pi"], "steady_state.shocks.Pi", shocks, quiet, warn)
    sizes["n_e"], sizes["N_e"] = Float64(length(shocks)), 1.0
    for s in shocks
        n = length(_het_num(sh["grids"][s]))
        haskey(sizes, "shocks") || (sizes["shocks"] = MStruct())
        sizes["shocks"][s] = Float64(n)
        sizes["N_e"] = Float64(n * sizes["N_e"])
    end

    # policies
    _het_isfield("pol", ss, "steady_state.pol")
    pol = ss["pol"]
    _het_isstruct(pol, "steady_state.pol")
    _het_isfield("values", pol, "steady_state.pol.values")
    val = pol["values"]
    _het_isstruct(val, "steady_state.pol.values")
    orig = H.names[1:H.n_orig]
    name = "steady_state.pol.values"
    _het_missing(val, name, orig, true, warn)
    _het_redundant(val, name, orig, quiet, warn)
    _het_fun(val, name, orig, x -> _het_number(x) !== nothing, "are not dense real arrays")
    _het_fun(val, name, orig, _het_nonan, "contain NaN elements")
    _het_isfield("grids", pol, "steady_state.pol.grids")
    grids, gname = pol["grids"], "steady_state.pol.grids"
    _het_isstruct(grids, gname)
    _het_missing(grids, gname, states, quiet, warn)
    _het_fun(grids, gname, states, _het_isvec, "are not dense real vectors")
    _het_fun(grids, gname, states, _het_nonan, "contain NaN elements")
    _het_fun(grids, gname, states, _het_increasing, "are not strictly increasing")
    sizes["n_a"] = Float64(length(states))
    sp = MStruct()
    sp["N_a"], sp["states"] = 1.0, MStruct()
    sizes["pol"] = sp
    for s in states
        n = length(_het_num(grids[s]))
        sp["states"][s] = Float64(n)
        sp["N_a"] = Float64(n * sp["N_a"])
    end
    sizes["N_sp"] = Float64(sizes["N_e"] * sp["N_a"])
    new = _het_clone(pol)
    ss["pol"] = new
    new["grids"] = _het_clone(grids)
    for s in states
        new["grids"][s] = _het_column(_het_num(grids[s]))
    end
    sizes["n_pol"] = Float64(H.nh)
    _het_fun(val, name, orig, _het_ndims, "have a number of dimensions that is not consistent with the number of states and shocks", length(order))
    given_order = _het_permutation(pol, "steady_state.pol", order)
    given_order === nothing && merr("invalid use of undefined value")
    perm = _het_positions(given_order, order)
    for (group, what, size_) in ((shocks, "shocks", get(sizes, "shocks", nothing)), (states, "pol", sp["states"]))
        for (s, d) in zip(group, _het_positions(given_order, group))
            _het_fun(val, name, orig, x -> _het_size(x, d),
                     "have a dimension-$d size that is not compatible with the size steady_state.$what.grids.$s.", Int(size_[s]))
        end
    end
    values = MStruct()
    for k in keys(val)
        values[k] = _het_permute(val[k], perm)
    end
    new["values"] = values

    # distribution
    if !guess
        _het_isfield("d", ss, "steady_state.d")
        d = ss["d"]
        _het_isfield("hist", d, "steady_state.d.hist")
        h = _het_number(d["hist"])
        h === nothing && _hetbad("`steady_state.d.hist` is not a dense real array.")
        any(isnan, h) && _hetbad("`steady_state.d.hist` contains NaN elements.")
        _het_dgrids!(ss, sizes, states, pol, opt, true, warn, _model_replicate_bugs(H.model))
        ss["d"] = _het_clone(ss["d"])
        d_order = _het_permutation(d, "steady_state.d", order)
        d_order === nothing && (d_order = given_order)
        for (group, size_) in ((shocks, get(sizes, "shocks", nothing)), (states, sizes["d"]["states"]))
            for (s, k) in zip(group, _het_positions(d_order, group))
                _het_size(d["hist"], k) == Int(size_[s]) || _hetbad("dimension $k of `steady_state.d.hist` and `steady_state." *
                    "$(group === shocks ? "shocks" : "pol").grids.$s` have incompatible sizes.")
            end
        end
        ss["d"]["hist"] = _het_permute(d["hist"], _het_positions(d_order, order))
    else
        _het_dgrids!(ss, sizes, states, pol, opt, false, warn, _model_replicate_bugs(H.model))
    end
    sd = _het_clone(sizes["d"])
    sizes["d"] = sd
    n = 1
    for s in states
        n *= Int(sd["states"][s])
    end
    sd["N_a"] = Float64(n)
    sizes["N_om"] = Float64(n * sizes["N_e"])
    new["order"] = indices["order"]
    ss["d"] = _het_clone(ss["d"])
    ss["d"]["order"] = indices["order"]
    ss, sizes, indices
end

# ------------------------------------------------------------------------------------------------ load_steady_state.m
"The plain arrays of oo_.heterogeneity that the solvers work on."
Base.@kwdef mutable struct HetArrays
    x_bar::Matrix{Float64} = zeros(0, 0)          # policies, nh x N_sp
    pol_ind::Matrix{Int32} = zeros(Int32, 0, 0)   # 0-based interval of the policy grid, N_sp x states
    pol_w::Matrix{Float64} = zeros(0, 0)
    pol_inv_h::Matrix{Float64} = zeros(0, 0)
    pol_dims::Vector{Int} = Int[]
    d_dims::Vector{Int} = Int[]
    Mu::Matrix{Float64} = zeros(0, 0)
    sm::Matrix{Float64} = zeros(0, 0)
    Phi_e::SparseMatrixCSC{Float64,Int} = spzeros(0, 0)
    Phi::SparseMatrixCSC{Float64,Int} = spzeros(0, 0)
    pgrid::Vector{Vector{Float64}} = Vector{Float64}[]
    dgrid::Vector{Vector{Float64}} = Vector{Float64}[]
    on_ind::Matrix{Int32} = zeros(Int32, 0, 0)    # the distribution grid on the policy grid
    on_w::Matrix{Float64} = zeros(0, 0)
    y::Vector{Float64} = Float64[]
    x::Vector{Float64} = Float64[]
    Ne::Int = 0
    Nsp::Int = 0
    Nom::Int = 0
    same_grid::Bool = false
    d_ind::Matrix{Int32} = zeros(Int32, 0, 0)
    d_w::Matrix{Float64} = zeros(0, 0)
    d_inv_h::Matrix{Float64} = zeros(0, 0)
    d_x_bar::Matrix{Float64} = zeros(0, 0)
    hist::Vector{Float64} = Float64[]
    G::Vector{Float64} = Float64[]
    dG::SparseMatrixCSC{Float64,Int} = spzeros(0, 0)
    F::Matrix{Float64} = zeros(0, 0)
    dF::Array{Float64,3} = zeros(0, 0, 0)
end

_het_tile(v, inner, outer) = repeat(v; inner=inner, outer=outer)

"compute_model_indices: the aggregate variables in the agents' equations by date, the variables under SUM, the multipliers."
function _het_model_indices!(H::HetContext, indices, sizes)
    n = 3 * H.nh + H.nx                                        # columns of dF before those of the aggregate variables
    na, nx = H.n_agg, H.n_exo
    cols = sort!(unique(Int[c for c in H.g1_col if n < c <= n + 3na + nx]))
    at = cols .- n
    dG = MStruct()
    dG["all"] = _het_row(at)
    dG["exo"] = _het_row([a - 3na for a in at if a > 3na])
    dG["lead"] = _het_row([a - 2na for a in at if 2na < a <= 3na])
    dG["current"] = _het_row([a - na for a in at if na < a <= 2na])
    dG["lag"] = _het_row([a for a in at if a <= na])
    pick(list, v) = begin
        idx = Int.(_het_vector(v))
        Cell(Any[list[i] for i in idx], !isempty(idx) || length(list) != 1 ? (length(idx), 1) : (1, 0))   # MATLAB's shape of an empty selection
    end
    names = MStruct()
    names["exo"] = pick(H.exo_names, dG["exo"])
    ks = String["exo"]
    if H.n_agg_orig > 0
        for k in ("lead", "current", "lag")
            push!(ks, k)
            names[k] = pick(H.agg_names, dG[k])
        end
    end
    Y = MStruct()
    Y["ind_in_dG"], Y["names"], Y["ind_in_dF"] = dG, names, _het_row(cols)
    indices["Y"] = Y
    N_Y = MStruct()
    N_Y["all"] = Float64(length(cols))
    for k in ks
        N_Y[k] = Float64(length(_het_vector(dG[k])))
    end
    sizes["N_Y"] = N_Y
    in_agg, in_het, j = zeros(H.n_Ix), zeros(H.n_Ix), 1
    for a in H.aux_vars
        if a[1] == 14
            if H.aggregates[j][1] == "sum"
                in_agg[j], in_het[j] = a[2], H.aggregates[j][3]
            end
            j += 1
        end
    end
    Ix = MStruct()
    Ix["in_agg"], Ix["in_het"] = _het_col(in_agg), _het_col(in_het)
    indices["Ix"] = Ix
    sizes["N_Ix"] = Float64(H.n_Ix)
    mult = MStruct()
    mult["in_het"] = isempty(H.mult) ? zeros(0, 0) : _het_row(H.mult)
    indices["mult"] = mult
    nothing
end

"set_state_matrix: shocks and states (rows) at every point of the policy grid (columns)."
function _het_state_matrix(H::HetContext, ss)
    grids = Vector{Float64}[[vec(_het_num(ss["shocks"]["grids"][s])) for s in H.shocks]; [vec(_het_num(ss["pol"]["grids"][s])) for s in H.states]]
    N = prod(length, grids; init=1)
    out, inner = Matrix{Float64}(undef, length(grids), N), 1
    for (i, g) in enumerate(grids)
        out[i, :] = _het_tile(g, inner, N ÷ (inner * length(g)))
        inner *= length(g)
    end
    out
end

"compute_pol_matrices: the policies as rows (NaN for one that is not given)."
function _het_values(pol, names, N)
    X = fill(NaN, length(names), N)
    for (i, v) in enumerate(names)
        if haskey(pol, v)
            x = vec(_het_num(pol[v]))
            length(x) in (1, N) || merr("=: nonconformant arguments (op1 is 1x$N, op2 is 1x$(length(x)))")
            X[i, :] .= x
        end
    end
    X
end

"""
    `oo_het = load_steady_state(M_, options_het, oo_het, steady_state, flag_initial_guess)`

`(fields, arrays)`: the four structs of oo_.heterogeneity (`steady_state`, `sizes`, `mat`, `indices`) and the same matrices as plain
arrays. `out`: prints the steady state and the residuals. Dynare factorises the matrix mat.pol.Phi, which is the identity (linear
splines take their values at the nodes), and multiplies with the factors; the result is the policy itself, so the factors are stored and
the products left out.
"""
function _het_load(H::HetContext, opt, given, guess::Bool=false, warn=_ -> nothing, out=nothing)
    ss, sizes, indices = _het_check(H, opt.check, given, guess, warn)
    _het_model_indices!(H, indices, sizes)
    states, shocks, nh, no = H.states, H.shocks, H.nh, H.n_orig
    Ne, Nsp, Na_d, ns = Int(sizes["N_e"]), Int(sizes["N_sp"]), Int(sizes["d"]["N_a"]), length(states)
    pgrid = Vector{Float64}[vec(_het_num(ss["pol"]["grids"][s])) for s in states]
    dgrid = Vector{Float64}[vec(_het_num(ss["d"]["grids"][s])) for s in states]
    ind, w, inv_h = zeros(Int32, Nsp, ns), zeros(Nsp, ns), zeros(Nsp, ns)
    dind, dw = zeros(Int32, Na_d, ns), zeros(Na_d, ns)
    Phi, rows = sparse(1.0I, Ne, Ne), Ne
    outer, inner = Na_d, 1
    for (i, s) in enumerate(states)
        k, q = _het_bracket(pgrid[i], dgrid[i])
        outer ÷= length(dgrid[i])
        dind[:, i], dw[:, i] = _het_tile(k, inner, outer), _het_tile(q, inner, outer)
        inner *= length(dgrid[i])
        Phi = kron(_het_splines(k, q, length(pgrid[i])), Phi)
        rows *= length(pgrid[i])
        ind[:, i], w[:, i] = _het_bracket(pgrid[i], vec(_het_num(ss["pol"]["values"][s])))
        for j in 1:Nsp
            inv_h[j, i] = 1.0 / (pgrid[i][ind[j, i]+2] - pgrid[i][ind[j, i]+1])
        end
    end
    pdims, ddims = Int[length(g) for g in pgrid], Int[length(g) for g in dgrid]
    Mu = ones(1, 1)
    for s in Iterators.reverse(shocks)
        Mu = kron(Mu, _het_num(ss["shocks"]["Pi"][s]))
    end
    sm = _het_state_matrix(H, ss)
    Phi_e = _het_phi_e(ind, w, pdims, Mu)

    x_bar = _het_values(ss["pol"]["values"], H.names[1:no], Nsp)
    y = fill(NaN, H.n_agg)
    for i in 1:H.n_agg_orig
        y[i] = Float64(first(ss["agg"][H.agg_names[i]]))
    end
    x = zeros(H.n_exo)
    y = _het_set_aux(H, y, x, fill(NaN, H.n_Ix))
    yy = repeat(y, 3)
    yh, xh = fill(NaN, 3nh, Nsp), fill(NaN, H.nx, Nsp)
    nsh = length(shocks)
    yh[H.state_var, :] = sm[nsh+1:end, :]
    yh[nh+1:nh+no, :] = x_bar
    yh[2nh+1:2nh+no, :] = _het_csc_apply(x_bar, Phi_e)
    nsh > 0 && (xh = sm[1:nsh, :])
    if H.set_auxiliary
        ss["pol"] = _het_clone(ss["pol"])
        val = _het_clone(ss["pol"]["values"])
        ss["pol"]["values"] = val
        shape = size(_het_num(val[H.names[1]]))
        for (lv, members) in enumerate(H.levels)
            _het_aux!(H, lv - 1, yy, x, yh, xh)
            for i in members
                val[H.names[i]] = ndret(reshape(yh[nh+i, :], shape))
            end
            yh[2nh .+ members, :] = _het_csc_apply(yh[nh .+ members, :], Phi_e)
        end
        x_bar = vcat(x_bar, _het_values(val, H.names[no+1:end], Nsp))
    end

    eye_ = sparse(1.0I, Nsp, Nsp)
    count = _het_col(1:Nsp)
    pol = MStruct(["ind" => _het_value(ind .+ 1.0), "w" => _het_value(copy(w)), "inv_h" => _het_value(inv_h), "dims" => _het_col(pdims), "Phi" => eye_,
                   "sm" => _het_value(sm), "L" => eye_, "U" => eye_, "P" => count, "Q" => count, "Phi_e" => Phi_e, "x_bar" => _het_value(x_bar),
                   "x_bar_dash" => _het_value(x_bar), "grids_array" => Cell(Any[_het_col(g) for g in pgrid], (1, ns))])
    Nom = Ne * Na_d
    d = MStruct(["ind" => _het_value(dind .+ 1.0), "w" => _het_value(dw), "dims" => _het_col(ddims), "Phi" => Phi,
                 "grids_array" => Cell(Any[_het_col(g) for g in dgrid], (1, ns))])
    mat = MStruct(["pol" => pol, "d" => d, "Mu" => _het_value(Mu), "x" => _het_col(x), "y" => _het_col(yy)])
    A = HetArrays(pol_ind=ind, pol_w=w, pol_inv_h=inv_h, pol_dims=pdims, d_dims=ddims, Mu=Mu, sm=sm, Phi_e=Phi_e, Phi=Phi, x_bar=x_bar,
                  pgrid=pgrid, dgrid=dgrid, on_ind=dind, on_w=dw, y=yy, x=x, Ne=Ne, Nsp=Nsp, Nom=Nom)
    fields = MStruct(["steady_state" => ss, "sizes" => sizes, "mat" => mat, "indices" => indices])
    guess && return fields, A

    # the distribution
    A.same_grid = all(i -> pgrid[i] == dgrid[i], eachindex(pgrid))
    dx = _het_csc_apply(x_bar, Phi)
    ind, w, inv_h = zeros(Int32, Nom, ns), zeros(Nom, ns), zeros(Nom, ns)
    for (i, g) in enumerate(dgrid)
        ind[:, i], w[:, i] = _het_bracket(g, dx[H.state_var[i], :])
        for j in 1:Nom
            inv_h[j, i] = 1.0 / (g[ind[j, i]+2] - g[ind[j, i]+1])
        end
    end
    hist = Vector{Float64}(vec(_het_num(ss["d"]["hist"])))
    d["ind"], d["w"], d["x_bar"], d["inv_h"], d["hist"] = _het_value(ind .+ 1.0), _het_value(w), _het_value(dx), _het_value(inv_h), _het_col(hist)
    Ix = _het_gemv(dx, hist)
    yagg = H.n_Ix > 0 ? Ix[Int.(_het_vector(indices["Ix"]["in_het"]))] : Float64[]
    y = _het_set_aux(H, yy[H.n_agg+1:2H.n_agg], x, yagg)
    yy = repeat(y, 3)
    mat["y"] = _het_col(yy)
    A.y, A.d_ind, A.d_w, A.d_inv_h, A.d_x_bar, A.hist = yy, ind, w, inv_h, dx, hist
    if H.n_agg_orig > 0
        G, dG = _het_agg_resid(H, yy, x, yagg), _het_agg_g1(H, yy, x, yagg)
        mat["G"], mat["dG"] = _het_col(G), dG
        A.G, A.dG = G, dG
    end
    F, dF = _het_resid_g1(H, yy, x, yh, xh)
    mat["F"], mat["dF"] = _het_value(F), ndret(dF)
    A.F, A.dF = F, dF
    out === nothing || _het_show(H, fields, A, out)
    H.n_agg_orig > 0 && _het_refuse_nan(H, A.G, "heterogeneity_load_steady_state")
    H.n_agg_orig > 0 && !any(isnan, A.G) && maximum(abs, A.G) > opt.check.tolf &&
        merr("heterogeneity_load_steady_state: residuals too large on aggregate equations. Consider increasing the value of \"tolf\" option " *
             "if you nevertheless want to use the provided values.")
    fields, A
end

"Stops when residuals of the aggregate equations are NaN; Dynare's comparison with `tolf` lets them pass."
function _het_refuse_nan(H::HetContext, G, command)
    bad = findall(isnan, vec(G))
    (isempty(bad) || dynare_bug("het-nan-residuals-pass", _model_replicate_bugs(H.model))) && return nothing
    merr("$command: the residuals of the aggregate equations $(join(bad, ", ")) are NaN at this steady state. A parameter has no value, or a value of " *
         "the steady-state structure is missing or outside the domain of the equations. (Dynare 7.2 accepts such a steady state, and the responses are then NaN.)")
end

_het_g(v) = BUILTINS["sprintf"](nothing, Any["%g", Float64(v)], 1)::String

"display_steady_state, display_residuals"
function _het_show(H::HetContext, fields, A::HetArrays, out)
    ss, lines = fields["steady_state"], String["", "STEADY STATE"]
    if H.n_agg_orig > 0
        push!(lines, "", "Aggregate variables:")
        width = maximum(length, H.agg_names)
        for v in H.agg_names[1:H.n_agg_orig]
            push!(lines, rpad(v, width) * " \t\t " * _het_g(first(ss["agg"][v])))
        end
    end
    shape = Int[[Int(fields["sizes"]["shocks"][s]) for s in H.shocks]; A.d_dims]
    h = reshape(A.hist, shape...)
    rows, moments = String[], Vector{Float64}[]
    for (i, v) in enumerate(vcat(H.shocks, H.states))
        v in H.names || continue
        others = Tuple(k for k in 1:ndims(h) if k != i)
        marg = vec(sum(h; dims=others))
        g = _het_num(ss["d"]["grids"][v])
        if size(g, 1) == 1 && length(g) > 1
            out(join(lines, "\n") * "\n")
            merr("operator *: nonconformant arguments (op1 is 1x$(length(marg)), op2 is 1x$(length(g)))")
        end
        mean_ = 0.0
        for k in eachindex(marg)
            mean_ += marg[k] * g[k]
        end
        var_ = 0.0
        for k in eachindex(marg)
            var_ += marg[k] * ((g[k] - mean_) * (g[k] - mean_))
        end
        push!(rows, v)
        push!(moments, [mean_, sqrt(var_)])
    end
    out(join(lines, "\n") * "\n")
    values = Float64[moments[i][j] for i in eachindex(rows), j in 1:2]
    O = MStruct(["noprint" => false])
    _df_dyntable(O, "Heterogeneous state variables (unconditional moments):", Cell(Any["", "Mean", "Std. dev."], (1, 3)),
                 _het_cellstr(rows), values, 0, 0, 4)
    lines = String["", "", "RESIDUALS (at the steady state)", ""]
    function table(tags, n, value)
        heads = String["Equation $i" * (haskey(tags, i) ? " ($(tags[i]))" : "") for i in 1:n]
        wd = maximum(length, heads; init=0)
        String[rpad(heads[i], wd) * "\t" * _het_g(value(i)) for i in 1:n]
    end
    if H.n_agg_orig > 0
        push!(lines, "Aggregate equations:")
        append!(lines, table(H.tags, H.n_agg_orig, i -> A.G[i]))
        push!(lines, "")
    end
    push!(lines, "Heterogeneous equations (infinity norm over the grid):")
    append!(lines, table(H.het_tags, H.n_orig, i -> any(isnan, view(A.F, i, :)) ? NaN : maximum(abs, view(A.F, i, :))))
    out(join(lines, "\n") * "\n")
    nothing
end
