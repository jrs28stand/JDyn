# The restrictions of the `irf_calibration` and `moment_calibration` blocks: endogenous_prior_restrictions.m of Dynare 7.2 (Copyright (C)
# 2013-2023 Dynare Team, GPL-3.0-or-later), ported from pydyn's endogenous_restrictions.py.
#
# A block sets options_.endogenous_prior_restrictions.irf (or .moment): a cell with one row {variable, shock (or variable), periods (or
# lags), [lower upper]} per restriction. A restriction on several periods holds when one of them is inside the interval (logical OR); all
# rows must hold (logical AND). The interval is open. Parameter values that violate them get Dynare's info code 49: the likelihood gives them
# a posterior density of zero (the squared distances are the optimisers' penalty), and the prior sampler and the sensitivity analysis count
# them.

const _ENDO_PRIOR_INFO = 49

struct EndoRestriction
    a::String
    b::String
    periods::Vector{Float64}
    lo::Float64
    hi::Float64
end

struct EndoRestrictions
    irf::Vector{EndoRestriction}
    moment::Vector{EndoRestriction}
    relative_irf::Bool
end
Base.isempty(r::EndoRestrictions) = isempty(r.irf) && isempty(r.moment)

"A periods / lags / bound expression of a calibration block (`1:4`, `[1 3 5]`, `(-50)`, `-Inf`)."
function _cal_numbers(m::Model, s)
    s isa Real && return Float64[s]
    s isa AbstractArray && return Float64.(vec(s))
    t = strip(String(s))
    if startswith(t, "[") && endswith(t, "]")
        return reduce(vcat, [_cal_numbers(m, w) for w in split(t[2:end-1], r"[\s,;]+"; keepempty=false)]; init=Float64[])
    end
    mt = match(r"^(-?)\s*\((.*)\)$", t)                       # (1:2), -(1:2)
    mt === nothing || !occursin(':', mt.captures[2]) || (v = _cal_numbers(m, String(mt.captures[2])); return mt.captures[1] == "-" ? -v : v)
    value(w) = Float64(_eval_with_vars(m, String(w)))
    occursin(':', t) || return Float64[value(t)]
    p = split(t, ':')
    lo, hi = value(p[1]), value(p[end])
    step = length(p) == 3 ? value(p[2]) : 1.0
    collect(Float64, lo:step:hi)
end

"The rows of one `irf_calibration` / `moment_calibration` statement: a 1 x 4 `Vector{Any}` per restriction."
function _calibration_rows(m::Model, st)
    irf = st["statementName"] == "irf_calibration"
    list = st[irf ? "irf_restrictions" : "moment_calibration_criteria"]
    [Any[String(r[irf ? "endogenous" : "endogenous1"]), String(r[irf ? "exogenous" : "endogenous2"]),
         reshape(_cal_numbers(m, r[irf ? "periods" : "lags"]), 1, :),
         Float64[only(_cal_numbers(m, r["lower_bound"])) only(_cal_numbers(m, r["upper_bound"]))]] for r in list]
end

"A calibration block in options_: `options_.endogenous_prior_restrictions.irf` / `.moment` (n x 4 cells) and `options_.relative_irf`."
function _declare_calibration!(ws, st)
    m = ws.model
    rows = _calibration_rows(m, st)
    key = st["statementName"] == "irf_calibration" ? "irf" : "moment"
    c = Cell(Vector{Any}(undef, 4 * length(rows)), (length(rows), 4))
    for (i, r) in enumerate(rows), j in 1:4
        c.items[(j-1)*length(rows)+i] = r[j]
    end
    _setpath!(ws.options_, "endogenous_prior_restrictions.$key", c)
    o = get_or(st, "options", nothing)
    o isa AbstractDict && get(o, "relative_irf", false) == true && (ws.options_.relative_irf = true)
    old = get(m.cache, :endo_restrictions, nothing)
    old === nothing && (old = EndoRestrictions(EndoRestriction[], EndoRestriction[], false))
    new = _restriction_rows(c)
    m.cache[:endo_restrictions] = EndoRestrictions(key == "irf" ? new : old.irf, key == "moment" ? new : old.moment,
                                                   old.relative_irf || _optb(ws, "relative_irf", false))
    nothing
end

function _restriction_rows(c)
    (c isa Cell && !isempty(c.items)) || return EndoRestriction[]
    n = c.shape[1]
    length(c.shape) == 2 && c.shape[2] == 4 ||
        throw(ModelError("options_.endogenous_prior_restrictions: a cell array with four columns is expected (two names, the periods or lags, the interval)"))
    [EndoRestriction(String(c.items[i]), String(c.items[n+i]), Float64.(vec([c.items[2n+i];])), Float64(c.items[3n+i][1]), Float64(c.items[3n+i][2]))
     for i in 1:n]
end

"Take over restrictions that MATLAB lines wrote into `options_` (the blocks of the file register theirs as dynare() reaches them)."
function _sync_restrictions!(ws)
    O = ws.options_
    irf = _restriction_rows(_getpath(O, "endogenous_prior_restrictions.irf", nothing))
    mom = _restriction_rows(_getpath(O, "endogenous_prior_restrictions.moment", nothing))
    isempty(irf) && isempty(mom) && !haskey(ws.model.cache, :endo_restrictions) && return nothing
    ws.model.cache[:endo_restrictions] = EndoRestrictions(irf, mom, _optb(ws, "relative_irf", false))
    nothing
end

"The restrictions in force: those declared so far under dynare(), else (the Julia API) those of every block of the file."
function _endo_restrictions(m::Model)
    r = get(m.cache, :endo_restrictions, nothing)
    r === nothing || return r::EndoRestrictions
    # under dynare() a block acts from its place on
    get(m.cache, :dynare_driver, false) === true && return EndoRestrictions(EndoRestriction[], EndoRestriction[], false)
    irf, mom, rel = Any[], Any[], false
    for st in executed(m)
        k = get(st, "statementName", "")
        k == "irf_calibration" && (irf = _calibration_rows(m, st); o = get_or(st, "options", nothing);
                                   o isa AbstractDict && get(o, "relative_irf", false) == true && (rel = true))
        k == "moment_calibration" && (mom = _calibration_rows(m, st))
    end
    conv(rows) = EndoRestriction[EndoRestriction(r[1], r[2], vec(r[3]), r[4][1], r[4][2]) for r in rows]
    # options_.endogenous_prior_restrictions.x = {...} of a MATLAB line, for the kind that no block of the file gives
    line(k) = (c = _field_at(m.matlab_options, ("endogenous_prior_restrictions", k)); c === missing ? EndoRestriction[] : _restriction_rows(c))
    m.cache[:endo_restrictions] = EndoRestrictions(isempty(irf) ? line("irf") : conv(irf), isempty(mom) ? line("moment") : conv(mom), rel)
end

# Octave's A^n for integers n >= 0 (xpow.cc: repeated squaring, the next square times the product so far)
function _cal_power(squares::Vector{Matrix{Float64}}, kept::Dict{Int,Matrix{Float64}}, n::Int)
    haskey(kept, n) && return kept[n]
    top = 8 * sizeof(Int) - leading_zeros(n - 1) - 1
    while length(squares) <= top
        push!(squares, omtimes(squares[end], squares[end]))
    end
    kept[n] = omtimes(squares[top+1], _cal_power(squares, kept, n - (1 << top)))
end

# the single periods (or lags) of the restrictions: (t, row), rising t within a row
function _cal_entries(rows::Vector{EndoRestriction}, least)
    t, row = Int[], Int[]
    for (j, r) in enumerate(rows)
        whole = sort!(unique(Int[Int(v) for v in r.periods if v == floor(v) && (least === nothing || v >= least)]))
        append!(t, whole)
        append!(row, fill(j, length(whole)))
    end
    t, row
end

# info_irf / info_moment: per restriction the products over its periods of (0, 0) inside the bounds, else (49, squared distance)
function _cal_check(rows::Vector{EndoRestriction}, row::Vector{Int}, v::Vector{Float64})
    out = ones(length(rows), 2)
    seen = falses(length(rows))
    for (k, j) in enumerate(row)
        r = rows[j]
        inside = v[k] > r.lo && v[k] < r.hi
        d = v[k] < r.lo ? v[k] - r.lo : v[k] - r.hi
        a, b = inside ? (0.0, 0.0) : (Float64(_ENDO_PRIOR_INFO), d * d)
        out[j, 1] = seen[j] ? out[j, 1] * a : a
        out[j, 2] = seen[j] ? out[j, 2] * b : b
        seen[j] = true
    end
    out
end

_cal_any(v) = any(x -> x != 0 && !isnan(x), v)
# `if any(info)` on the n x 2 matrix: with one row `any` runs along the row, with several it needs both columns (a value exactly on a bound,
# at distance 0, then does not count)
_cal_violated(info) = size(info, 1) == 1 ? _cal_any(info) : _cal_any(view(info, :, 1)) && _cal_any(view(info, :, 2))

_cal_data(rows, t, row, v) = Any[hcat(Float64.(t[row .== j]), v[row .== j]) for j in eachindex(rows)]

"""
    _restriction_info(R, m, G, H, Sigma_e; dr, options, restrict, data=false)

`endogenous_prior_restrictions(...)` at a solution `y_t = G y_{t-1} + H u_t` (declaration order): `info = (code, penalty)`; with `data` also
`info_irf`, `info_moment`, `data_irf`, `data_moment`. `rules` / `options` are th_autocovariances' inputs (moments only), `restrict` the
declaration indices of dr.restrict_var_list.
"""
function _restriction_info(R::EndoRestrictions, m::Model, G::Matrix{Float64}, H::Matrix{Float64}, Sigma_e::Matrix{Float64};
                           rules=nothing, options=nothing, restrict=nothing, data::Bool=false)
    info = (0.0, 0.0)
    info_irf = info_moment = data_irf = data_moment = nothing
    if !isempty(R.irf)
        t, row = _cal_entries(R.irf, 1)
        rows = Int[get(m.ie, r.a, 0) for r in R.irf]
        cols = Int[get(m.ix, r.b, 0) for r in R.irf]
        (all(>(0), rows) && all(>(0), cols)) || throw(ModelError("irf_calibration: a variable or shock of the block does not exist"))
        shocks = sort(unique(cols))
        col = Int[searchsortedfirst(shocks, c) for c in cols]
        sd = sqrt.(diag(Sigma_e))
        NT = maximum(t; init=1)
        out = fill(NaN, NT, length(rows))
        if octave_exact()
            # RR = T^(t-1)*R*diag(sqrt(diag(M_.Sigma_e))) on the matrices dynare_resolve returns
            r = dr_ordering(m.lead_lag_incidence)[1]
            restrict !== nothing && all(in(restrict), rows) && (r = restrict)
            pos = zeros(Int, m.n_endo)
            pos[r] = 1:length(r)
            T, Rm = G[r, r], H[r, shocks]
            squares, kept = Matrix{Float64}[T], Dict{Int,Matrix{Float64}}(0 => Matrix{Float64}(I, size(T)...), 1 => T)
            scale = R.relative_irf ? fill(100.0, 1, length(shocks)) : reshape(sd[shocks], 1, :)
            for s in unique(t)
                RR = omtimes(_cal_power(squares, kept, s - 1), Rm) .* scale
                out[s, :] = Float64[RR[pos[rows[j]], col[j]] for j in eachindex(rows)]
            end
        else
            X = H[:, cols] .* (R.relative_irf ? fill(100.0, 1, length(cols)) : reshape(sd[cols], 1, :))
            for s in 1:NT
                out[s, :] = Float64[X[rows[j], j] for j in eachindex(rows)]
                X = G * X
            end
        end
        v = Float64[out[t[k], row[k]] for k in eachindex(t)]
        info_irf = _cal_check(R.irf, row, v)
        data && (data_irf = _cal_data(R.irf, t, row, v))
        _cal_violated(info_irf) && (info = (Float64(_ENDO_PRIOR_INFO), sum(info_irf[:, 2])))
    end
    if !isempty(R.moment)
        names = String[]
        for r in R.moment, v in (r.a, r.b)
            v in names && continue
            haskey(m.ie, v) || throw(ModelError("One of the variable specified does not exist"))
            push!(names, v)
        end
        t, row = _cal_entries(R.moment, nothing)
        lags = reduce(vcat, [r.periods for r in R.moment])
        ar = Int(max(abs(min(0.0, minimum(lags))), max(0.0, maximum(lags))))
        o = copy(options)
        o["ar"] = ar
        gamma, _ = _th_autocovariances(rules, Sigma_e, Int[m.ie[v] for v in names], o)
        g0 = Matrix{Float64}(gamma[1])
        n = length(names)
        s = [sqrt(g0[i, i]) for i in 1:n]
        first_ = Float64[g0[i, j] / (s[i] * s[j]) - (i == j) + (i == j ? g0[i, i] : 0.0) for i in 1:n, j in 1:n]
        v = map(eachindex(t)) do k
            r = R.moment[row[k]]
            i1, i2 = findfirst(==(r.a), names), findfirst(==(r.b), names)
            i, j = t[k] > 0 ? (i2, i1) : (i1, i2)
            t[k] == 0 ? first_[i, j] : Float64(gamma[abs(t[k])+1][i, j])
        end
        v = Float64.(v)
        info_moment = _cal_check(R.moment, row, v)
        data && (data_moment = _cal_data(R.moment, t, row, v))
        _cal_violated(info_moment) && (info = (Float64(_ENDO_PRIOR_INFO), info[2] + sum(info_moment[:, 2])))
    end
    data ? (info, info_irf, info_moment, data_irf, data_moment) : info
end

"The restrictions at an estimation's solution `(ys, G, Hs, params)` of the parameter vector `theta`."
function _restriction_info(R::EndoRestrictions, est::Estimation, theta::AbstractVector, ys, G, Hs, params, Q; data::Bool=false)
    m = est.model
    rules = options = nothing
    if !isempty(R.moment)
        sol = first_order(m; params=model_params(est, theta), qz_criterium=est.options["qz_criterium"], loglinear=est.options["loglinear"])
        rules = Rules(m, as_dr(sol))
        options = _moment_options(est, 0)
    end
    _restriction_info(R, m, G, Hs, Matrix{Float64}(Q); rules=rules, options=options, restrict=est.restrict, data=data)
end

"Dynare's penalty `info(4)` for the restrictions' `info`."
_restriction_penalty(info) = isfinite(info[2]) ? info[2] : 0.1
