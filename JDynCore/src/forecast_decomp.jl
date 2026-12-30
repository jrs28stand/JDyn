# Decompositions that go on into a forecast (docs/FORECAST_DECOMPOSITIONS.md): the setting `options_.shock_decomp.forecast_periods`, which Dynare does not have, and the
# forecasts that `shock_decomposition(forecast_type=...)` takes from oo_. Ported from pydyn (pydyn/forecast_decomp.py, pydyn/results_fd.py), which follows Dynare 7.2's
# matlab/shock_decomposition/shock_decomposition.m (Copyright (C) Dynare Team, GPL-3.0-or-later).

const _FD_SETTING = "options_.shock_decomp.forecast_periods"

"The setting `forecast_periods` as an integer: nothing, or empty as `[]` in MATLAB, is 0. Anything but a non-negative integer is an error."
function forecast_periods_value(v, what::AbstractString=_FD_SETTING)
    (v === nothing || v === missing || (v isa AbstractArray && isempty(v))) && return 0
    x = v isa AbstractArray && length(v) == 1 ? first(v) : v
    x isa Real && !(x isa Bool) && isfinite(x) && x >= 0 && x == round(x) ||
        throw(SmootherError("$what must be a non-negative integer, the number of periods to add after the last observation used (it is $(v isa AbstractArray ? collect(v) : repr(v)))"))
    Int(x)
end
"`forecast_periods` of a decomposition: the argument, else the line of the .mod file."
function _forecast_periods(m::Model, v, res=nothing)
    n = v === nothing ? forecast_periods_value(_field_at(m.matlab_options, ["shock_decomp", "forecast_periods"])) : forecast_periods_value(v, "forecast_periods")
    n > 0 && res isa SmootherResult && res.occbin !== nothing && _fd_occbin()
    n
end
_fd_occbin() = throw(SmootherError("forecast_periods ($_FD_SETTING) works with the linear smoother; the regimes of an OccBin model after the sample would have to be worked out. " *
                                   "Append rows of NaN to the data instead and use `occbin_smoother` and `occbin_shock_decomposition`"))

"""
The smoothed variables (deviations, a row per period) and shocks, followed by `periods` periods without observations: with nothing observed after the sample the smoother gives the
forecast from the last smoothed state and shocks of zero, and what it gives for the sample does not change. `step`: the transition of the state (`_decomp_step`).
"""
function _continued(smoothed::AbstractMatrix, shocks::AbstractMatrix, step, periods::Int)
    periods == 0 && return smoothed, shocks
    T = size(smoothed, 1)
    x = vcat(Matrix{Float64}(smoothed), zeros(periods, size(smoothed, 2)))
    for t in T+1:T+periods; x[t, :] = step(x[t-1, :]); end
    x, vcat(Matrix{Float64}(shocks), zeros(periods, size(shocks, 2)))
end

"""
`forecasts.run(..., 'smoother')`, dynare_estimation_1.m: what the forecasts of an estimation add to the observed variables, for the periods `start:horizon` after the sample (a row per
period, a column per variable): the trends and, with `prefilter`, the mean of the data in place of the steady state.
"""
function _added_to_observed(sm::SmootherResult, horizon::Int, start::Int=1)
    out = zeros(horizon + 1 - start, size(sm.smoothed, 2))
    T, first_ = size(sm.smoothed, 1), sm.first_obs
    for (k, i) in enumerate(sm.obs_index)
        c = sm.TrendCoeffs[i]
        out[:, i] = c .* (first_ + T - 1 .+ (start:horizon))
        get(sm.options, "prefilter", 0) == 1 && (out[:, i] .+= sm.obs_constant[k] - sm.solution.ys[i] - c * sum(first_:first_+T-1) / T)
    end
    out
end

# ------------------------------------------------------------------------------------------------ the statements
"The periods that `options_.shock_decomp.forecast_periods` adds in a statement."
function _sd_forecast_periods(ws, kind::AbstractString)
    v = _getpath(ws.options_, "shock_decomp.forecast_periods", nothing)
    n = try
        forecast_periods_value(v)
    catch e
        e isa SmootherError ? throw(ModelError("$kind: $(e.msg)")) : rethrow()
    end
    n > 0 && !isempty(ws.model.occbin_constraints) &&
        throw(ModelError("$kind: $_FD_SETTING is not supported in a model with occbin_constraints: these commands are linear, and the regimes after the sample would have to be worked " *
                         "out. In Julia, append rows of NaN to the data and use `occbin_smoother` and `occbin_shock_decomposition`"))
    n
end
"Notes how many periods the setting has added to `oo_.<field>`."
_sd_note_added!(ws, field, n::Int) = (get!(() -> Dict{String,Int}(), ws.state, :sd_added)[field] = n)
_sd_added(ws, field) = get(get(ws.state, :sd_added, Dict{String,Int}()), field, 0)
"Notes a forecast of this run with the paths of every variable: what `shock_decomposition(forecast_type=...)` takes for the variables that oo_ does not hold."
_sd_note_path!(ws, key; kw...) = (get!(() -> Dict{String,NamedTuple}(), ws.state, :sd_paths)[key] = values(kw); nothing)

"The steady state in the units of the smoothed variables and the forecasts: logs under `loglinear`, but levels for the auxiliary variables of exogenous leads and lags."
function _sd_log_ys(m::Model, res::SmootherResult)
    ys = Float64.(vec(res.SteadyState))
    res.loglinear || return ys
    k = log_mask(m) .& (ys .> 0)
    ys[k] = log.(ys[k])
    ys
end

"Runs `f` without its warnings, and forgets which bugs it has met."
function _silently(f)
    old = lock(() -> copy(_BUGS_WARNED), _BUGS_LOCK)
    try
        with_logger(f, NullLogger())
    finally
        lock(() -> (empty!(_BUGS_WARNED); union!(_BUGS_WARNED, old)), _BUGS_LOCK)
    end
end

"""
`(path, added)` of the forecast of this run that is in `stored` (index => series), one column per variable: the path itself, and the trends and data means that it holds (nothing: none).
`(nothing, nothing)` when the forecast in oo_ is another one, or was changed.
"""
function _sd_run_forecast(ws, ftype, pset, stored)
    key = ftype == "conditional" ? "conditional_forecast" : pset in ("calibration", "mle_mode") ? "forecast" : "MeanForecast"
    run = get(get(ws.state, :sd_paths, Dict{String,NamedTuple}()), key, nothing)
    run === nothing && return nothing, nothing
    m = ws.model
    if haskey(run, :smoothed)                                    # estimation(forecast=N) at the mode: its smoother and horizon
        sm, h = run.smoothed, run.horizon
        fc = try
            _silently(() -> forecast(sm, m; periods=h, var_list=copy(m.endo_names), simul_periods=run.simul_periods))
        catch e
            e isa InterruptException && rethrow()
            return nothing, nothing
        end
        run = (mean=reduce(hcat, [Float64.(vec(fc.Mean[v]))[end-h+1:end] for v in m.endo_names]), added=_added_to_observed(sm, h))
    end
    path = run.mean
    for (i, x) in stored
        (length(x) == size(path, 1) && all(t -> abs(x[t] - path[t, i]) <= 1e-9 * max(1.0, abs(x[t])), eachindex(x))) || return nothing, nothing
    end
    path, run.added
end

"""
The forecasts that `shock_decomposition(forecast_type=...)` decomposes: `(rows, means, ys, controlled)`, the variables that have one, their paths (index => series), the steady state to
subtract, and the paths of the controlled shocks. The corrections of the bugs `forecast-decomposition-list`, `-loglinear`, `-trend` and `conditional-decomposition-all-shocks` are here.
"""
function _sd_forecast_inputs(ws, ftype, pset, res::SmootherResult, i_var::Vector{Int}, src)
    m = ws.model
    rep = _model_replicate_bugs(m)
    n = length(m.endo_names)
    ys = Float64.(vec(res.SteadyState))
    logys = _sd_log_ys(m, res)
    logys != ys && !dynare_bug("forecast-decomposition-loglinear", rep) && (ys = logys)
    where_ = ftype == "conditional" ? "cond.Mean." : "Mean."
    series(path) = (v = _getpath(src, path, nothing); v === nothing ? nothing : Float64.(vec(farr(v))))
    controlled = nothing
    if ftype == "conditional"
        got = [series("controlled_exo_variables.Mean." * x) for x in m.exo_names]
        known = findfirst(!isnothing, got)
        if any(isnothing, got) && (known === nothing || dynare_bug("conditional-decomposition-all-shocks", rep))
            _sd_get(src, "controlled_exo_variables.Mean." * m.exo_names[findfirst(isnothing, got)], "conditional forecast")          # Dynare stops
        end
        controlled = [c === nothing ? zeros(length(got[known])) : c for c in got]
    end
    stored = Dict{Int,Vector{Float64}}()
    for i in 1:n
        x = series(where_ * m.endo_names[i])
        x === nothing || (stored[i] = x)
    end
    path, added = _sd_run_forecast(ws, ftype, pset, stored)
    means = Dict{Int,Vector{Float64}}(i => stored[i] for i in i_var if haskey(stored, i))
    rest = [i for i in 1:n if !haskey(means, i)]
    # the smoothed variables of a decomposition are deviations from their means and trends; an estimation puts these into its forecasts
    trends = added === nothing ? Dict{Int,Vector{Float64}}() : Dict(i => added[:, i] for i in 1:n if any(!iszero, view(added, :, i)))
    any(i -> haskey(means, i), keys(trends)) && dynare_bug("forecast-decomposition-trend", rep) && empty!(trends)
    plain(i, x) = haskey(trends, i) ? x - trends[i] : x
    means = Dict{Int,Vector{Float64}}(i => plain(i, x) for (i, x) in means)
    own = Dict{Int,Vector{Float64}}()
    if !isempty(rest) && !isempty(stored)
        lacking = [i for i in rest if !haskey(stored, i)]
        if !isempty(lacking) && path === nothing
            path = fill(NaN, length(first(values(stored))), n)
            rep || warn_once(m, "shock_decomposition(forecast_type=$ftype): there is no forecast of $(join(m.endo_names[lacking], ", ")). The forecast in oo_ was not computed in this " *
                                "run, or it was changed. These variables and their \"Initial values\" are NaN in the forecast periods; the contributions of the shocks are given. To have " *
                                "all numbers, name the variables in the command that computes the forecast.")
        end
        for i in rest; own[i] = plain(i, haskey(stored, i) ? stored[i] : path[:, i]); end
        # Dynare: zero for the variables that are not in the list, an error for those of the list that the forecast does not hold
        differs(i, x) = any(v -> !(abs(v - ys[i]) <= 1e-14 * max(1.0, abs(ys[i]))), x)
        (any(in(i_var), rest) || any(((i, x),) -> differs(i, x), own)) && dynare_bug("forecast-decomposition-list", rep) && empty!(own)
    end
    for i in i_var
        haskey(means, i) || haskey(own, i) || _sd_get(src, where_ * m.endo_names[i], "forecast")
    end
    rows = vcat(i_var, sort!([i for i in keys(own) if !(i in i_var)]))
    rows, merge(own, means), ys, controlled
end

"Warns when the forecast that is decomposed does not continue the sample: `oo_.forecast` against the forecast from the last smoothed state; a conditional forecast holds its starting values."
function _sd_check_start(ws, ftype, res::SmootherResult, i_var::Vector{Int}, means, len::Int)
    m = ws.model
    ys = _sd_log_ys(m, res)
    last_ = res.smoothed[end, :]
    start = get(ws.state, :forecast_start, nothing)
    idx = i_var
    if ftype == "conditional"
        gap = [abs(means[i][1] - ys[i] - last_[i]) for i in idx]
        size_ = [abs(ys[i]) + abs(last_[i]) for i in idx]
    elseif start !== nothing && start.other_mean                 # order > 1 or varexo_det: the paths differ for other reasons too, so the starting values of the states are compared
        idx = res.solution.state_var
        gap = [abs(start.y0[i] - start.ys[i] - last_[i]) for i in idx]
        size_ = [abs(ys[i]) + abs(last_[i]) for i in idx]
    else
        T = size(res.smoothed, 1)
        path = _continued(res.smoothed, res.shocks, _decomp_step(res), length(means[idx[1]]))[1][T+1:end, :]
        gap = [maximum(abs, means[i] .- ys[i] .- path[:, i]) for i in idx]
        size_ = [abs(ys[i]) + maximum(abs, path[:, i]) for i in idx]
    end
    any(k -> gap[k] > 1e-7 * max(size_[k], 1e-3), eachindex(gap)) || return nothing
    k = argmax(gap)
    plain = ftype == "unconditional"
    command, field = plain ? ("forecast", "forecast") : ("conditional_forecast", "conditional_forecast")
    T = size(res.smoothed, 1)
    d = get(ws.state, :sd_sample_date, nothing)
    when_ = d === nothing ? "period $T" : date2string(d[2] + T - 1, d[1])
    histval = (h = get(ws.M_, "endo_histval", nothing); h isa AbstractArray && !isempty(h))
    trends = _model_replicate_bugs(m) && (any(!iszero, res.TrendCoeffs) || get(res.options, "prefilter", 0) == 1)          # smoother2histval takes them over
    text = "shock_decomposition(forecast_type=$ftype, parameter_set=calibration): the forecast in oo_.$field does not start from the end of the sample ($when_). It differs from " *
           (plain ? "the forecast that continues the smoothed variables, by up to " : "the smoothed variables at that date, by ") *
           "$(@sprintf("%.3g", gap[k])) for $(m.endo_names[idx[k]]), and the decomposition puts this gap into \"Initial values\". "
    text *= histval ? "The forecast started from the values of histval or of an earlier smoother2histval, or it was computed with other parameters. " :
            "Without starting values, the $command command starts from the steady state. "
    text *= trends ? "smoother2histval does not help in this model: it takes the smoothed variables with their observation trends and the mean of prefiltered data as starting values. " :
            "To decompose the forecast that continues the sample, write `smoother2histval;` between calib_smoother and $command. "
    plain && (text *= (trends ? "To decompose the forecast that continues the sample, leave" : "Or leave") * " out forecast and forecast_type and write `$_FD_SETTING = $len;` (JDyn " *
                      "and pydyn only) before shock_decomposition: it adds $len periods after the sample. ")
    _first_time("forecast_type-start $ftype") && @warn text * "See docs/FORECAST_DECOMPOSITIONS.md."
    nothing
end
"`realtime_shock_decomposition` has a forecast option of its own."
_warn_realtime_periods(m::Model, n::Int) =
    warn_once(m, "$_FD_SETTING = $n has no effect on realtime_shock_decomposition, which has an option of its own: write realtime_shock_decomposition(forecast=$n, ...) to add $n " *
                 "forecast periods to each vintage.")
