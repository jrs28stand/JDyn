# This file is part of JDyn. GPL-3.0-or-later; see LICENSE. No warranty.
# The OccBin smoother at the draws of a Metropolis-Hastings run and the distributions of the regimes, after the OccBin branch of Dynare 7.2's
# matlab/estimation/prior_posterior_statistics_core.m, prior_posterior_statistics.m and pm3.m (Copyright (C) 2005-2026 Dynare Team, GPL-3.0-or-later), as in
# pydyn/results_est.py. Called from posterior_smoother_statistics (src/posterior_moments.jl).

"""
The distributions of the regimes over the draws (`oo_.Smoother.Occbin_Regime`, `Occbin_Realtime_Regime`), for every period: `duration`, the periods until the last expected
change of regime, and `start`, the periods until the constraint binds (0 when it binds now or never).
"""
struct OccbinRegimeBands
    regime::SeriesDistribution
    realtime::SeriesDistribution
end

"An OccBin model whose smoother at the draws is OccBin's (options_.occbin.smoother.status)."
_occbin_posterior_smoother(est::Estimation) = !isempty(est.model.occbin_constraints) && occbin_options(est) !== nothing && occbin_options(est)["smoother.status"] !== false

"initial_estimation_checks.m for an OccBin model: what cannot follow the chains, before they run."
function _check_occbin_posterior(est::Estimation; bayesian_irf::Bool, moments_varendo::Bool, forecast::Bool)
    isempty(est.model.occbin_constraints) && return nothing
    oc = occbin_options(est)
    (oc === nothing || (oc["likelihood.status"] === false && oc["smoother.status"] === false)) && return nothing
    for (on, k) in ((bayesian_irf, "bayesian_irf"), (moments_varendo, "moments_varendo"))
        on && throw(EstimationError("initial_estimation_checks: OccBin is incompatible with the $k option (Dynare stops too)"))
    end
    forecast && _occbin_posterior_smoother(est) && throw(EstimationError("posterior forecasts of a model with occasionally binding constraints are not implemented"))
    nothing
end

"`run()` with the OccBin options that prior_posterior_statistics_core.m sets for the draws."
function _with_draw_options(run, est::Estimation)
    old = est.options["occbin"]
    oc = copy(old)
    oc["smoother.plot"] = false; oc["smoother.debug"] = false; oc["smoother.linear_smoother"] = false
    est.options["occbin"] = oc
    try
        return run()
    finally
        est.options["occbin"] = old
    end
end

"""
    _occbin_draw_smoother(est, run, rng; uncertainty) -> SmootherResult or nothing

The smoother of one draw; `run(; kw...)` calls `smooth` at the draw. With `uncertainty` (smoothed_state_uncertainty) and the piecewise Kalman filter the state of period 0 is
drawn from its smoothed distribution and the smoother runs again from that known state; when it fails: from the mean, then the first result again, then other draws, at most ten
rounds. `nothing` for a draw whose smoother fails: it is left out.
"""
function _occbin_draw_smoother(est::Estimation, run, rng; uncertainty::Bool)
    m = est.model
    res = run()
    sm = res.occbin.smoother
    o = est.options
    known = Int(o["lik_init"]) == 2 && Float64(o["Harvey_scale_factor"]) == 0
    if !sm.inversion_filter && sm.error_flag == 0 && uncertainty && !known
        ov, _, cnt = dr_ordering(m.lead_lag_incidence)
        state = collect(Int, ov)[cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth]
        ys, mean = sm.ys, sm.smoothed0[state]
        U, s = _psvdsym(res.Init_State_uncertainty[state, state])
        keep = findall(>(Float64(o["kalman_tol"])), s)
        root = U[:, keep] .* sqrt.(s[keep])'
        another() = (octave_exact() ? vec(omtimes(root, randn(rng, length(keep)))) : root * randn(rng, length(keep))) .+ mean
        # M_.endo_initial_state.values is zero but for the states: the deviations of the others from the steady state are -ys
        from(x) = (dev = -ys; dev[state] = x; run(; occbin_initial_state=dev, lik_init=2, Harvey_scale_factor=0.0))
        x = isempty(keep) ? mean : another()
        rounds, failed = 0, true
        while failed && rounds < 10
            rounds += 1
            res = from(x)
            failed = res.occbin.smoother.error_flag != 0
            if failed
                if !isempty(keep) && rounds == 1
                    # Dynare gives the mean without the steady state here
                    res = from(any(!iszero, ys[state]) && dynare_bug("occbin-mean-retry-without-steady-state", _model_replicate_bugs(m)) ? mean .- ys[state] : mean)
                    failed = res.occbin.smoother.error_flag != 0
                end
                if failed && rounds in (1, 10)
                    res = run()
                    failed = res.occbin.smoother.error_flag != 0
                else
                    x = another()                               # Dynare draws and tries again also when the smoother from the mean has worked
                    failed = true
                end
            end
        end
        sm = res.occbin.smoother
    end
    if sm.error_flag != 0
        println("\nprior_posterior_statistics: One of the draws failed with the error:\n", _posterior_draw_message(m, sm.error_flag))
        return nothing
    end
    res
end
_posterior_draw_message(m, code) = dynare_error_message([Float64(code), 0.0, 0.0, 0.0]; param_names=m.param_names)

"What pm3.m computes for `_occbin_regime`: (periods, names) of one draw. Dynare computes the third column with two constraints, `duration2`, as a start (`occbin-posterior-duration2`)."
function _regime_columns(hist::AbstractVector, k::Int, replicate::Bool)
    n = k == 1 ? 2 : 4
    X = zeros(length(hist), n)
    for (t, h) in enumerate(hist)
        X[t, 1] = h[1][2][end] - 1
        for j in 2:n
            reg, start = h[(j+1)÷2]
            i = findfirst(==(1), reg)
            X[t, j] = i === nothing ? 0.0 : start[i] - 1
            j == 3 && X[t, j] != start[end] - 1 && !dynare_bug("occbin-posterior-duration2", replicate) && (X[t, j] = start[end] - 1)
        end
    end
    X
end

"""
The regimes of a draw (periods, names). When the regimes of the last iterations alternate, the smoothed series belong to those that the last pass of the smoother took,
`sm.regime_history`. Dynare stores the ones after them for the draws: DSGE_smoother is called without the data set there, which leaves out its step back
(`occbin-posterior-periodic-regimes`).
"""
function _draw_regimes(sm::OccbinSmootherResult, k::Int, replicate::Bool)
    T = 1:size(sm.smoothed, 1)                                 # the histories end with the regime expected after the sample
    hist = sm.regime_history[T]
    if sm.warning_flag == 321 && !isempty(sm.regime_history_iter)
        last = sm.regime_history_iter[end][T]
        last != hist && dynare_bug("occbin-posterior-periodic-regimes", replicate) && (hist = last)
    end
    _regime_columns(hist, k, replicate), _regime_columns(isempty(sm.realtime_regime_history) ? hist : sm.realtime_regime_history[T], k, replicate)
end

function occbin_regime_bands(draws::AbstractVector, k::Int, conf::Float64)
    names = k == 1 ? ["duration", "start"] : ["duration1", "start1", "duration2", "start2"]
    dist(j) = begin
        X = zeros(length(draws), size(draws[1][j])...)
        for (d, r) in enumerate(draws); X[d, :, :] = r[j]; end
        series_distribution(names, X, conf; density=false)
    end
    OccbinRegimeBands(dist(1), dist(2))
end

function _store_occbin_regimes!(oo::MStruct, b::OccbinRegimeBands)
    Sm = _struct_or_new(oo, "Smoother")
    oo["Smoother"] = Sm
    Sm["Occbin_Regime"] = _store_series!(MStruct(), b.regime)
    Sm["Occbin_Realtime_Regime"] = _store_series!(MStruct(), b.realtime)
    oo
end

"The figures of pm3_core.m for the regimes: two panels on a 2 x 2 grid. Every figure has the same file name (prior_posterior_statistics.m gives empty names), so that the last stays."
function occbin_regime_band_figures(m, b::OccbinRegimeBands)
    figs = Figure[]
    for (sd, name, title) in ((b.regime, "Occbin_Regime", "OccBin regime"), (b.realtime, "Occbin_Realtime_Regime", "OccBin realtime regime"))
        t = collect(1.0:size(sd.mean, 1))
        panels = [Panel(v, [[Curve(t, sd.deciles[q, :, i]; color="#3a9d5d") for q in 1:9]; Curve(t, sd.mean[:, i]; color="#000000", label="mean")]) for (i, v) in enumerate(sd.names)]
        for f in 1:cld(length(panels), 2)
            push!(figs, Figure(string(m.name, "_", name, "_"), string(f == 1 ? title : name, " ", f), 2, 2, panels[2*f-1:min(2 * f, end)]))
        end
    end
    figs
end
