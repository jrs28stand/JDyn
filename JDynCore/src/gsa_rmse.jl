# The fit analysis of the `sensitivity` command (rmse = 1): matlab/+gsa/monte_carlo_filtering.m, the last block of matlab/+gsa/run.m (GLUE)
# and the 'gsa' branch of matlab/estimation/prior_posterior_statistics{,_core}.m of Dynare 7.2 (Copyright (C) 2012-2016 European Commission,
# Copyright (C) 2005-2026 Dynare Team, GPL-3.0-or-later), ported from pydyn's gsa_rmse.py.
#
# The filters at the draws of a prior or Monte Carlo sample are written to <dname>/gsa/prior or gsa/mc with Dynare's file names; those of a
# posterior sample (ppost = 1) are the files _param, _filter_step_ahead and _update that the estimation writes to <dname>/metropolis when
# the .mod file has a sensitivity command.

"Whether the file has a sensitivity command: only then the estimation keeps the smoother's draws."
_gsa_wanted(m::Model) = any(st -> get(st, "statementName", "") == "sensitivity" || occursin("gsa.", String(get(st, "string", ""))), m.statements)

"The arrays prior_posterior_statistics_core.m stores (draws in the last dimension), from the per-draw series `_draw_series` returns."
function _gsa_stocks(series::Vector, est::Estimation)
    B = length(series)
    out = Pair{String,Array{Float64}}[]
    function stack(name, f)
        a = f(series[1])
        A = Array{Float64}(undef, size(a)..., B)
        d = ntuple(_ -> Colon(), ndims(a))
        for (b, s) in enumerate(series)
            A[d..., b] = f(s)
        end
        push!(out, name => A)
    end
    stack("smooth", s -> permutedims(s.smooth))
    stack("update", s -> permutedims(s.update))
    stack("filter_step_ahead", s -> permutedims(s.filter_step_ahead, (1, 2, 3)))
    stack("smoothed_constant", s -> permutedims(s.constant))
    stack("smoothed_trend", s -> permutedims(s.trend))
    stack("init_state", s -> s.init_state)
    stack("trend_coeff", s -> s.trend_coeff)
    stack("inno", s -> permutedims(s.innov))
    nvn = count(n -> startswith(n, "stderr ") && !(n[8:end] in est.model.exo_names), est.names)     # estim_params_.nvn
    nvn == 0 || series[1].error === nothing || stack("error", s -> permutedims(s.error))
    out
end

_gsa_chunks(B, per) = [(a, min(a + per - 1, B)) for a in 1:per:B]

"The files `<fname>_<stem><k>.mat` with `stock` (and `_param<k>` with `stock_logpo`, `stock_ys`), split by `options_.MaxNumberOfBytes`."
function _gsa_write_stocks(save, top::Float64, name, folder, params, logpo, ys, arrays; only=nothing)
    B = size(params, 1)
    per(k) = max(1, min(B, ceil(Int, top / k / 8)))
    for (stem, a) in arrays
        only !== nothing && !(stem in only) && continue
        numel = prod(size(a)[1:end-1])
        for (k, (lo, hi)) in enumerate(_gsa_chunks(B, per(numel)))
            d = ntuple(_ -> Colon(), ndims(a) - 1)
            s = hi > lo || ndims(a) < 3 ? a[d..., lo:hi] : a[d..., lo]
            save(joinpath(folder, "$(name)_$stem$k.mat"), Pair{String,Any}["stock" => s])
        end
    end
    for (k, (lo, hi)) in enumerate(_gsa_chunks(B, per(size(params, 2) + 2)))
        save(joinpath(folder, "$(name)_param$k.mat"), Pair{String,Any}["stock" => params[lo:hi, :], "stock_logpo" => _gcol(logpo[lo:hi]),
             "stock_ys" => ys[lo:hi, :]])
    end
end

"Options of the smoother runs at the draws."
function _gsa_smoother_kw(ws)
    kw = _smoother_kwargs(ws; full=false)
    for k in (:filtered_vars, :filter_covariance, :smoothed_state_uncertainty, :filter_step_ahead, :occbin, :filter_decomposition)
        delete!(kw, k)
    end
    kw[:filter_step_ahead] = [1]
    kw
end

"The smoother at every row of `x`: the series of `_draw_series` and the steady states."
function _gsa_smooth_draws(ws, est::Estimation, x::Matrix{Float64})
    kw = _gsa_smoother_kw(ws)
    series = Any[]
    ys = Matrix{Float64}(undef, size(x, 1), est.model.n_endo)
    for b in 1:size(x, 1)
        res = try
            smooth(est.model; estimation=est, theta=x[b, :], kw...)
        catch e
            e isa InterruptException && rethrow()
            _gsa_stop("the smoother at draw $b: $(sprint(showerror, e))")
        end
        push!(series, _draw_series(est, res, [1]))
        ys[b, :] = res.SteadyState
    end
    series, ys
end

"What a later `sensitivity(ppost=1, rmse=1)` reads of an estimation's posterior sample (`<dname>/metropolis`)."
function _gsa_store_posterior_files(ws, est::Estimation, params::Matrix{Float64}, logpo)
    _gsa_wanted(ws.model) && logpo !== nothing || return nothing
    dir = joinpath(output_folder(ws.model), "metropolis")
    mkpath(dir)
    name = ws.model.name
    for f in readdir(dir)
        occursin(Regex("^" * name * "_(update|filter_step_ahead|param)\\d+\\.mat\$"), f) && rm(joinpath(dir, f))
    end
    series, ys = _gsa_smooth_draws(ws, est, params)
    top = Float64(_optf(ws, "MaxNumberOfBytes", 1e8))
    _gsa_write_stocks((p, v) -> _mat5_write(p, v), top, name, dir, params, logpo, ys, _gsa_stocks(series, est); only=("update", "filter_step_ahead"))
    nothing
end

"`<dname>/metropolis/<fname>_param_irf1.mat` (PosteriorIRF.m): the parameter draws of the posterior impulse responses."
function _gsa_store_param_irf(ws, params::AbstractMatrix)
    _gsa_wanted(ws.model) || return nothing
    dir = joinpath(output_folder(ws.model), "metropolis")
    mkpath(dir)
    name = ws.model.name
    for f in readdir(dir)
        occursin(Regex("^" * name * "_param_irf\\d+\\.mat\$"), f) && rm(joinpath(dir, f))
    end
    _mat5_write(joinpath(dir, "$(name)_param_irf1.mat"), Pair{String,Any}["stock" => Matrix{Float64}(params)])
    nothing
end

"`<dname>/Output/<fname>_mean.mat` (marginal_density.m)."
function _gsa_store_posterior_mean(ws, est::Estimation, mean_, cov_)
    _gsa_wanted(ws.model) || return nothing
    hh = try
        octave_exact() ? Matrix{Float64}(oinv(Matrix{Float64}(cov_))) : inv(Matrix{Float64}(cov_))
    catch e
        e isa InterruptException && rethrow()
        fill(Inf, size(cov_))
    end
    names = Matrix{Any}(undef, est.n, 1)
    names[:, 1] = est.names
    _mat5_write(joinpath(output_folder(ws.model), "Output", "$(ws.model.name)_mean.mat"),
                Pair{String,Any}["xparam1" => _gcol(mean_), "hh" => hh, "parameter_names" => names, "SIGMA" => Matrix{Float64}(cov_)])
    nothing
end

"The posterior mean file and the smoother's draws that `sensitivity(ppost = 1)` reads, when the .mod file has a sensitivity command."
function _gsa_after_sampling!(ws, est::Estimation, mc::MCMCResult, post)
    _gsa_wanted(ws.model) || return nothing
    mean_, cov_ = _mh_covariance(mc)                   # marginal_density.m takes compute_mh_covariance_matrix.m's moments
    _gsa_store_posterior_mean(ws, est, mean_, cov_)
end

# ---------------------------------------------------------------------------------------------- prior_posterior_statistics('gsa', ...)
_gsa_draw_folder(r::GsaRun) = joinpath(_gsa_root(r), "gsa", r.og["pprior"] != 0 ? "prior" : "mc")

const _GSA_DATA_FIELDS = (:data, :rawdata, :nobs, :data_index, :no_more_missing)

"""
evaluate_likelihood.m keeps the first data set it has read (`persistent dataset_`) for the rest of the run, whatever data a later command
names (`gsa-first-likelihood-data`).
"""
function _gsa_kernel_estimation(r::GsaRun)
    est = r.est
    now = Any[getfield(est, k) for k in _GSA_DATA_FIELDS]
    first_ = get!(r.m.cache, :gsa_first_data, now)::Vector{Any}
    (all(isequal(first_[i], now[i]) for i in eachindex(now)) || !dynare_bug("gsa-first-likelihood-data", r.replicate)) && return est
    other = Estimation([getfield(est, k) for k in fieldnames(Estimation)]...)
    for (i, k) in enumerate(_GSA_DATA_FIELDS)
        setfield!(other, k, first_[i])
    end
    if _endo_prior(est) !== nothing
        other.options = copy(est.options)
        _setup_endogenous_prior!(other)
    end
    other
end

"The likelihood kernel and (unless `lik_only`) the filters at every stable draw, stored in `gsa/prior` or `gsa/mc`."
function _gsa_posterior_statistics(r::GsaRun)
    og, est, m, ws = r.og, r.est, r.m, r.ws
    folder = _gsa_draw_folder(r)
    for stem in ("filter_step_ahead", "inno", "smooth", "update")
        _gsa_clean(r, folder, "$(r.name)_$stem*.mat")
    end
    if isdir(folder)
        for f in readdir(folder)
            startswith(f, "$(r.name)_param") && endswith(f, ".mat") && !startswith(f, "$(r.name)_param_irf") && rm(joinpath(folder, f))
        end
    end
    empty!(r.files)
    d = _gsa_load(r, _gsa_sample_file(r))
    lpmat, lpmat0 = _gsa_saved_sample(d)
    x = hcat(lpmat0, lpmat)[_gidx(d["istable"]), :]
    B = size(x, 1)
    lb, ub = is_bayesian(est.prior) ? prior_bounds(est.prior, Float64(_gopt(r, "prior_trunc", 0))) : (est.lb, est.ub)
    logpo, ys = Vector{Float64}(undef, B), Matrix{Float64}(undef, B, m.n_endo)
    kernel = _gsa_kernel_estimation(r)
    for b in 1:B
        prior = log_prior(est, x[b, :])
        logpo[b] = prior + (log_posterior(kernel, x[b, :]; bounds=(lb, ub)) - prior)
    end
    series = Any[]
    if og["lik_only"] != 0
        for b in 1:B
            s = _gsa_solve(r, x[b, :])
            s.info == 0 && (ys[b, :] = s.ys)
        end
    else
        series, ys = _gsa_smooth_draws(ws, est, x)
    end
    arrays = isempty(series) ? Pair{String,Array{Float64}}[] : _gsa_stocks(series, est)
    horizon = Int(_gopt(r, "forecast", 0))
    save(p, v) = _gsa_save(r, p, v)
    if !isempty(series) && horizon > 0
        pf = posterior_forecast(est; params=x, horizon=horizon, var_list=copy(m.endo_names), keep_draws=true)
        hasproperty(pf, :mean_draws) && for (stem, v) in (("forc_mean", pf.mean_draws), ("forc_point", pf.point_draws))
            push!(arrays, stem => permutedims(Float64.(v), (3, 2, 1)))
        end
    end
    _gsa_write_stocks(save, Float64(_gopt(r, "MaxNumberOfBytes", 1e8)), r.name, folder, x, logpo, ys, arrays)
    _gsa_save(r, joinpath(folder, "$(r.name)_data.mat"), Pair{String,Any}["stock_gend" => Float64(est.nobs), "stock_data" => permutedims(est.data)])
    if _gflag(r, "bayesian_irf")
        # PosteriorIRF('gsa', ...) keeps the responses in files that no code of Dynare 7.2 reads afterwards
        _gsa_clean(r, folder, "$(r.name)_param_irf*.mat")
        _gsa_save(r, joinpath(folder, "$(r.name)_param_irf1.mat"), Pair{String,Any}["stock" => x])
        @warn "sensitivity: the impulse responses at the draws (options_.bayesian_irf left by an estimation) are not computed: Dynare writes them to gsa/ files that no command reads"
    end
    nothing
end

# ---------------------------------------------------------------------------------------------- monte_carlo_filtering.m
"The files of prior_posterior_statistics: `x`, `logpo`, the steady states and the one-step-ahead forecasts and updated variables."
function _gsa_read_draws(r::GsaRun, kind, want)
    folder = kind == "post" ? joinpath(_gsa_root(r), "metropolis") : _gsa_draw_folder(r)
    function numbered(stem)
        files = Tuple{Int,String}[]
        isdir(folder) && for f in readdir(folder)
            mt = match(Regex("^" * r.name * "_" * stem * "(\\d+)\\.mat\$"), f)
            mt === nothing || push!(files, (parse(Int, mt.captures[1]), joinpath(folder, f)))
        end
        String[p for (_, p) in sort!(files)]
    end
    files = numbered("param")
    isempty(files) && _gsa_stop("no $(_gsa_rel(r, folder))/$(r.name)_param*.mat: the RMSE analysis of a posterior sample needs an estimation with mh_replic (or load_mh_file), filtered_vars and smoother in this .mod file")
    np = r.est.n
    get_(p, k) = _gsa_load(r, p)[k]
    x = reduce(vcat, [(a = get_(p, "stock"); a isa AbstractMatrix ? Float64.(a) : reshape(_gsa_vec(a), 1, np)) for p in files])
    logpo = reduce(vcat, [_gsa_vec(get_(p, "stock_logpo")) for p in files])
    ys = reduce(vcat, [reshape(_garr(get_(p, "stock_ys")), length(_gsa_vec(get_(p, "stock_logpo"))), :) for p in files])
    filt = upd = nothing
    if want
        fs, us = numbered("filter_step_ahead"), numbered("update")
        (isempty(fs) || isempty(us)) && _gsa_stop("no $(_gsa_rel(r, folder))/$(r.name)_filter_step_ahead*.mat: the RMSE analysis needs an estimation with filtered_vars and smoother in this .mod file")
        # (steps, n, T + max, draws): the first step
        filt = cat([(a = Float64.(get_(p, "stock")); a = ndims(a) == 4 ? a : reshape(a, size(a)..., 1); a[1, :, :, :]) for p in fs]...; dims=3)
        upd = cat([(a = Float64.(get_(p, "stock")); ndims(a) == 3 ? a : reshape(a, size(a)..., 1)) for p in us]...; dims=3)
    end
    x, logpo, ys, filt, upd
end

_gsa_sum(a::AbstractVector) = _gsum(a)

"`(rmse, r2)` of the draws (draws x series)."
function _gsa_rmse_all(r::GsaRun, obs, sto_ys, filt, upd, istart, xparam1, xmean)
    js = Int[r.m.ie[v] for v in obs]
    gend = size(upd, 2)
    r.est.options["loglinear"] == true && !dynare_bug("gsa-loglinear-r2-levels", r.replicate) && (sto_ys = octave_exact() ? _mlog.(sto_ys) : log.(sto_ys))
    B = size(upd, 3)
    rm_, r2 = zeros(B, length(js)), zeros(B, length(js))
    for b in 1:B, (i, j) in enumerate(js)
        y0 = -sto_ys[b, j] .+ filt[j, 1:gend, b]
        yo = -sto_ys[b, j] .+ upd[j, :, b]
        e, y = (yo .- y0)[istart:end], yo[istart:end]
        mse, my = _gsum(e .* e) / length(e), _gsum(y .* y) / length(y)
        rm_[b, i], r2[b, i] = sqrt(mse), 1 - mse / my
    end
    out = Dict{String,Tuple{Matrix{Float64},Matrix{Float64}}}("MC" => (rm_, r2))
    for (key, theta) in (("mode", xparam1), ("pmean", xmean))
        theta === nothing || (out[key] = _gsa_rmse_at(r, theta, js, gend, istart, key == "mode"))
    end
    out
end

"The fit at one parameter vector (updated variables against one-step-ahead forecasts, as at the draws)."
function _gsa_rmse_at(r::GsaRun, theta, js, gend, istart, ratio_of_sums)
    res = smooth(r.m; estimation=r.est, theta=theta, _gsa_smoother_kw(r.ws)...)
    y0 = permutedims(res.filtered_dev[1, js, 1:gend])        # (periods, series), deviations as `res.updated`
    y = res.updated[:, js]
    if size(y0, 2) > 1 && dynare_bug("gsa-fit-at-mode-mixes-series", r.replicate)
        # reshape(squeeze(aK(1,jxj,1:gend)), [gend length(jxj)]): the matrix (series, time) is not transposed, so with two or more series
        # the forecasts are attributed to the wrong series and dates
        y0 = reshape(vec(permutedims(y0)), size(y0))
    end
    e, y = (y .- y0)[istart:end, :], y[istart:end, :]
    T = size(e, 1)
    se = Float64[_gsum(abs2.(view(e, :, i))) for i in axes(e, 2)]
    sy = Float64[_gsum(abs2.(view(y, :, i))) for i in axes(y, 2)]
    mse, my = se ./ T, sy ./ T
    (reshape(sqrt.(mse), 1, :), reshape(1 .- (ratio_of_sums ? se ./ sy : mse ./ my), 1, :))
end

function _gsa_monte_carlo_filtering(r::GsaRun)
    og, est, ws = r.og, r.est, r.ws
    obs = String.(og["var_rmse"])
    kind = og["ppost"] != 0 ? "post" : og["pprior"] != 0 ? "prior" : "mc"
    pfilt, alpha, pvalue = _gf(r, "pfilt_rmse"), _gf(r, "alpha_rmse"), _gf(r, "alpha2_rmse")
    istart = Int(max(2, _gf(r, "istart_rmse")))
    lik_only = og["lik_only"] != 0
    println("\nStarting sensitivity analysis\nfor the fit of EACH observed series ...\n")
    if _gsa_fig(r)
        println("Deleting old SA figures...")
        stems = ["_rmse_$kind"]
        og["ppost"] == 0 && lik_only && (stems = [stems[1] * "_lik_SA", stems[1] * "_post_SA"])
        for s in stems
            _gsa_clean(r, r.out, "$(r.name)$s*")
        end
        println("done !")
    end
    xparam1 = xmean = nothing
    mode_file = _gsa_mode_file(r)
    isempty(mode_file) || (xparam1 = _gsa_load_mode(r, mode_file; hessian=false)[1])
    mean_file = joinpath(_gsa_root(r), "Output", "$(r.name)_mean.mat")
    if og["ppost"] != 0 || (!isempty(mode_file) && isfile(mean_file))
        isfile(mean_file) || _gsa_stop("ppost=1 needs an estimation with a posterior sample in this .mod file ($(_gsa_rel(r, mean_file)) does not exist)")
        xparam1 = xmean = _gsa_vec(_gsa_load(r, mean_file)["xparam1"])
    end
    path = joinpath(r.out, "$(r.name)_$kind.mat")
    load = og["load_rmse"] != 0
    if load
        d = _gsa_load_path(path) === nothing && !haskey(r.files, path) ? Dict{String,Any}() : _gsa_load(r, path)
        if !haskey(d, "vvarvecm")
            println("WARNING: cannot load results since the list of variables used is not present in the mat file")
            load = false
        elseif String[String(v isa AbstractString ? v : only(v)) for v in vec(d["vvarvecm"])] != obs
            println("WARNING: cannot load results since the list of variables in the mat file differs from the one requested.")
            load = false
        end
    end
    rmse = Dict{String,Tuple{Matrix{Float64},Matrix{Float64}}}()
    local x, logpo2, likelihood, lnprior
    if !load
        x, logpo2, sto_ys, filt, upd = _gsa_read_draws(r, kind, og["ppost"] != 0 || !lik_only)
        if og["ppost"] != 0 || !lik_only
            println("\nComputing RMSE's...")
            rmse = _gsa_rmse_all(r, obs, sto_ys, filt, upd, istart, xparam1, xmean)
        end
        lnprior = Float64[log_prior(est, x[b, :]) for b in axes(x, 1)]
        likelihood = logpo2 .- lnprior
        println("... done!")
        out = Pair{String,Any}["x" => x, "logpo2" => _gcol(logpo2), "likelihood" => _gcol(likelihood)]
        if og["ppost"] != 0 || !lik_only
            append!(out, Pair{String,Any}["rmse_MC" => rmse["MC"][1], "r2_MC" => rmse["MC"][2], "vvarvecm" => _gsa_names_cell(obs)])
            for k in ("pmean", "mode")
                haskey(rmse, k) && append!(out, Pair{String,Any}["rmse_$k" => rmse[k][1], "r2_$k" => rmse[k][2]])
            end
        end
        og["ppost"] != 0 ? _gsa_save(r, path, out) : _gsa_append(r, path, out)
    else
        d = _gsa_load(r, path)
        x, logpo2, likelihood = _garr(d["x"]), _gsa_vec(d["logpo2"]), _gsa_vec(d["likelihood"])
        for k in ("MC", "mode", "pmean")
            haskey(d, "rmse_$k") && haskey(d, "r2_$k") && (rmse[k] = (_garr(d["rmse_$k"]), _garr(d["r2_$k"])))
        end
        lnprior = logpo2 .- likelihood
    end
    nfilt = floor(Int, pfilt * size(x, 1))
    lead = kind == "post" ? "Posterior" : kind == "prior" ? "Prior" : "MC"
    obs_tex = r.tex ? [_gsa_endo_tex(r)[v] for v in obs] : nothing
    if !haskey(rmse, "MC")
        # gsa.scatter_analysis(r2_MC, ...) is called whatever lik_only is, and r2_MC exists only without it
        if dynare_bug("gsa-likelihood-only-stops", r.replicate)
            println("JDyn: Dynare 7.2 stops with rmse and lik_only=1 (it plots an R2 that it has not computed)")
            _gsa_stop("'r2_MC' undefined")
        end
        return _gsa_likelihood_mapping(r, x, logpo2, likelihood, nfilt, kind, alpha, pvalue)
    end
    if _gsa_fig(r)
        println()
        _gsa_scatter_plots(r, rmse["MC"][2], obs_tex === nothing ? obs : obs_tex, "$(r.name)_r2_$kind", r.out, "R2 Scatter plot: $lead")
    end
    _gsa_rmse_mapping(r, obs, obs_tex, x, logpo2, likelihood, lnprior, rmse, nfilt, kind, lead, pfilt, alpha, pvalue, xparam1)
end

"The branch lik_only: the draws with the best posterior kernel, then with the best likelihood, against the others."
function _gsa_likelihood_mapping(r::GsaRun, x, logpo2, likelihood, nfilt, kind, alpha, pvalue)
    title = kind == "prior" ? "RMSE prior: " : "RMSE MC: "
    for (v, stem, what, good) in ((logpo2, "post", "Log Posterior Kernel", "posterior kernel"), (likelihood, "lik", "Log Likelihood Kernel", "likelihood"))
        order = sortperm(-v; alg=MergeSort)
        _gsa_mcf(r, x, order[1:nfilt], order[nfilt+1:end], Dict{String,Any}("name" => "rmse_$(kind)_$stem", "figtitle" => title * what,
                 "title" => title * what, "beha" => "better $good", "nobeha" => "worse $good", "pvalue_ks" => alpha, "pvalue_corr" => pvalue,
                 "alpha2" => 0, "names" => r.plain, "tex" => r.tex ? r.tex_names : nothing, "folder" => r.out))
    end
end

"The tables `<what> over the MC sample` and `<what> ranges after filtering`."
function _gsa_rmse_tables(r::GsaRun, what, obs, obs_tex, values, at, ixx, nfilt, keep, constant, kind, pfilt)
    noprint = _gflag(r, "noprint")
    ends(a) = (b = filter(!isnan, a); isempty(b) ? (NaN, NaN) : extrema(b))
    span = reduce(vcat, [collect(ends(values[:, i]))' for i in axes(values, 2)])
    println()
    heads = ["Variable", "min yr $what", "max yr $what"]
    tex_heads = ["\\text{$h}" for h in heads]
    if !noprint
        _gsa_table(r, "$what over the MC sample:", heads, obs, span, 0, 15, 5)
        obs_tex === nothing || dyn_latex_table(r.m, "$what over the MC sample:", "$(what)_MC", tex_heads, obs_tex, span, 0, 15, 5;
                                               caller="monte_carlo_filtering")
    end
    if constant !== nothing && any(constant)
        println("\nRMSE is not varying significantly over the MC sample for the following variables:")
        println(join(obs[constant], "\n"))
        println("These variables are excluded from SA")
        println("[Unless you treat these series as exogenous, there is something wrong in your estimation !]")
    end
    used = findall(keep)
    pct = _num2str(pfilt * 100)
    println("\nSample filtered the $pct% best $what's for each observed series ...\n")
    what == "R2" && println("R2 ranges after filtering:")
    prior = kind == "prior"
    heads = ["Variable", "min", "max", "min", "max", prior ? "posterior mode" : "posterior mean"]
    v = values[:, used]
    rows = fill(NaN, length(used), 5)
    for j in eachindex(used)
        a, b = ends(v[ixx[1:nfilt, j], j]), ends(v[ixx[nfilt+1:end, j], j])
        rows[j, :] = [a[1], a[2], b[1], b[2], at[j]]
    end
    (noprint || isempty(used)) && return
    names = obs[used]
    fin = filter(isfinite, vec(rows))
    len = isempty(fin) ? 4 : max(ceil(Int, maximum(log10.(abs.(fin)))), 1) + 6
    all(<(0), rows; dims=1) |> vec |> any && all(vec(any(<(0), rows; dims=1))) && (len += 1)      # if any(data_mat < 0): a row vector
    width = max(maximum(length, heads[2:end]), len, 13) + 2
    lw = maximum(length, vcat(heads[1], names)) + 2
    cells = prior ? ["", "best $pct% filtered", "", "remaining 90%"] : ["", "best  filtered", "", "remaining"]
    text = lpad.(cells, width)
    _df_dyntable(r.ws.options_, "$what ranges after filtering:", _gsa_cell(heads), _gsa_cell(names), rows, 0, width, 5, " "^lw * join(text))
    if obs_tex !== nothing
        extra = prior ? " & \\multicolumn{2}{c}{best $pct filtered} & \\multicolumn{2}{c}{remaining 90\\%}\\\\" :
                        " & \\multicolumn{2}{c}{best filtered} & \\multicolumn{2}{c}{remaining}\\\\"
        dyn_latex_table(r.m, "$what ranges after filtering:", "$(what)_ranges_after_filtering", ["\\text{$h}" for h in heads], obs_tex[used],
                        rows, 0, width, 5; optional_header=[extra], caller="monte_carlo_filtering")
    end
end

function _gsa_rmse_mapping(r::GsaRun, obs, obs_tex, x, logpo2, likelihood, lnprior, rmse, nfilt, kind, lead, pfilt, alpha, pvalue, xparam1)
    og, npar = r.og, size(x, 2)
    rmse_MC, r2_MC = rmse["MC"]
    nv = length(obs)
    nanv = fill(NaN, nv)
    key = kind == "post" || (kind == "mc" && haskey(rmse, "pmean")) ? "pmean" : "mode"
    rmse_txt, r2_txt = haskey(rmse, key) ? (vec(rmse[key][1]), vec(rmse[key][2])) : (nanv, nanv)
    ixx = reduce(hcat, [sortperm(rmse_MC[:, i]; alg=MergeSort) for i in 1:nv])
    good, bad = [ixx[1:nfilt, i] for i in 1:nv], [ixx[nfilt+1:end, i] for i in 1:nv]
    PP, PPV = ones(npar, nv), ones(nv, nv, npar)
    for j in 1:npar
        for i in 1:nv
            PP[j, i] = smirnov_test(x[bad[i], j], x[good[i], j], alpha)[2]
        end
        for i in 1:nv, k in 1:nv
            if k == i
                PPV[i, k, j] = PP[j, i]
            elseif PP[j, i] < alpha && PP[j, k] < alpha
                PPV[i, k, j] = smirnov_test(x[good[i], j], x[good[k], j], alpha)[2]
            end
        end
    end
    label = obs_tex === nothing ? obs : obs_tex
    base = _gsa_stem(r, r.out, "$(r.name)_rmse_$kind")
    if _gsa_fig(r)
        for (v, title, stem) in ((lnprior, "Log Prior", "lnprior"), (likelihood, "Log Likelihood", "lnlik"), (logpo2, "Log Posterior", "lnpost"))
            name = "RMSE $lead: $title"
            f = _GsaFigure(name, 3, 3)
            for i in 1:nv
                k, fno = (i - 1) % 9 + 1, (i - 1) ÷ 9 + 1
                k == 1 && (f = _GsaFigure("$name $fno", 3, 3))
                c = _gpanel!(f, k, label[i])
                _gsa_cumplot!(c, v[good[i]], _GSA_BLUE)
                _gsa_cumplot!(c, v, _GSA_BLACK)
                _gsa_cumplot!(c, v[bad[i]], _GSA_RED)
                if k == 9 || i == nv
                    _gsa_saveas(r, "$(base)_$stem$fno", f)
                    # monte_carlo_filtering.m writes the loader of the posterior's likelihood figure over that of the prior figure
                    t = stem == "lnlik" && kind == "post" ? "lnprior" : stem
                    _gsa_tex_loader(r, "$(base)_$t$fno", "filt_mc_.m", _gsa_textwidth(r) * min(k / 3, 1), "$name $fno", "rmse_$(kind)_$t:$fno")
                end
            end
        end
    end
    keep, constant = falses(nv), falses(nv)
    for i in 1:nv
        col = rmse_MC[:, i]
        n = length(col)
        if n > 1
            mu = _gsum(col) / n
            cv = sqrt(_gsum(abs2.(col .- mu)) / (n - 1)) / mu
            keep[i], constant[i] = cv > 0.0001, cv <= 0.0001
        else
            constant[i] = true
        end
    end
    _gsa_rmse_tables(r, "RMSE", obs, obs_tex, rmse_MC, rmse_txt, ixx, nfilt, keep, constant, kind, pfilt)
    _gsa_rmse_tables(r, "R2", obs, obs_tex, r2_MC, r2_txt, ixx, nfilt, keep, nothing, kind, pfilt)
    obs = obs[keep]
    label = label[keep]
    # PP, PPV, ixx keep the columns of all the variables while vvarvecm is shortened: Dynare then pairs them by position
    nv = min(nv, length(obs))
    SP = PP[:, 1:nv] .< alpha
    nsp = vec(sum(SP; dims=2))
    several = findall(>(1), nsp)
    for (text, k) in (("These parameters do not affect significantly the fit of ANY observed series:", findall(==(0), nsp)),
                      ("These parameters affect ONE single observed series:", findall(==(1), nsp)),
                      ("These parameters affect MORE THAN ONE observed series: trade off exists!", several))
        println("\n$text")
        println(join(r.plain[k], "\n"))
    end
    _gsa_fig(r) || return nothing
    colors = _gsa_jet(nv)
    names = r.tex ? r.tex_names : r.plain
    o = Dict{String,Any}("pvalue_ks" => alpha, "pvalue_corr" => pvalue, "alpha2" => 0, "names" => r.plain,
                         "tex" => r.tex ? r.tex_names : nothing, "folder" => r.out)
    for (i, v) in enumerate(obs)
        _gsa_mcf(r, x, good[i], bad[i], merge(o, Dict{String,Any}("name" => "rmse_$(kind)_$(v)_map", "figtitle" => "RMSE $lead Map: $v",
                 "beha" => "better fit of $v", "nobeha" => "worse fit of $v", "beha_tex" => "better fit of $(label[i])",
                 "nobeha_tex" => "worse fit of $(label[i])", "title" => "the fit of $v")))
    end
    tradeoff = "RMSE $lead Tradeoffs:"
    function panels(which, shown, title, stem, tex_title, tex_label)
        for fno in 1:ceil(Int, length(which) / 5)
            f = _GsaFigure(title(fno), 2, 3)
            for (n, j) in enumerate(which[5fno-4:min(5fno, length(which))])
                c = _gpanel!(f, n, names[j])
                _gsa_cumplot!(c, x[:, j], _GSA_BLACK)
                for i in 1:nv
                    shown(i, j) && _gsa_cumplot!(c, x[good[i], j], colors[i])
                end
                xparam1 === nothing || push!(c, Curve([xparam1[j], xparam1[j]], [0.0, 1.0]; color="#d9d9d9"))
            end
            _gsa_saveas(r, "$(base)_$(stem)_$fno", f; legend=vcat(("base", _GSA_BLACK), [(obs[i], colors[i]) for i in 1:nv]))
            _gsa_tex_loader(r, "$(base)_$(stem)_$fno", "filt_mc_.m", 1, tex_title(fno), "$tex_label:$fno")
        end
    end
    for (iy, v) in enumerate(obs)
        ipar = findall(j -> any(<(alpha), view(PPV, iy, :, j)), 1:npar)
        if size(PPV, 1) == 1
            # squeeze(PPV(iy,:,:)) is a column here, so Dynare's any() gives one value and find() gives 1
            first_ = isempty(ipar) ? Int[] : [1]
            first_ != ipar && dynare_bug("gsa-single-series-first-parameter", r.replicate) && (ipar = first_)
        end
        panels(ipar, (i, j) -> PPV[iy, i, j] < alpha || i == iy, fno -> "$tradeoff observed variable $v", v,
               fno -> "$tradeoff observed variable $(label[iy])", "rmse_$(kind)_$v")
    end
    panels(several, (i, j) -> SP[j, i], fno -> "$tradeoff estimated params and shocks $fno", "params",
           fno -> "$tradeoff estimated params and shocks $fno", "rmse_$(kind)_params")
    nothing
end

# ---------------------------------------------------------------------------------------------- the GLUE file
"The last block of run.m (`options_gsa.glue`, only from MATLAB lines): `<fname>_glue_<kind>.mat`."
function _gsa_glue(r::GsaRun)
    og, m = r.og, r.m
    kind = og["ppost"] != 0 ? "post" : og["pprior"] != 0 ? "prior" : "mc"
    d = _gsa_load(r, joinpath(r.out, "$(r.name)_$kind.mat"))
    if !haskey(d, "x")
        println("No RMSE analysis is available for current options")
        println("No GLUE file prepared")
        return
    end
    haskey(d, "rmse_MC") || _gsa_stop("'rmse_MC' undefined")
    x, rmse = _garr(d["x"]), _garr(d["rmse_MC"])
    obs = m.varobs
    folder = og["ppost"] != 0 ? joinpath(_gsa_root(r), "metropolis") : r.out
    dr = m.endo_names[r.order_var]
    entry(v, k) = MatStruct("data" => Float64(k), "time" => folder, "name" => v, "ini" => "yes")
    Out = vcat([entry(v, findfirst(==(v), dr)) for v in obs], [entry(v, k) for (k, v) in enumerate(dr) if !(v in obs)])
    Lik = [MatStruct("name" => "rmse_$v", "ini" => "yes", "isam" => 1.0, "data" => _grow(rmse[:, j])) for (j, v) in enumerate(obs)]
    og["ppost"] != 0 || push!(Lik, MatStruct("name" => "logpo", "ini" => "yes", "isam" => 1.0, "data" => -_garr(d["logpo2"])))
    data = r.est.data
    _gsa_save(r, joinpath(r.out, "$(r.name)_glue_$kind.mat"), Pair{String,Any}[
        "Out" => MatStruct(Out), "Sam" => MatStruct("name" => _gsa_names_cell(r.est.names), "dim" => [Float64(size(x, 1)) Float64(size(x, 2)) 0.0], "data" => x),
        "Lik" => MatStruct(Lik),
        "Obs" => MatStruct("data" => permutedims(data), "time" => _grow(1:size(data, 1)), "num" => Float64(size(data, 1)),
                           "name" => permutedims(_gsa_names_cell(obs))),
        "Rem" => MatStruct("id" => "Original", "ind" => _grow(1:size(x, 1))),
        "Info" => MatStruct("dynare" => r.name, "order_var" => _gcol(r.order_var), "TypeofSample" => kind),
        "Exo" => MatStruct([MatStruct("name" => v) for v in m.exo_names])])
    nothing
end
