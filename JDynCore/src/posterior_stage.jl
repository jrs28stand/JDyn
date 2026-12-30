# The posterior stage of `estimation` (dynare_estimation_1.m, after the Metropolis-Hastings run): MCMC convergence diagnostics,
# posterior IRFs (`bayesian_irf`), posterior theoretical moments (`moments_varendo`) and the posterior distributions of smoothed
# / filtered variables and forecasts (`prior_posterior_statistics`), in Dynare's order. Hooks are called from results_estimation.jl.

"Convergence diagnostics of the chains into `oo_.convergence` (Dynare: `mcmc_diagnostics.m`, skipped by `nodiagnostic`), and returned."
function _posterior_diagnostics!(ws, est::Estimation, mc::MCMCResult)
    cd = mcmc_diagnostics(est, mc)
    store_convergence!(ws.oo_, cd)
    # mcmc_diagnostics.m: record.InefficiencyFactorsPerBlock of the last history file (before the 2000-draws test)
    try
        mh_store_inefficiency!(est.model, cd.inefficiency_factors)
    catch e
        @warn "estimation: the inefficiency factors could not be stored in the history file" exception = e
    end
    cd
end

"""
Posterior computations that follow the sampler: `bayesian_irf`, `moments_varendo`, then smoother / `filtered_vars` /
`filter_step_ahead` / `forecast` over the same kind of sub-draws. Each of them draws its own sub-sample from the model's stream, as
Dynare's separate calls do. `sub_draws = 0` skips them all.
"""
function _posterior_stage!(ws, m::Model, est::Estimation, mc::MCMCResult, vl)
    o = est.options
    oo = ws.oo_
    sd = get(o, "sub_draws", nothing)
    if sd !== nothing && !(sd isa AbstractVector) && Int(sd) == 0
        @info "estimation: sub_draws was set to 0. Skipping posterior computations."
        return
    end
    flag(k) = _est_flag(get(o, k, false))
    fsa = Int[Int(x) for x in _fsa(ws)]
    smo, fv = _optb(ws, "smoother", false), _optb(ws, "filtered_vars", false)
    wants_stats = smo || fv || !isempty(fsa)          # (smoother options are not part of the Estimation object)
    nf = Int(get(o, "forecast", 0))
    nf > 0 && _optb(ws, "filter_covariance", false) && (wants_stats = true)         # the smoother runs for the forecasts and stores the covariances
    # PosteriorIRF.m, compute_moments_varendo.m and the posterior smoothers all take the list of dynare_estimation.m (options_.varlist):
    # check_list_of_variables, i.e. every original endogenous variable (bayesian_irf, moments_varendo, ...) when no list is given
    # (with dsge_var and bayesian_irf always the observed variables)
    vls = _check_list_of_variables(ws, est, String.(collect(vl)))
    if flag("bayesian_irf")
        ir = posterior_irf(est, mc; var_list=vls, replic=_opti(ws, "replic", 50), girf_drop=_opti(ws, "drop", 100))
        store_posterior_irf!(oo, ir)
        Base.invokelatest(_gsa_store_param_irf, ws, ir.params)      # read by sensitivity(ppost = 1)
        _fig_est!(ws, :birf, est; ir=ir)            # src/plots_hooks.jl
        dsge_var_active(est) && store_posterior_irf!(oo, posterior_irf_dsgevar(est, ir.params; var_list=vls, rng=dynare_rng(m)); field="bvardsge")
    end
    nl = get(o, "nl", nothing)
    if flag("moments_varendo") && nl !== nothing && !nl.model_pruning
        # compute_moments_varendo.m: order > 1 without pruning
        println("Estimation::compute_moments_varendo: I'm computing endogenous moments (this may take a while)... ")
        println("Estimation::compute_moments_varendo: theoretical moments at order>1 require pruning. Skipping computations.")
    elseif flag("moments_varendo")
        # posterior_analysis.m: select_posterior_draws saves the sub-sample (and its decision rules) in <fname>_posterior_draws<k>.mat, then the moments
        # are computed from those draws
        # (get_posterior_subsample.m always picks the sub-sample at random: the "first B pooled draws" rule is prior_posterior_statistics.m's)
        P = flag("load_mh_file") && Int(o["mh_replic"]) == 0 && !(sampling_method(est) in SMC_METHODS) ? _reloaded_posterior_draws(ws, est, mc) : nothing
        if P === nothing
            P = Matrix{Float64}(posterior_subsample(mc, number_of_subdraws(mc, est; drop=mc.drop); drop=mc.drop, rng=dynare_rng(m), file_draws=_max_nruns(o, est.n))[1])
            ws.state[:draw_rules] = nothing
            haskey(mc.info, :issmc) ? write_posterior_draws!(ws, est, P; store_rules=nl === nothing, dir=output_folder(m, mc.info[:method] == DIME ? "dime" : mc.info[:method])) :
                                      write_posterior_draws!(ws, est, P; store_rules=nl === nothing)
        end
        nl === nothing || println("Estimation::compute_moments_varendo: (conditional) variance decomposition only available at order=1. Skipping computations")
        store_moments!(oo, posterior_theoretical_moments(est, mc; params=P, var_list=vls, stored_rules=get(ws.state, :draw_rules, nothing)))
    end
    if wants_stats || nf > 0
        sk = _smoother_kwargs(ws; full=false)
        for k in (:filtered_vars, :filter_covariance, :smoothed_state_uncertainty, :filter_step_ahead, :occbin)
            delete!(sk, k)
        end
        P, lpd = posterior_draws(est, mc; sub_draws=nothing, drop=mc.drop, rng=dynare_rng(m))
        if wants_stats
            Base.invokelatest(_gsa_store_posterior_files, ws, est, Matrix{Float64}(P), lpd)     # read by sensitivity(ppost = 1)
            pss = posterior_smoother_statistics(est; params=P, var_list=isempty(vls) ? nothing : vls, smoother=smo, filtered_vars=fv, filter_step_ahead=fsa,
                                                filter_covariance=_optb(ws, "filter_covariance", false), smoothed_state_uncertainty=_optb(ws, "smoothed_state_uncertainty", false), sk...)
            store_smoother_statistics!(oo, pss)
            ws.state[:smooth_prefilter] = Int(o["prefilter"]) == 1       # read by smoother2histval
            _fig_est!(ws, :series, est; stats=pss)  # src/plots_hooks.jl
        end
        if nf > 0
            pf = posterior_forecast(est; params=P, horizon=nf, var_list=isempty(vls) ? nothing : vls, sk...)
            store_posterior_forecast!(oo, pf)
            _sd_note_path!(ws, "MeanForecast"; mean=pf.mean_path, added=pf.added)
        end
    end
    nothing
end
