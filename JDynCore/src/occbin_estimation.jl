# Estimation and smoothing of OccBin models (port of pydyn/occbin_estimation.py, after the OccBin branches of Dynare 7.2's
# matlab/estimation/{dsge_likelihood, dynare_estimation_init, initial_estimation_checks, dynare_estimation_1}.m,
# matlab/+occbin/{IVF_posterior, DSGE_smoother}.m and matlab/kalman/evaluate_smoother.m; Dynare Team, GPL-3.0-or-later).
#
# Dynare sets options_.occbin.likelihood.status and smoother.status for every model with an occbin_constraints block, so:
#   * `Estimation` of such a model uses the piecewise Kalman filter (PKF), or the inversion filter (IVF) when
#     `occbin_setup(likelihood_inversion_filter)` (or `occbin=Dict("likelihood_inversion_filter" => true)`) asks for it;
#     everything built on `_dsge_likelihood` (posterior_mode, hessian, laplace, sample_posterior, estimate) follows;
#   * `smooth` (calib_smoother, estimation(smoother)) runs the OccBin smoother (occbin.DSGE_smoother) or the inversion
#     filter (`smoother_inversion_filter`); the linear smoother is kept in `res.occbin.linear_*`.

const _FIS_BURNIN = "the filter_initial_state block and obc_enkf_burnin / obc_pf_burnin exclude each other: the periods with the bound before the sample would move the members away from " *
    "the state that the block sets. Leave one of them out."
"Whether the .mod file has a filter_initial_state block."
_has_initial_state_block(m::Model) = get!(() -> !isempty(_statements_of(m, "filter_initial_state")), m.cache, :has_filter_initial_state)::Bool

"Options of the estimation statement and Dynare checks for an OccBin model (called by the Estimation constructor)."
function _setup_occbin!(est::Estimation, overrides; obc=NamedTuple(), sim=Dict{String,Any}())
    m = est.model
    if isempty(m.occbin_constraints)
        overrides === nothing || throw(EstimationError("occbin options were given but the model has no occbin_constraints block"))
        (any(!isnothing, values(obc)) || !isempty(sim)) && throw(EstimationError("obc_* options were given but the model has no occbin_constraints block"))
        return est
    end
    o = est.options
    overrides, live_obc = _split_obc_overrides(overrides)          # obc_method, obc_horizon, obc_selection in `occbin=Dict(...)` (src/obc_filter.jl)
    oc = occbin_filter_options(m, overrides; what="OccBin estimation")
    oc["filter.periodic_solution_state"] == "last_update" && _pkf_replicate(est) && throw(EstimationError(_LAST_UPDATE_REPLICATE))
    st = _obc_est_settings(m, live_obc; obc..., sim_filter=_sim_filter_selected(m, live_obc, sim))
    filt, st.sim = _sim_est_settings(m, live_obc, sim, st)          # obc_filter and its options (src/obc_sim_estimation.jl)
    if filt != :default
        oc["likelihood.inversion_filter"] = filt == :inversion
    end
    if st.sim !== nothing
        Bool(oc["smoother.inversion_filter"]) &&
            throw(EstimationError("smoother_inversion_filter is not available with obc_filter='$(filt)' (the smoother of obc_filter='enkf' is the ensemble smoother)"))
        o["lik_init"] == 1 || throw(EstimationError("obc_filter='$filt' starts from the unconditional distribution (lik_init = 1)"))
        isempty(est.groups.i) || throw(EstimationError("estimated initial states are not available with obc_filter='$filt'"))
    end
    ivf = Bool(oc["likelihood.inversion_filter"])
    _refuse_or_drop_bound!(est, oc, st, ivf)
    if !Bool(oc["likelihood.status"])
        # options_.occbin.likelihood.status = false: dsge_likelihood.m evaluates the linear likelihood (lik_init = 3 too); the smoother stays OccBin's unless
        # smoother.status is false as well. initial_estimation_checks.m looks at both
        st.sim === nothing || throw(EstimationError("options_.occbin.likelihood.status = false (the linear likelihood) and obc_filter='$(st.sim.filter)' exclude each other"))
        if Bool(oc["smoother.status"])
            o["loglinear"] && throw(EstimationError("loglinear is not available with OccBin (the piecewise-linear solution is in levels)"))
            o["prefilter"] != 0 && throw(EstimationError("initial_estimation_checks: OccBin is incompatible with the prefilter option due to the sample " *
                                                         "mean generally not corresponding to the steady state with an occasionally binding constraint."))
            (!ivf && o["kalman_algo"] in (2, 4)) &&
                throw(EstimationError("initial_estimation_checks: OccBin is incompatible with the selected univariate Kalman filter."))
            Bool(oc["smoother.inversion_filter"]) && (oc["likelihood.IVF_shock_observable_mapping"] = _ivf_mapping(est, oc))
        end
        o["occbin"], o["obc"] = oc, st
        return est
    end
    if _ppf_requested(oc)                                         # Dynare's particle filter (src/occbin_ppf.jl)
        st.sim === nothing || throw(EstimationError("options_.occbin.filter.particle.status (Dynare's particle filter) and obc_filter='$(st.sim.filter)' (JDyn's own) exclude each other"))
        if ivf
            warn_once(m, "options_.occbin.filter.particle: Dynare's OccBin particle filter has no effect with the inversion filter")
        else
            Bool(oc["filter.particle.ensemble_kalman_filter"]) && throw(EstimationError(_PPF_ENKF))
            (Bool(oc["filter.particle.diagnostics.status"]) || Bool(oc["filter.particle.empirical_data_density.status"])) &&
                warn_once(m, "options_.occbin.filter.particle: Dynare 7.2 computes the densities and statistics of the diagnostics and throws them away; what remains are the QQ plots " *
                             "(diagnostics.nograph = false). JDyn keeps what the filter did in each period in occbin_filter(est, theta).particles")
        end
    end
    st.sim !== nothing && _has_initial_state_block(m) && (st.sim.filter == :enkf ? st.sim.enkf.burnin : st.sim.pf.burnin) > 0 && throw(EstimationError(_FIS_BURNIN))
    o["loglinear"] && throw(EstimationError("loglinear is not available with OccBin (the piecewise-linear solution is in levels)"))
    o["lik_init"] == 3 && throw(EstimationError("the diffuse filter (lik_init=3, diffuse_filter, kalman_algo 3/4) is not implemented with OccBin"))
    # initial_estimation_checks.m
    o["prefilter"] != 0 && throw(EstimationError("initial_estimation_checks: OccBin is incompatible with the prefilter option due to the sample " *
                                                 "mean generally not corresponding to the steady state with an occasionally binding constraint."))
    (!ivf && o["kalman_algo"] in (2, 4)) &&
        throw(EstimationError("initial_estimation_checks: OccBin is incompatible with the selected univariate Kalman filter."))
    if ivf || Bool(oc["smoother.inversion_filter"])
        oc["likelihood.IVF_shock_observable_mapping"] = _ivf_mapping(est, oc)
        (any(!=(0), est.H0) || !isempty(est.groups.vn) || !isempty(est.groups.cn)) &&
            throw(EstimationError("IVF-filter: Measurement errors are not allowed with the inversion filter."))
    end
    o["occbin"] = oc
    _periodic_advisory(oc)
    o["obc"] = st
    o["obc"].method == :news && !ivf && st.sim === nothing && throw(EstimationError(_PKF_NEWS_MSG))
    o["obc"].formulation == :lcp && _check_lcp_model(m)                # an error unless every constraint is one complementary pair
    est
end

"""
`conditional_likelihood` and `dsge_var` have no likelihood with an occasionally binding constraint. Dynare 7.2 computes theirs for the model without the constraint (with the inversion
filter it ignores conditional_likelihood instead) and says nothing. JDyn stops, unless the file asks for the linear likelihood itself (`options_.occbin.likelihood.status = false`).
"""
function _refuse_or_drop_bound!(est::Estimation, oc, st, ivf::Bool)
    key = dsge_var_active(est) ? "dsge_var" : est.options["conditional_likelihood"] ? "conditional_likelihood" : return
    st.sim === nothing || throw(EstimationError("$key is not available with obc_filter='$(st.sim.filter)' (Dynare 7.2 computes it for the linear model, without the constraint). Remove $key"))
    Bool(oc["likelihood.status"]) || return
    replicate = _model_replicate_bugs(est.model)
    same = key == "dsge_var" ? dynare_bug("occbin-dsge-var-drops-bound", replicate) : dynare_bug("occbin-conditional-likelihood-drops-bound", replicate)
    same || throw(EstimationError("$key cannot be combined with occbin_constraints: " *
        (key != "dsge_var" && ivf ? "Dynare 7.2 ignores it with the inversion filter" : "its likelihood is that of the model without the constraint") *
        ", so the two cannot both be honoured. Remove $key to estimate with the constraint; for the likelihood without it, remove the occbin_constraints block or set " *
        "options_.occbin.likelihood.status = false"))
    # dynare_estimation_1.m: dsge_var_likelihood whatever else is set; the inversion filter comes before conditional_likelihood
    (key == "dsge_var" || !ivf) && (oc["likelihood.status"] = false)
    nothing
end

"The shocks of an IVF_shock_observable_mapping (indices or names)."
_ivf_indices(m::Model, mp) = Int[x isa AbstractString ? _exo_index(m, x) : Int(x) for x in (mp isa Cell ? mp.items : mp isa AbstractArray ? vec(mp) : [mp])]

"IVF_shock_observable_mapping (dynare_estimation_init.m): by default the shocks with a non-zero calibrated variance."
function _ivf_mapping(est::Estimation, oc)
    mp = oc["likelihood.IVF_shock_observable_mapping"]
    (mp isa AbstractArray && isempty(mp)) && (mp = nothing)
    _ivf_shocks(est.model, diag(est.Sigma_e0) .!= 0, mp === nothing ? nothing : _ivf_indices(est.model, mp), est.varobs, EstimationError)
end

"""
The inversion filter's shocks: `mapping`, or else every shock with a variance. The method needs exactly one shock with a variance for each observed variable, in both
settings of `replicate_dynare_bugs` (Jacob, 25 December 2026; Dynare only prints a message and stops later with an unclear error): `err` otherwise.
"""
function _ivf_shocks(m::Model, has_variance::AbstractVector{Bool}, mapping, observed::AbstractVector{<:AbstractString}, err::Type)
    have = findall(has_variance)
    nobs = length(observed)
    count_(k, what) = "$k $what" * (k == 1 ? "" : "s")
    listed(ii) = isempty(ii) ? "none" : join(m.exo_names[ii], ", ")
    if mapping !== nothing && !all(in(1:length(m.exo_names)), mapping)
        throw(err("IVF_shock_observable_mapping: the numbers must be between 1 and $(length(m.exo_names)) (the exogenous variables)"))
    end
    head = "IVF-filter: the inversion filter needs exactly as many shocks with a non-zero variance as there are observed variables. Here: " *
           "$(count_(length(have), "shock")) with a variance ($(listed(have))) and $(count_(nobs, "observed variable")) ($(join(observed, ", ")))"
    if length(have) > nobs
        extra = mapping === nothing ? Int[] : setdiff(have, mapping)
        k = length(have) - nobs
        which = isempty(extra) ? "; $k of these shocks $(k == 1 ? "is" : "are") in excess" : "; IVF_shock_observable_mapping leaves out $(listed(extra))"
        throw(err("$head$which. Observe another variable, or set the variance of the extra shock to zero."))
    end
    length(have) < nobs && throw(err("$head. Observe fewer variables, or give another shock a variance."))
    mapping === nothing && return have
    zero_ = setdiff(mapping, have)
    isempty(zero_) || throw(err("IVF-filter: an observable is mapped to a zero variance shock ($(listed(zero_)))."))
    sort(mapping) == have || throw(err("$head; IVF_shock_observable_mapping must name each of these shocks once, one for each observed variable."))
    Vector{Int}(mapping)
end

function _ivf_mapped_shocks(m::Model, oc, Sigma_e, observed)
    mp = get(oc, "likelihood.IVF_shock_observable_mapping", nothing)
    (mp isa AbstractArray && isempty(mp)) && (mp = nothing)
    _ivf_shocks(m, diag(Sigma_e) .!= 0, mp === nothing ? nothing : _ivf_indices(m, mp), observed, SmootherError)
end

"`likelihood_periodic_solution` (off by default, as in Dynare) does two things a user should know about; said once."
function _periodic_advisory(oc)
    oc["likelihood.periodic_solution"] === true && oc["likelihood.inversion_filter"] !== true || return
    @warn "likelihood_periodic_solution = true: where the search for the regimes does not converge, the filter goes on, as Dynare's does, with regimes that violate the " *
          "constraint. The likelihood of such a parameter vector is finite but can be hundreds or thousands of log points too low, next to vectors with ordinary values. " *
          "Without the option such a vector is rejected. See docs/OBC_ESTIMATION.md." _id = :occbin_periodic_solution maxlog = 1
end

# ====================================================================== periodic solutions of the piecewise Kalman filter (pkf-cycle-two-states)
_pkf_replicate(est::Estimation) = _est_flag(get(est.options, "replicate_dynare_bugs", false)) || _model_replicate_bugs(est.model)
_periodic_first_date(est::Estimation) = get(est.options, "first_date", nothing)

"The vector at which the chains' report looks for the mode: `mode` (a ModeResult or a vector), else the starting values."
_chain_mode(est::Estimation, mode) = mode === nothing ? est.x0 : mode isa AbstractVector ? mode : mode.x

"After one run of the piecewise Kalman filter at `theta`: count it and, the first time a search cycled, warn."
function _count_periodic!(est::Estimation, res::PKFResult, theta::Vector{Float64}, ppf::Bool)
    (res.error_code == 0 && res.rejected_at == 0 && isfinite(res.LIK)) || return res
    cycled = !isempty(res.periodic_periods)
    if !ppf                                        # the reports of the mode search and of the chains are those of the plain filter
        c = est.periodic_counts
        Threads.atomic_add!(c.evaluated, 1)
        cycled && Threads.atomic_add!(c.cycled, 1)
    end
    cycled && periodic_solution_warning(est.model, res.periodic_periods, _periodic_first_date(est), occbin_options(est); ppf=ppf,
                                        final=theta == est.periodic_final, replicate=_pkf_replicate(est))
    res
end

"Run `f` (a mode search or chains): count the evaluations with a periodic solution and report at the end; the mode is `mode_of(result)`."
function _periodic_reporting(f, est::Estimation, what::String, replicate::Bool, mode_of)
    c = est.periodic_counts
    (occbin_options(est) === nothing || c.busy) && return f()
    before = (c.evaluated[], c.cycled[])
    c.busy = true
    try
        out = f()
        _report_periodic(est, what, c.evaluated[] - before[1], c.cycled[] - before[2], mode_of(out), replicate)
        return out
    finally
        c.busy = false
    end
end

"""
Set `est.periodic_report` and warn how many of the vectors evaluated in `what` had a regime search that cycled, and whether the mode `x` has one and
where. Nothing under `replicate_dynare_bugs`, without the piecewise Kalman filter, or where the first warning is already about the result.
"""
function _report_periodic(est::Estimation, what::String, evaluated::Int, cycled::Int, x, replicate::Bool)
    (evaluated == 0 || est.periodic_final !== nothing || replicate || _pkf_replicate(est)) && return nothing
    periods = nothing
    if x !== nothing
        try
            r = occbin_filter(est, x)
            r isa PKFResult && r.error_code == 0 && (periods = r.periodic_periods)
        catch e
            e isa Union{SteadyStateError,BlanchardKahnError,EstimationError,OccbinError,DomainError,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException} || rethrow()
        end
    end
    est.periodic_report = (what=what, evaluated=evaluated, cycled=cycled, mode_periods=periods)
    cycled == 0 && (periods === nothing || isempty(periods)) && return nothing
    at_mode = periods === nothing ? "" : isempty(periods) ? " The mode itself has none." :
        " The mode itself has one, in period(s) $(period_names(periods, _data_date(_periodic_first_date(est)))): see docs/OCCBIN_ESTIMATION.md (pkf-cycle-two-states)."
    @warn "piecewise Kalman filter, $what: the regime search cycled (a periodic solution) at $cycled of $evaluated evaluated parameter vectors.$at_mode" _id = :pkf_periodic_report _group = :periodic_solution
    nothing
end

"OccBin options of an estimation (nothing for a model without occbin_constraints)."
occbin_options(est::Estimation) = get(est.options, "occbin", nothing)
"The same where they concern the likelihood: nothing also with options_.occbin.likelihood.status = false."
_occ_likelihood_options(est::Estimation) = (oc = occbin_options(est); oc === nothing || !Bool(oc["likelihood.status"]) ? nothing : oc)

"""
    occbin_at(est, theta) -> Occbin

The piecewise-linear model at `theta` (steady state and reference-regime rules at the estimated parameters).
"""
occbin_at(est::Estimation, theta::AbstractVector) = Occbin(est.model; params=model_params(est, theta), qz_criterium=est.options["qz_criterium"])

"PKF state space at `theta`: `_PKFContext` on the filter states (`est.restrict`, Dynare's restrict_var_list)."
function _pkf_context(est::Estimation, ob::Occbin, Q, Hm)
    oc = occbin_options(est)
    r, mf = est.restrict, est.mf
    if !Bool(oc["likelihood.restrict_state_space"])
        # dsge_likelihood.m: dr.restrict_var_list = bayestopt_.smoother_var_list while the model is solved, bayestopt_.mf = smoother_var_list(smoother_mf):
        # the filter runs on all endogenous variables (the smoother's variable list is all of them unless selected_variables_only is set)
        _flag(get(est.options, "selected_variables_only", false)) &&
            throw(EstimationError("OccBin likelihood.restrict_state_space = false with selected_variables_only is not implemented"))
        r = dr_ordering(est.model.lead_lag_incidence)[1]
        inv = invperm(r)
        mf = Int[inv[o] for o in est.obs_decl]
    end
    mm = length(r)
    Z = zeros(length(est.varobs), mm)
    for (i, k) in enumerate(mf)
        Z[i, k] = 1.0
    end
    ctx = _PKFContext(ob, r, Z, Hm, Q, oc; kalman_tol=est.options["kalman_tol"],
                      rescale=est.options["rescale_prediction_error_covariance"])
    _set_Qvec!(ctx, _occbin_Qvec(est, Q))
end

"heteroskedastic_filter: the covariance matrices of the shocks by period for the covariance matrix `Q` (get_Qvec_heteroskedastic_filter.m), else nothing."
function _occbin_Qvec(est::Estimation, Q)
    o = est.options
    _est_flag(get(o, "heteroskedastic_filter", false)) || return nothing
    heteroskedastic_qvec(Q, heteroskedastic_arrays(est.model, est.nobs, _first_period(o); first_date=get(o, "first_date", nothing))...)
end

"The same for the inversion filter: `nothing` too where it changes no density, and with `replicate_dynare_bugs` (`heteroskedastic_densities`)."
function _ivf_variances(est::Estimation, Q, err)
    Qv = _occbin_Qvec(est, Q)
    Qv === nothing && return nothing
    names, rep = est.model.exo_names, _pkf_replicate(est)
    i = findfirst(i -> !(i in err) && any(>(0), view(Qv, i, i, 1:est.nobs)), axes(Q, 1))
    i === nothing || rep || throw(EstimationError("IVF-filter: heteroskedastic_shocks gives $(names[i]) a variance in some periods, but the shock has none in the shocks block, so that the " *
        "inversion filter does not use it. It needs the same shocks in every period, one for each observed series: use the piecewise Kalman filter"))
    observed = falses(est.nobs, size(Q, 1))
    observed[:, err] = .!isnan.(est.data)
    heteroskedastic_densities(Q, Qv, rep, names, Int(est.options["presample"]), observed)
end

"""
Initial prediction and covariance of the PKF (dsge_likelihood.m, lik_init 1, 2, 4 and 5). `fixed`: becomes true where the covariance matrix is the fixed point of the filter
(lik_init = 4), that is the one of the prediction for period 1 (`_pkf_fixed_start`).
"""
function _pkf_initial_state(est::Estimation, ctx::_PKFContext; lik_init::Integer=est.options["lik_init"], fixed=Ref(false))
    o, oc = est.options, ctx.o
    lyap(T, R, Q) = lyapunov_symm(T, R * Q * R'; qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])[1]
    P = if lik_init == 1
        lyap(ctx.T0, ctx.R0, ctx.Q)
    elseif lik_init == 4
        try
            Pf = _kalman_steady_state(ctx.T0, ctx.R0, ctx.Q, ctx.obs, ctx.H)
            fixed[] = true
            Pf
        catch e
            e isa InterruptException && rethrow()
            println(e isa ErrorException ? e.msg : sprint(showerror, e))
            println("dsge_likelihood:: I am not able to solve the Riccati equation, so I switch to lik_init=1!")
            lyap(ctx.T0, ctx.R0, ctx.Q)
        end
    elseif lik_init == 5
        _lik_init5_pstar(ctx.T0, ctx.R0, ctx.Q, o["Harvey_scale_factor"], lyap; replicate_dynare_bugs=_pkf_replicate(est))
    else
        Ph = o["Harvey_scale_factor"] * Matrix{Float64}(I, ctx.mm, ctx.mm)
        (Int(oc["likelihood.first_period_occbin_update"]) != 1 && o["Harvey_scale_factor"] == 0) &&
            (Ph = ctx.T0 * Ph * ctx.T0' + ctx.R0 * ctx.Q * ctx.R0')
        Ph
    end
    zeros(ctx.mm), P
end

"""
The state of period 0 that a filter_initial_state block sets, in deviations from the steady state `ys` in declaration order; `nothing` without a block, or where it sets the
steady state. `inversion`: for the inversion filter, where Dynare ignores the block (IVF_core.m starts at the steady state; `initial-state-block-ignored`).
"""
function _occbin_initial_state(m::Model, ys, params; inversion::Bool=false, replicate::Bool=false)
    _has_initial_state_block(m) || return nothing
    a = _fis_state(m, dr_ordering(m.lead_lag_incidence)[2], ys, params, false)
    (a === nothing || all(iszero, a)) && return nothing
    inversion && dynare_bug("initial-state-block-ignored", replicate) ? nothing : a
end

"""
The start of the piecewise Kalman filter from the state `a0` of period 0 (filter states, deviations): `(a, P, start)`. `a`, `P`: the prediction for period 1 as the filter's
linear periods take it, `P` given for the state without an initial state (`_pkf_initial_state`); `start`: the mean and covariance matrix of the state of period 0, from which
the update of OccBin makes that prediction itself when it starts in period 1 (first_period_occbin_update = 1), or `nothing` where they are `a` and `P`.

dsge_likelihood.m hands over one vector for both. With lik_init = 1 it is the prediction, so that the update moves the state forward twice; with lik_init = 2 it is the state of
period 0, which use_updated_regime = 0 then takes for the prediction, with its covariance matrix (`occbin-initial-state-moved-twice`, also at the steady state).
"""
function _pkf_start(ctx::_PKFContext, a0::Vector{Float64}, P::Matrix{Float64}, lik_init::Integer, harvey::Real, replicate::Bool)
    T, R = ctx.T0, ctx.R0
    next(x) = octave_exact() ? vec(omtimes(T, x)) : T * x
    a = next(a0)
    updates = Int(ctx.o["likelihood.first_period_occbin_update"]) == 1
    (updates && (any(!iszero, a0 .- a) || (lik_init == 2 && harvey == 0))) || return a, P, nothing
    if lik_init != 2
        any(!iszero, next(a0 .- a)) && dynare_bug("occbin-initial-state-moved-twice", replicate) && return a, P, nothing
        return a, P, (a0, P)
    end
    # (the linear terms of the likelihood are only used without the updated regimes)
    Bool(ctx.o["likelihood.use_updated_regime"]) && return a0, P, nothing
    dynare_bug("occbin-initial-state-moved-twice", replicate) && return a0, P, nothing
    a, harvey == 0 ? T * P * T' + R * ctx.Q * R' : P, (a0, P)
end

"""
lik_init = 4: `P` is the fixed point of the Kalman filter, the covariance matrix of the prediction for period 1. The update of OccBin makes that prediction itself when it starts in
period 1; dsge_likelihood.m hands it `P` as the covariance matrix of period 0, so that it predicts twice (`occbin-lik-init-4-predicted-twice`). The state of period 0 has the updated
covariance matrix, from which the prediction is `P` again; also right when the bound binds in period 1. The smoother (`occbin_smoother`) has the same correction. Returns `start` as `_pkf_start` does.
"""
function _pkf_fixed_start(ctx::_PKFContext, a::Vector{Float64}, P::Matrix{Float64}, start, replicate::Bool)
    Int(ctx.o["likelihood.first_period_occbin_update"]) == 1 || return start
    dynare_bug("occbin-lik-init-4-predicted-twice", replicate) && return start
    start === nothing ? a : start[1], _fixed_point_updated(ctx, P)
end
"The covariance matrix after the update with all series, from the fixed point `P` of the predictions."
function _fixed_point_updated(ctx::_PKFContext, P::Matrix{Float64})
    PZ = P * ctx.Z'
    U = P .- PZ * (cholesky(Symmetric(ctx.Z * PZ .+ ctx.H)) \ PZ')
    (U .+ U') ./ 2
end

"Observations minus the steady state (and trends) of the observed variables, (pp x T)."
function _occbin_observations(est::Estimation, ob::Occbin)
    trend = _trend(est, ob.params, est.nobs)
    trend === nothing ? permutedims(est.data) .- ob.ys[est.obs_decl] : permutedims(est.data) .- (ob.ys[est.obs_decl] .+ trend)
end

"""
    occbin_filter(est, theta) -> PKFResult or InversionFilterResult

Run the OccBin filter of the estimation at `theta` (no bounds or prior): the piecewise Kalman filter (`PKFResult`), or the
inversion filter (`InversionFilterResult`, with `LIK` and `lik` set) under `likelihood_inversion_filter`. Throws the solver's
errors (`SteadyStateError`, `BlanchardKahnError`).
"""
# Dynare's inversion filter solves each period with csolve, whose random search (when no progress is made) draws from the
# global stream; whether an evaluation succeeds then depends on how far that stream has advanced, not only on the
# parameters (a Dynare 7.2 defect: the same vector can give a likelihood on one call and code 304 on the next). Corrected
# by default: each evaluation draws from a fresh generator seeded with the model's seed (set_dynare_seed), so the
# likelihood is a function of the parameters. `replicate_dynare_bugs=true` draws from the shared stream, as Dynare does.
function _ivf_rng(m::Model)
    b = get(m.matlab_options, "replicate_dynare_bugs", get(m.options, "replicate_dynare_bugs", false))     # dynare(...; replicate_dynare_bugs=true) / options_.replicate_dynare_bugs
    dynare_bug("occbin-inversion-filter-rng", b === true || (b isa Real && b != 0)) && return dynare_rng(m)
    Random.Xoshiro(_streams(m).seed)
end

function occbin_filter(est::Estimation, theta::AbstractVector; rng=nothing, base_value=nothing, unconditional::Bool=false, endo_prior=nothing)
    oc = occbin_options(est)
    oc === nothing && throw(EstimationError("the model has no occbin_constraints block"))
    theta = Float64.(theta)
    if obc_settings(est).sim !== nothing            # obc_filter = enkf / particle: EnKFResult or ObcPFResult
        return try
            _sim_run(est, theta)
        catch e
            e isa _SimReject || rethrow()
            throw(EstimationError(e.msg))
        end
    end
    Q, Hm = covariances(est, theta)
    ob = occbin_at(est, theta)
    if Bool(oc["likelihood.inversion_filter"])
        Bool(oc["likelihood.restrict_state_space"]) ||
            warn_once(est.model, "options_.occbin.likelihood.restrict_state_space = false has no effect with the inversion filter")
        err = oc["likelihood.IVF_shock_observable_mapping"]
        st = obc_settings(est)
        st.last_failure = nothing
        rng === nothing && (rng = _ivf_rng(est.model))
        ivf = inversion_filter(ob, est.data, est.obs_decl, err, oc; rng=rng, solver=_obc_solver(est, ob),
                               init=_occbin_initial_state(est.model, ob.ys, ob.params; inversion=true, replicate=_pkf_replicate(est)))
        ivf.failure === nothing || (st.last_failure = ivf.failure)          # news solver: why the failing period failed (src/obc_filter.jl)
        if ivf.error_code == 0
            code, pen = inversion_filter_loglik!(ivf, est.data, est.obs_decl, Q, err; presample=est.options["presample"], Qvec=_ivf_variances(est, Q, err))
            if code != 0
                ivf.error_code, ivf.penalty = code, pen
            end
        end
        return ivf
    end
    obc_settings(est).method == :occbin || throw(EstimationError(_PKF_NEWS_MSG))
    ctx = _pkf_context(est, ob, Q, Hm)
    o = est.options
    # `unconditional` (draw_init_state_from_smoother.m: M_.endo_initial_state.status = false and options_.lik_init = 1 around the
    # rejection check of the unconditional likelihood)
    lik_init = unconditional ? 1 : Int(o["lik_init"])
    fixed = Ref(false)
    a, P = _pkf_initial_state(est, ctx; lik_init=lik_init, fixed=fixed)
    start = nothing
    if !isempty(est.groups.i) && !unconditional
        # estimate_initial_states_endogenous_prior (dsge_likelihood.m, lik_init = 2): set_Kalman_starting_values.m puts the estimated period-0
        # state in a (a_0_given_tm0); with first_period_occbin_update = 1 it is the PKF's first prediction, otherwise T*a
        Bool(oc["likelihood.restrict_state_space"]) ||
            throw(EstimationError("estimate_initial_states_endogenous_prior with OccBin likelihood.restrict_state_space = false is not supported: Dynare 7.2 " *
                                  "writes the initial states at the positions of the restricted state vector (bayestopt_.mf0) into the full one"))
        a_tm0 = zeros(ctx.mm)
        a_tm0[est.restrict_columns] = _init_state_deviation(est, theta, ob.ys)[est.state_var]
        endo_prior === nothing || (endo_prior[] = (a_tm0, ctx.T0, ctx.R0, ctx.Q))
        a, P, start = _pkf_start(ctx, a_tm0, P, lik_init, o["Harvey_scale_factor"], _pkf_replicate(est))
        if base_value !== nothing && endo_prior !== nothing
            # dsge_likelihood.m (likelihood_base_value with the option): the base value of the early rejection is that of the conditional likelihood
            lnendo, lninit = _init_state_endogenous_prior(est, a_tm0, ctx.T0, ctx.R0, ctx.Q, theta)
            endo_prior[] = (lnendo, lninit)
            base_value = base_value - lnendo + lninit
        end
    else
        fis = _occbin_initial_state(est.model, ob.ys, ob.params)
        if fis !== nothing
            Bool(oc["likelihood.restrict_state_space"]) || !_pkf_replicate(est) ||
                throw(EstimationError("filter_initial_state with OccBin likelihood.restrict_state_space = false and replicate_dynare_bugs: Dynare 7.2 writes the initial states at the " *
                                      "positions of the restricted state vector (bayestopt_.mf0) into the full one; its numbers are not ported. Leave replicate_dynare_bugs out"))
            a, P, start = _pkf_start(ctx, fis[ctx.r], P, lik_init, o["Harvey_scale_factor"], _pkf_replicate(est))
        elseif lik_init == 2 && o["Harvey_scale_factor"] == 0                 # the steady state is the known state
            a, P, start = _pkf_start(ctx, zeros(ctx.mm), P, lik_init, 0, _pkf_replicate(est))
        end
    end
    fixed[] && (start = _pkf_fixed_start(ctx, a, P, start, _pkf_replicate(est)))
    di = est.data_index === nothing ? nothing : est.data_index
    ppf = _ppf_requested(oc)
    kw = (data_index=di, presample=o["presample"], base_value=base_value, lik_init=lik_init, Harvey_scale_factor=Float64(o["Harvey_scale_factor"]),
          riccati_tol=Float64(o["riccati_tol"]), no_more_missing=est.no_more_missing, regimes_init=_init_regimes(oc, "likelihood", ob.k),
          start=start)
    Y = _occbin_observations(est, ob)
    res = ppf ? occbin_particle_filter(ctx, Y, a, P; kw..., replicate=_pkf_replicate(est)) : piecewise_kalman_filter(ctx, Y, a, P; kw...)
    _count_periodic!(est, res, theta, ppf)
end

"The end of a failure's message where a regime guess had exploding rules (`max_rule_size`), and a warning the first time that this rejects a vector."
function _explosion(est::Estimation, ob)
    ob isa Occbin && haskey(ob.extra, :explosion) || return ""
    text = _explosion_text(ob)
    warn_once(est.model, "a parameter vector is rejected because of the option max_rule_size: a regime guess has decision rules that explode. In an estimation this is one failed evaluation " *
                         "among many; JDyn says it once, and `last_info` of the estimation has the numbers. The setting is options_.occbin.likelihood.max_rule_size " *
                         "(docs/OCCBIN_ESTIMATION.md, 'Regime guesses whose decision rules explode')")
    "; " * text
end

"""
dsge_likelihood.m / IVF_posterior.m for an OccBin model, after the bounds and covariance checks; same outputs as `_dsge_likelihood`.
`base_value`: options_.likelihood_base_value (rejection_objective_function.m: the threshold minus the log prior), with which the PKF stops as
soon as an upper bound of the likelihood falls below it; `unconditional`: the likelihood without the estimated initial states (lik_init = 1).
"""
function _occbin_likelihood(est::Estimation, theta::AbstractVector, with_lik; base_value=nothing, unconditional::Bool=false)
    used = Ref{Any}(nothing)
    out = _occbin_likelihood_body(est, theta, with_lik, used; base_value=base_value, unconditional=unconditional)
    used[] isa Occbin && _fast_release!(used[])          # nobody reads the solver of a likelihood after it
    out
end
function _occbin_likelihood_body(est::Estimation, theta::AbstractVector, with_lik, used::Ref{Any}; base_value=nothing, unconditional::Bool=false)
    oc = occbin_options(est)
    reject(info, pen, msg) = (est.last_info = msg; est.last_info_code = info; (Inf, info, pen, NaN, NaN, Float64[]))
    restrictions = _endo_restrictions(est.model)                          # irf_calibration / moment_calibration: of the linear solution, as dsge_likelihood.m
    if !isempty(restrictions)
        v = try
            ob = occbin_at(est, theta)
            _restriction_info(restrictions, est, theta, ob.ys, ob.P, ob.Q, ob.params, covariances(est, theta)[1])
        catch e
            e isa Union{SteadyStateError,BlanchardKahnError,DomainError,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException} || rethrow()
            nothing                                                       # the filter below reports the failure
        end
        v === nothing || v[1] == 0 || return reject(_ENDO_PRIOR_INFO, _restriction_penalty(v), "the endogenous prior restrictions are violated (info 49)")
    end
    obc_settings(est).sim === nothing || return _sim_likelihood(est, theta, with_lik)        # src/obc_sim_estimation.jl
    ivf = Bool(oc["likelihood.inversion_filter"])
    est.last_filter = ivf ? "inversion filter" : "piecewise Kalman filter"
    endo_init = !ivf && !isempty(est.groups.i) && !unconditional
    endo_prior = endo_init ? Ref{Any}(nothing) : nothing
    res = try
        ivf ? occbin_filter(est, theta) : occbin_filter(est, theta; base_value=base_value, unconditional=unconditional, endo_prior=endo_prior)
    catch e
        if e isa SteadyStateError
            return reject(22, 0.1, "steady state: $(e.msg)")
        elseif e isa BlanchardKahnError
            return reject(3, isfinite(e.penalty) ? e.penalty : 0.1, "solution: $(e.msg)")
        elseif e isa DomainError || e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException
            return reject(22, 0.1, "steady state or solution: $(sprint(showerror, e))")
        end
        rethrow()
    end
    ivf || _ppf_keep_figures!(est, res)
    used[] = res.occbin
    if ivf
        res.error_code != 0 && return reject(res.error_code, res.penalty, "inversion filter failed in period $(res.error_period) (info $(res.error_code))" *
                                              (res.failure === nothing ? "" : "; news solver: $(res.failure.primary) ($(res.failure.advice))") * _explosion(est, res.occbin))
    else
        res.error_code != 0 && return reject(320, 0.1, "piecewise Kalman filter failed in period $(res.error_period) (OccBin error $(res.error_code); info 320)" * _explosion(est, res.occbin))
        isfinite(res.LIK) || return reject(320, 0.1, "the likelihood is NaN or Inf (info 320)")
    end
    LIK = res.LIK
    lnprior = logpdf(est.prior, theta)
    if isinf(lnprior) || isnan(lnprior)
        info = isnan(lnprior) ? 47 : 40
        est.last_info = "the prior density is zero, infinite or NaN (info $info)"
        est.last_info_code = info
        return Inf, info, ivf ? 1000.0 : 0.1, -LIK, lnprior, Float64[]
    end
    contrib = with_lik !== false ? res.lik[est.options["presample"]+1:end] : Float64[]
    if endo_init
        # dsge_likelihood.m: fval = likelihood - lnpriorendoinitstate - (lnprior - lnpriorinitstate)
        with_lik === false || throw(EstimationError("the per-observation likelihood with estimated initial states is not supported"))
        ep = endo_prior[]
        lnendo, lninit = length(ep) == 2 ? ep : _init_state_endogenous_prior(est, ep[1], ep[2], ep[3], ep[4], theta)
        return _minus_prior_restrictions(est, theta, LIK - lnendo - (lnprior - lninit)), 0, 0.0, -LIK, lnprior, contrib
    end
    _minus_prior_restrictions(est, theta, LIK - lnprior - _linear_endogenous_prior(est, theta)), 0, 0.0, -LIK, lnprior, contrib
end

# ====================================================================== smoother
"""
OccBin part of a `SmootherResult` (`res.occbin`): the `OccbinSmootherResult` (`smoother`; Dynare's oo_.occbin.smoother), the
linear smoother's result (`linear`; oo_.occbin.linear_smoother) and the OccBin options used.
"""
struct OccbinSmoothing
    smoother::OccbinSmootherResult
    linear::Any
    options::Dict{String,Any}
end

"heteroskedastic_filter: the covariance matrices of the shocks by period, for the sample of the smoother result `lin`."
_smoother_Qvec(m::Model, lin) = heteroskedastic_qvec(lin.Sigma_e, heteroskedastic_arrays(m, size(lin.data, 1), lin.first_obs; first_date=get(lin.options, "first_date", nothing))...)

"The date (frequency, time) of the first smoothed period, or nothing."
function _smoother_first_date(m::Model, data, lin)
    d = get(lin.options, "first_date", nothing)
    d === nothing || return d
    src = data === nothing ? get(lin.options, "datafile", nothing) : data
    src isa AbstractString || return nothing
    st = try
        _data_start_date(isabspath(src) ? src : joinpath(m.mod_dir, src); xls_sheet=_unwrap1(get(lin.options, "xls_sheet", nothing)),
                         xls_range=_unwrap1(get(lin.options, "xls_range", nothing)))
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    st === nothing ? nothing : (st[1], st[2] + lin.first_obs - 1)
end

"""
`smooth` for a model with occbin_constraints (Dynare's evaluate_smoother / dynare_estimation_1 with
options_.occbin.smoother.status): the linear smoother (all of smooth's options and parameter sets) followed by the OccBin
smoother at the same parameters, or by the inversion filter with `smoother_inversion_filter`. `occbin` overrides OccBin options.
"""
function _occbin_smooth(m::Model, @nospecialize(data), kw::Dict{String,Any})
    occbin, estimation = pop!(kw, "occbin", nothing), pop!(kw, "estimation", nothing)
    a0_given = pop!(kw, "occbin_initial_state", nothing)         # prior_posterior_statistics_core.m: the state of period 0 drawn for a posterior draw
    est = estimation
    occbin, live_obc = _split_obc_overrides(occbin)              # obc_* entries of the overrides (src/obc_filter.jl)
    oc = (est !== nothing && occbin === nothing && occbin_options(est) !== nothing) ? occbin_options(est) :
         occbin_filter_options(m, occbin; what="OccBin smoother")
    # before the linear smoother, which would stop first with too few shocks
    est === nothing && Bool(oc["smoother.inversion_filter"]) && !isempty(m.varobs) && _ivf_mapped_shocks(m, oc, m.Sigma_e, m.varobs)
    # options_.occbin.smoother.linear_smoother = false: Dynare does not run it. Here it still prepares the data, the parameters and the options, but its
    # results are not kept and a singular F cannot stop the run
    no_linear = oc["smoother.status"] !== false && oc["smoother.linear_smoother"] === false
    no_linear && (kw["use_univariate_smoother_if_singularity_is_detected"] = true)
    lin = _smooth_linear(m, data, merge(kw, Dict{String,Any}("estimation" => est)))
    oc["smoother.status"] === false && return lin                 # options_.occbin.smoother.status = false: DsgeSmoother alone
    lin.loglinear && throw(SmootherError("loglinear is not available with OccBin (the piecewise-linear solution is in levels)"))
    _flag(get(lin.options, "prefilter", 0)) && throw(SmootherError("OccBin is incompatible with the prefilter option (initial_estimation_checks)"))
    lo = lin.options
    want_V = lin.State_uncertainty !== nothing
    diffuse = lin.kalman_algo in (3, 4)
    lik_init = diffuse ? 3 : Int(get(lo, "lik_init", 1))
    fsa = lin.filter_step_ahead
    want_PK = _flag(_unwrap1(get(lo, "filter_covariance", false)))
    het = _flag(_unwrap1(get(lo, "heteroskedastic_filter", false)))
    redux = _flag(_unwrap1(get(lo, "smoother_redux", false)))
    want_decomp = _flag(_unwrap1(get(lo, "filter_decomposition", false))) && !isempty(fsa)
    if want_decomp && (diffuse || redux)
        warn_once(m, "filter_decomposition with OccBin and $(diffuse ? "the diffuse filter" : "smoother_redux"): JDyn does not compute it")
        want_decomp = false
    end
    if Bool(oc["smoother.inversion_filter"])
        for (on, what) in ((any(!iszero, lin.TrendCoeffs), "observation_trends"), (diffuse, "the diffuse filter"))
            on && throw(SmootherError("$what with smoother_inversion_filter: the inversion filter has no such version (Dynare 7.2 would ignore it)"))
        end
        off = String[k for (k, on) in (("filter_step_ahead", !isempty(fsa) && fsa != [1]), ("filter_covariance", want_PK), ("smoothed_state_uncertainty", want_V)) if on]
        isempty(off) || warn_once(m, "smoother_inversion_filter: the inversion filter does not support $(join(off, ", ")): switched off, as in Dynare")
        want_V = want_PK = false
    end
    qz = (est !== nothing && lik_init == est.options["lik_init"]) ? est.options["qz_criterium"] :
         _select_qz(m, lik_init, get(lin.options, "qz_criterium", nothing))
    ob = Occbin(m; params=lin.params, qz_criterium=qz)
    maximum(abs.(ob.ys .- lin.SteadyState); init=0.0) < 1e-8 * max(1.0, maximum(abs, ob.ys; init=0.0)) ||
        throw(SmootherError("the steady state of the reference regime differs from the linear smoother's (occbin_X_bind parameters set?)"))
    n, T = m.n_endo, size(lin.data, 1)
    obs = lin.obs_index
    sim = est === nothing ? nothing : obc_settings(est).sim
    if est === nothing
        nat = _sim_native(m)
        f_ = haskey(live_obc, "obc_filter") ? live_obc["obc_filter"] : get(nat, "obc_filter", :default)
        _obc_filter_value(f_) in _SIM_FILTERS &&
            throw(SmootherError("obc_filter='$(_obc_filter_value(f_))' is a filter of an estimation: its smoother (obc_filter='enkf') runs through " *
                                "smooth(m; estimation = est, theta = ...)"))
    end
    if sim !== nothing
        sim.filter == :particle &&
            throw(SmootherError("obc_filter='particle' has no smoother: obc_filter_result(est).filtered holds the filtered means; for smoothed values use obc_filter='enkf'"))
        th = lin.theta === nothing ? est.x0 : lin.theta
        sm = _sim_occbin_smoother(est, th, m)
    elseif Bool(oc["smoother.inversion_filter"])
        err = _ivf_mapped_shocks(m, oc, lin.Sigma_e, m.endo_names[obs])
        any(!iszero, lin.me_cov) && throw(SmootherError("IVF-filter: Measurement errors are not allowed with the inversion filter."))
        sol = if est !== nothing
            _obc_solver(est, ob)
        else                                           # no estimation object: the native options_.occbin.obc_* lines
            s = _obc_est_settings(m, live_obc)
            s.method == :occbin ? nothing : news_filter_solver(ob; horizon=s.horizon, selection=s.selection, horizon_max=s.horizon_max, formulation=s.formulation)
        end
        init = _occbin_initial_state(m, ob.ys, lin.params; inversion=true, replicate=_flag(get(lo, "replicate_dynare_bugs", false)) || _model_replicate_bugs(m))
        ivf = inversion_filter(ob, lin.data .+ ob.ys[obs]', obs, err, oc; rng=_ivf_rng(m), solver=sol, init=init)
        sm = inversion_filter_smoother(ivf, ob.ys, err, ob.n_exo; endo_names=m.endo_names, exo_names=m.exo_names, init=init)
        # IVF_posterior.m:124 stores the filtered shocks (mapping order) in the rows of the shocks with a variance (declaration order).
        # With more such shocks than observables Dynare stops there; JDyn keeps the names.
        nz = findall(diag(lin.Sigma_e) .!= 0)
        if length(nz) == length(err) && nz != err && sm.error_flag == 0 && dynare_bug("ivf-shock-mapping-names", _model_replicate_bugs(m))
            fill!(sm.shocks, 0.0)
            sm.shocks[:, nz] = ivf.filtered_errs
        end
    else
        (est !== nothing ? obc_settings(est).method : _obc_est_settings(m, live_obc).method) == :occbin ||
            throw(SmootherError(_PKF_NEWS_MSG))
        ktol = Float64(something(get(lin.options, "kalman_tol", nothing), 1e-10))
        # estimate_initial_states_endogenous_prior: the period-0 state is the 'init' entries of theta (DsgeSmoother.m with OccBin, lik_init = 2)
        a0 = nothing
        if est !== nothing && !isempty(est.groups.i) && lin.theta !== nothing && !_flag(get(kw, "no_init_states", false))
            a0 = _init_state_deviation(est, lin.theta, ob.ys)
        elseif a0_given === nothing
            a0 = _occbin_initial_state(m, ob.ys, lin.params)
        end
        sm = occbin_smoother(ob, permutedims(lin.data), lin.Sigma_e, lin.me_cov, obs, oc; lik_init=lik_init, qz_criterium=qz,
                             Harvey_scale_factor=Float64(something(get(lin.options, "Harvey_scale_factor", nothing), 10.0)), kalman_tol=ktol, want_V=want_V,
                             initial_state=something(a0_given, Some(a0)), Qvec=het ? _smoother_Qvec(m, lin) : nothing, nk=isempty(fsa) ? 1 : maximum(fsa),
                             want_PK=want_PK, want_decomp=want_decomp, redux=redux, diffuse_kalman_tol=Float64(something(get(lo, "diffuse_kalman_tol", nothing), 1e-6)),
                             first_date=_smoother_first_date(m, data, lin), replicate=_flag(get(lo, "replicate_dynare_bugs", false)),
                             final=est === nothing || (lin.theta !== nothing && lin.theta == est.periodic_final))
    end
    res = deepcopy(lin)
    res.occbin = OccbinSmoothing(sm, no_linear ? nothing : lin, oc)
    sm.error_flag == 0 || return res              # Dynare writes nothing to oo_ (store_smoother_results is skipped)
    res.State_uncertainty = res.Init_State_uncertainty = nothing
    res.Variance = res.FilteredVariablesKStepAhead = res.FilteredVariablesKStepAheadVariances = res.FilteredVariablesShockDecomposition = nothing
    # smoother_redux: Dynare filters the observed and predetermined variables only; the reconstruction leaves the others at zero in period 0, and
    # in the covariances (`smoother-redux-zero-variances`)
    keep = trues(n)                                               # decision-rule order
    if redux && !sm.inversion_filter && !isempty(sm.order_var)
        _, _, cnt = dr_ordering(m.lead_lag_incidence)
        keep = falses(n)
        keep[union(invperm(sm.order_var)[collect(Int, obs)], cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth)] .= true
        for i in sm.order_var[.!keep]; sm.smoothed0[i] = 0.0; end
        # in Dynare the covariances of these variables are zero, though they follow from those of the states: here the smoother runs over all variables
        all(keep) || !(want_V || want_PK) || dynare_bug("smoother-redux-zero-variances", _flag(get(lo, "replicate_dynare_bugs", false))) || fill!(keep, true)
        for A in (sm.P, sm.PK)
            A === nothing && continue
            nd = ndims(A) - 2                                     # the variables are in the dimensions nd and nd + 1
            for j in findall(!, keep); selectdim(A, nd, j) .= 0.0; selectdim(A, nd + 1, j) .= 0.0; end
        end
    end
    if redux && !sm.inversion_filter && !isempty(sm.order_var) && sm.TT !== nothing && sm.error_flag == 0
        # DsgeSmoother.m, "reconstruct updated variables": those that only the lagged state determines are filled from period d + 2 on (d diffuse periods, 0 without), and in
        # the diffuse periods the other ones lack the updated shocks, which are not computed there
        ov, d = sm.order_var, lin.diffuse_periods
        _, _, cnt = dr_ordering(m.lead_lag_incidence)
        rest = ov[sort(union(invperm(ov)[collect(Int, obs)], cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth))]
        static = setdiff(ov, rest)
        dynares = copy(sm.updated)
        for t in 1:min(d + 1, T)
            Tr, Ts = sm.TT[t][rest, rest], sm.TT[t][static, rest]
            C = Ts * _octave_pinv(Tr)
            lagged = vec(any(abs.(C * Tr .- Ts) .> 1e-12; dims=2))
            dynares[t, static[lagged]] .= 0.0
            t <= d && (dynares[t, static[.!lagged]] = C[.!lagged, :] * sm.updated[t, rest])
        end
        dynares != sm.updated && dynare_bug("redux-occbin-updated-first-period", _flag(get(lo, "replicate_dynare_bugs", false))) && (sm.updated = dynares)
    end
    if want_V && sm.V !== nothing
        # the uncertainty of the OccBin smoother's last backward pass, in decision-rule order; with smoother_redux that of the restricted
        # state space (observed and predetermined variables) embedded in zeros (port of pydyn's _smooth_occbin)
        ov = sm.order_var
        keepm = keep .& keep'
        Vd = zeros(n, n, T)
        for t in 1:T
            Vd[ov, ov, t] = sm.V[t] .* keepm
        end
        V0d = zeros(n, n)
        V0d[ov, ov] = sm.V0 .* keepm
        res.State_uncertainty, res.Init_State_uncertainty = Vd, V0d
    end
    nm = m.endo_names
    cols(M, names) = Dict{String,Vector{Float64}}(v => M[:, i] for (i, v) in enumerate(names))
    ys = ob.ys
    level = repeat(ys', T) .+ hcat([lin.Trend[v] for v in nm]...)                        # the filter ran on the data without observation_trends
    res.smoothed, res.shocks, res.init_state = sm.smoothed, sm.shocks, sm.smoothed0
    res.SmoothedVariables = cols(sm.smoothed .+ level, nm)
    res.SmoothedShocks = cols(sm.shocks, m.exo_names)
    res.updated = sm.updated
    res.UpdatedVariables = cols(sm.updated .+ level, nm)
    res.Init_State = Dict{String,Float64}(v => sm.smoothed0[i] + ys[i] for (i, v) in enumerate(nm))
    res.Init_State_Vector = sm.smoothed0 .+ ys
    eps = lin.data .- sm.smoothed[:, obs]
    res.measurement_errors = eps
    res.SmoothedMeasurementErrors = isempty(lin.SmoothedMeasurementErrors) ? Dict{String,Vector{Float64}}() : cols(eps, lin.varobs)
    if sm.inversion_filter
        res.FilteredVariables = Dict{String,Vector{Float64}}()
        res.FilteredVariablesKStepAhead = nothing
        res.filter_step_ahead = Int[]
    else
        step = lin.TrendCoeffs
        res.FilteredVariables = cols(sm.filtered .+ level .+ step', nm)
        if sm.aK !== nothing && (!isempty(fsa) || want_PK)
            inv = invperm(sm.order_var)
            if !isempty(fsa)                                      # store_smoother_results.m, as for the linear smoother
                aKd = sm.aK[:, inv, :]
                res.filtered_dev = aKd
                kstep = aKd[fsa, :, :] .+ reshape(ys, 1, n, 1)
                for (j, k) in enumerate(fsa), i in obs
                    hi = size(kstep, 3) - (maximum(fsa) - k)
                    kstep[j, i, k+1:hi] .+= view(lin.Trend[nm[i]], :) .+ k * step[i]
                end
                res.FilteredVariablesKStepAhead = kstep
                sm.decomp === nothing || (res.FilteredVariablesShockDecomposition = sm.decomp[fsa, inv, :, :])
            end
            if want_PK && sm.P !== nothing
                res.Variance = sm.P[inv, inv, :]
                isempty(fsa) || sm.PK === nothing || (res.FilteredVariablesKStepAheadVariances = sm.PK[fsa, inv, inv, :])
            end
        end
    end
    res
end

"""
    occbin_shock_decomposition(m, res::SmootherResult; tinit=1) -> Dict{String,ShockDecomposition}

Dynare's `occbin.shock_decomposition` on the OccBin smoother result of `smooth` (fields `decomp`, `wdecomp`, `init_decomp`,
`linear`, `linear_init`; see the method on `OccbinSmootherResult`).
"""
function occbin_shock_decomposition(m::Model, res::SmootherResult; tinit::Integer=1)
    res.occbin === nothing && throw(SmootherError("not an OccBin smoother result"))
    _forecast_periods(m, nothing) > 0 && _fd_occbin()
    sm = res.occbin.smoother
    sm.error_flag == 0 || throw(SmootherError("the OccBin smoother failed (error_flag $(sm.error_flag))"))
    sm.TT === nothing && !sm.inversion_filter &&
        throw(SmootherError("the shock decomposition needs the regime matrices of the piecewise Kalman smoother: not available after obc_filter='enkf'"))
    ob = Occbin(m; params=res.params)
    occbin_shock_decomposition(sm, ob.P, ob.Q; tinit=tinit)
end

# ====================================================================== oo_ (dynare(), estimation!, calib_smoother!)
"OccBin options set in options_.occbin (by MATLAB lines of the file or by keywords): overrides for `occbin_filter_options`."
function _occbin_overrides(ws)
    isempty(ws.model.occbin_constraints) && return nothing
    oc = _getpath(ws.options_, "occbin", nothing)
    oc isa MStruct || return nothing
    out = Dict{String,Any}()
    for (k, v) in _flat_options(oc)
        haskey(OCCBIN_FILTER_DEFAULTS, k) || continue
        v isa AbstractArray && length(v) == 1 && (v = first(v))
        v isa AbstractArray && isempty(v) && (v = nothing)
        out[k] = v
    end
    for (k, v) in _flat_options(oc)                               # obc_method, obc_horizon, obc_selection (src/obc_filter.jl)
        k in ("obc_method", "obc_horizon", "obc_selection", "obc_horizon_max", "obc_formulation", "obc_filter", "obc_order") ||
            startswith(k, "obc_enkf_") || startswith(k, "obc_pf_") || continue
        v isa AbstractArray && length(v) == 1 && (v = first(v))
        out[k] = v
    end
    isempty(out) ? nothing : out
end

_rowf(v) = reshape(Float64.(collect(v)), 1, :)

"A regime history as Dynare's struct array (fields regime/regimestart, or regime1, regimestart1, regime2, regimestart2), a row; one period: a struct."
_regime_history_array(rh::AbstractVector) = (x = _regime_structs(rh); _sarray(isempty(x) ? String[] : copy(x[1]._keys), x, (1, length(x))))
function _regime_structs(rh::AbstractVector)
    items = MStruct[]
    for reg in rh
        s = MStruct()
        if length(reg) == 1
            s.regime = _rowf(reg[1][1]); s.regimestart = _rowf(reg[1][2])
        else
            for (j, (r, st)) in enumerate(reg)
                s["regime$j"] = _rowf(r); s["regimestart$j"] = _rowf(st)
            end
        end
        push!(items, s)
    end
    items
end

"""
oo_.occbin.smoother and oo_.occbin.linear_smoother as occbin.DSGE_smoother writes them (evaluate_smoother.m / dynare_estimation_1.m):
error and warning flags, regime histories, the smoothed and updated variables and shocks of both smoothers (with Dynare's
alphahat/etahat/ahat in decision-rule order), the simulation with the smoothed shocks and the regime matrices.
"""
function _store_occbin_smoother!(oo::MStruct, m::Model, res::SmootherResult; context::Symbol=:estimation)
    occ = get(oo, "occbin", nothing)
    occ isa MStruct || (occ = MStruct(); oo.occbin = occ)
    sm, lin = res.occbin.smoother, res.occbin.linear
    if sm.inversion_filter
        # The inversion filter's smoothed values go to oo_'s top-level fields only (store_smoother_results.m). In
        # oo_.occbin.smoother Dynare writes one field and keeps the others (e.g. an earlier piecewise Kalman smoother's):
        # dynare_estimation_1.m / save_display_classical_smoother_results.m the regime history of occbin.IVF_posterior,
        # evaluate_smoother.m (calib_smoother) only error_flag (1 for IVF codes 303/304/306). oo_.occbin.linear_smoother
        # is not touched.
        S = get(occ, "smoother", nothing)
        S isa MStruct || (S = MStruct())
        if context === :evaluate
            S.error_flag = sm.error_flag == 0 ? 0.0 : 1.0
        else
            S.regime_history = _regime_history_array(sm.regime_history)
        end
        occ.smoother = S
        return oo
    end
    ov = res.solution.order_var
    S = MStruct()
    S.error_flag = Float64(sm.error_flag)
    S.regime_history = _regime_history_array(sm.regime_history)
    if !sm.inversion_filter
        S.warning_flag = Float64(sm.warning_flag)
        S.realtime_regime_history = _regime_history_array(sm.realtime_regime_history)
        if !isempty(sm.regime_history_iter)                       # one row an iteration
            rows = [_regime_structs(h) for h in sm.regime_history_iter]
            S.regime_history_iter = _sarray(copy(rows[1][1]._keys), MStruct[rows[i][t] for t in eachindex(rows[1]) for i in eachindex(rows)], (length(rows), length(rows[1])))
        end
    end
    if sm.error_flag == 0 && res.occbin.options["smoother.store_results"] !== false
        tmp = MStruct()
        r2 = deepcopy(res); r2.occbin = nothing
        _store_smoother_results!(tmp, m, r2)
        for f in ("SmoothedVariables", "UpdatedVariables", "SmoothedShocks")
            S[f] = tmp[f]
        end
        S.alphahat = Matrix(sm.smoothed[:, ov]')
        S.etahat = Matrix(sm.shocks')
        S.ahat = Matrix(sm.updated[:, ov]')
        S.SteadyState = _col(sm.ys)
        if !sm.inversion_filter
            S.epsilonhat = Matrix(res.measurement_errors')
            S.trend_coeff = _col(res.TrendCoeffs[res.obs_index])
            S.aK = sm.aK === nothing ? _occbin_aK(sm.filtered, ov) : sm.aK
            sm.TT === nothing || (S.T0 = cat([T[ov, ov] for T in sm.TT]...; dims=3); S.R0 = cat([R[ov, :] for R in sm.RR]...; dims=3);
                                  S.C0 = hcat([C[ov] for C in sm.CC]...))
            if sm.piecewise !== nothing
                sim = MStruct(); sim.piecewise = sm.piecewise
                sm.piecewise_only || (sim.linear = sm.linear)           # options_.occbin.smoother.piecewise_only is true by default
                S.simul = sim
            end
        end
    end
    store = res.occbin.options["smoother.store_results"] !== false
    # DSGE_smoother.m draws oo_.occbin.smoother.etahat, which store_results = false leaves out (Octave: structure has no member 'etahat')
    (store || sm.error_flag != 0 || res.occbin.options["smoother.plot"] === false) ||
        throw(SmootherError("options_.occbin.smoother.store_results = false needs options_.occbin.smoother.plot = false: Dynare 7.2 stops in the figure of the smoothed shocks, " *
                            "which reads the results that were not stored"))
    occ.smoother = S
    if lin !== nothing && !sm.inversion_filter
        L = MStruct()
        tmp = MStruct()
        _store_smoother_results!(tmp, m, lin)
        for f in ("SmoothedVariables", "UpdatedVariables", "SmoothedShocks")
            L[f] = tmp[f]
        end
        L.alphahat = Matrix(lin.smoothed[:, ov]')
        L.etahat = Matrix(lin.shocks')
        L.ahat = Matrix(lin.updated[:, ov]')
        L.SteadyState = _col(lin.SteadyState)
        L.T0 = lin.G[ov, ov]
        L.R0 = lin.H[ov, :]
        # DsgeSmoother's other outputs: the measurement errors (Y - Z*alphahat; rounding noise without measurement errors), the
        # trend coefficients, the filtered states aK (nk x n x T+nk, decision-rule order, deviations, aK(1,:,1) = 0) and the smoothed initial state alphahat0
        obs = lin.obs_index
        L.epsilonhat = isempty(lin.measurement_errors) ? Matrix((lin.data .- lin.smoothed[:, obs])') : Matrix(lin.measurement_errors')
        L.trend_coeff = _col(lin.TrendCoeffs[obs])
        isempty(lin.filtered_dev) || (L.aK = lin.filtered_dev[:, ov, :])
        isempty(lin.init_state) || (L.alphahat0 = _col(lin.init_state[ov]))
        haskey(lin.options, "filter_decomposition_steps") && (L.decomp = lin.options["filter_decomposition_steps"][:, ov, :, :])     # filter_decomposition: every step up to the largest
        lin.Init_State_uncertainty === nothing || (L.state_uncertainty0 = lin.Init_State_uncertainty[ov, ov])      # smoothed_state_uncertainty (decision-rule order)
        occ.linear_smoother = L
    end
    oo
end

"`aK` of DsgeSmoother / DSGE_smoother (1 x n x T+1): the one-step-ahead filtered deviations `F` (T x n, declaration order) in decision-rule order `ov`, the first period 0."
function _occbin_aK(F::AbstractMatrix, ov)
    T, n = size(F)
    a = zeros(1, n, T + 1)
    a[1, :, 2:T+1] = permutedims(F[:, ov])
    a
end

_occ_ivec(x) = x isa Number ? [Int(x)] : Int[Int(v) for v in vec(collect(x))]
"Whether `v` can be a regime history: a struct array, one struct, or a cell array of structs."
_is_regime_history(v) = v isa MStruct || v isa SArray || v isa Cell && all(x -> x isa MStruct, v.items)
"Regimes back from a regime history of oo_.occbin.simul or smoother."
function _regimes_from_struct(c::Union{MStruct,SArray,Cell})
    out = OccRegime[]
    for s in (c isa MStruct ? (c,) : c.items)
        if haskey(s, "regime")
            push!(out, OccRegime([(_occ_ivec(s.regime), _occ_ivec(s.regimestart))]))
        else
            k = count(f -> startswith(f, "regimestart"), keys(s))
            push!(out, OccRegime([(_occ_ivec(s["regime$j"]), _occ_ivec(s["regimestart$j"])) for j in 1:k]))
        end
    end
    out
end

"""
    occbin_write_regimes!(ws; type=..., periods=..., filename=...) -> rows

Dynare's `occbin_write_regimes` (write_regimes_to_xls.m): the regime history of `oo_.occbin.simul` (type `simul`, the default)
or `oo_.occbin.smoother` (type `smoother`) as a table `time, regime_sequence, starting_period_of_regime` (suffixes `_1`, `_2`
with two constraints), written to the sheet Regimes of `<dname>/Output/<filename>.xlsx` (Dynare: `.xls`; default filename
`<model>_occbin_regimes`). Options come from options_.occbin.write_regimes (keywords are written there first).
Dynare 7.2 labels the rows with `periods` but fills them with the first regimes; JDyn writes the regimes of the labelled
periods unless `options_.replicate_dynare_bugs` is set.
"""
function occbin_write_regimes!(ws; options...)
    _take_options!(ws, Dict(Symbol("occbin.write_regimes." * String(k)) => v for (k, v) in options), "occbin_write_regimes!")
    m = ws.model
    wr = _getpath(ws.options_, "occbin.write_regimes", MStruct())
    typ = lowercase(String(get(wr, "type", "simul")))
    typ in ("simul", "smoother") || throw(ModelError("write_regimes_to_xls: output type can only be simul or smoother."))
    occ = get(ws.oo_, "occbin", nothing)
    src = occ isa MStruct ? get(occ, typ, nothing) : nothing
    (src isa MStruct && haskey(src, "regime_history")) || throw(ModelError("write_regimes_to_xls: the required field does not exist"))
    rh = _regimes_from_struct(src.regime_history)
    per = get(wr, "periods", zeros(0, 0))
    periods = (per isa AbstractArray && isempty(per)) ? nothing : Int.(round.(vec(collect(per))))
    fname = String(get(wr, "filename", m.name * "_occbin_regimes"))
    dir = output_folder(m, "Output")
    mkpath(dir)
    bugs = _optb(ws, "replicate_dynare_bugs", false)
    periods === nothing || (bugs = dynare_bug("occbin-write-regimes-rows", bugs))
    n = periods === nothing ? length(rh) : length(periods)
    ok = periods === nothing || (bugs ? n <= length(rh) : all(t -> 1 <= t <= length(rh), periods))
    ok || throw(ModelError("write_regimes_to_xls: options_.occbin.write_regimes.periods must lie in 1 to $(length(rh)), the periods of the regime history"))
    rows = regime_table(rh; periods=periods, dynare_indexing=bugs)
    sufs = length(rh[1]) == 1 ? [""] : ["_$j" for j in eachindex(rh[1])]
    head = ["time"; vcat([["regime_sequence$x", "starting_period_of_regime$x"] for x in sufs]...)]
    write_xlsx_sheet(joinpath(dir, fname * ".xlsx"), "Regimes", vcat([Any[head...]], [Any[r[c] for c in head] for r in rows]))
    rows
end
