# Estimation of second-order approximated models with Dynare's nonlinear filters: `estimation(order=2, filter_algorithm=...)`.
#
# Port of pydyn/nonlinear_estimation.py, after Dynare 7.2's matlab/estimation/non_linear_dsge_likelihood.m,
# check_particle_filter_options.m, the particle branches of dynare_estimation_1.m, dynare_estimation_init.m,
# initial_estimation_checks.m and select_qz_criterium_value.m, and kalman_transition_matrix.m.
#
# An `Estimation` with `order=2` carries the particle options in `est.options["particle"]` (a `ParticleOptions`) and the
# bookkeeping of the reduced form in `est.options["nl"]`; `_dsge_likelihood` then calls `_nonlinear_dsge_likelihood`:
# the model is solved at order 2 (Dynare's k-order solver), restricted to the state and observed variables, and one of the
# filters of src/nonlinear_filters.jl is run on the (undemeaned) data. As in Dynare, every filter starts its random numbers
# afresh with the 'default' seed (0), so the likelihood is a deterministic function of the parameters (common random
# numbers) and the optimisers and the Metropolis-Hastings sampler work unchanged. With `particle_rng=:octave` the numbers
# are Octave's, so the likelihood equals Dynare's under Octave (see src/octave_rng.jl); `:julia` (default, or the model's
# `set_rng_kind!`) uses Julia's Xoshiro with the same seeding.
#
# The likelihoods of Dynare 7.2's apf, cpf, gf, gmf and nlkf are defective; the corrected filters are the default and
# `replicate_dynare_bugs` gives Dynare's (docs/NONLINEAR_FILTERS.md). Missing observations are handled by the default and
# refused under replication, as Dynare does.
#
# Not implemented, refused with an error: order 4 and above, `resampling_method` residual/multinomial
# (Dynare stops with "Unknown sampling method!"), `loglinear`, prefilter, OccBin, and the combinations with which
# Dynare's code stops with an error. Dynare computes no smoother or forecast with particle filters.

const _PARTICLE_KW = Set(["filter_algorithm", "number_of_particles", "resampling", "resampling_threshold", "resampling_method",
    "proposal_approximation", "distribution_approximation", "cpf_weights", "nonlinear_filter_initialization",
    "particle_filter_options", "initial_state_prior_std", "unscented_alpha", "unscented_beta", "unscented_kappa", "particle_pruning",
    "heteroskedastic_expectations", "endogenous_prior_variances"])

"The bookkeeping of the reduced form of an order-2 `Estimation` (`est.options[\"nl\"]`)."
struct NLSetup
    po::ParticleOptions
    kind::Any                         # :julia, :octave, a ParticleStream or a function returning one; nothing = the model's
    seed::Float64
    model_pruning::Bool               # options_.pruning
    k2::Vector{Int}                   # dr.restrict_var_list (positions in decision-rule order)
    mf0::Vector{Int}                  # bayestopt_.mf0: the state variables in the restricted list
    mf1::Vector{Int}                  # bayestopt_.mf1: the observed variables in the restricted list
    order_var::Vector{Int}
    order::Int                        # 2 or 3 (options_.order)
end

"Move the particle-filter options out of the raw option dictionary of an order-2 `Estimation`."
function _pop_particle_options!(raw::Dict{String,Any})
    out = Dict{String,Any}()
    for k in collect(keys(raw))
        if startswith(k, "particle.") || startswith(k, "enkf_") || k in _PARTICLE_KW || k in ("particle_rng", "particle_seed", "pruning", "k_order_solver")
            out[k] = pop!(raw, k)
        end
    end
    out
end

_nl_unwrap1(v) = (v isa AbstractVector && length(v) == 1) ? v[1] : v

"The `order` of a raw option dictionary (1 if absent)."
function _est_order(raw::AbstractDict)
    v = _nl_unwrap1(get(raw, "order", 1))
    v isa Real ? Int(round(v)) : 1
end

"""
The smoother, filtered variables and forecasts with a nonlinear filter: Dynare has none. After a posterior sample (`mh`) it stops ("Particle Smoothers are not yet
implemented"), and with `smoother` also at the initial values (mode_compute=0); otherwise it returns after the mode and leaves them out without a word, JDyn with a
warning. With the extensions of
src/nonlinear_options.jl JDyn stops in any case.
"""
function _check_nonlinear_options!(est::Estimation; smoother=false, filtered=false, forecast=0, mh=false)
    smoother && haskey(est.options, "enkf") &&
        throw(EstimationError("estimation: the `smoother` option is not available with filter_algorithm = enkf; " *
                              "the ensemble smoother is enkf_smoother_result(est, theta)"))
    asked = String[name for (on, name) in ((smoother, "smoother"), (filtered, "filtered_vars / filter_step_ahead"), (forecast > 0, "forecast")) if on]
    isempty(asked) && return nothing
    what = join(asked, ", ")
    at_start = smoother && est.options["mode_compute"] == 0 && isempty(String(something(get(est.options, "mode_file", nothing), ""))) &&
               !_est_flag(get(est.options, "mh_posterior_mode_estimation", false))
    (mh || at_start || sampling_method(est) in SMC_METHODS) &&
        throw(EstimationError("$what with a nonlinear filter: Estimation::mcmc: Particle Smoothers are not yet implemented. (Dynare 7.2 stops here)"))
    active(est.options["nl_extensions"]::NLExtensions) &&
        throw(EstimationError("$what: the nonlinear filters have no smoother and no forecast"))
    warn_once(est.model, "$what: no effect with a nonlinear filter, which has no smoother and no forecast (Dynare 7.2 leaves them out without a message)")
    nothing
end

"`read_key_value_string`: \"'key', value, 'key', value\" with numbers or true/false."
function _parse_key_values(s::AbstractString)
    s = replace(s, "''" => "'")
    parts = String[strip(p) for p in split(s, ",") if !isempty(strip(p))]
    isodd(length(parts)) && throw(EstimationError("read_key_value_string: Wrong number of Key-Value pairs!"))
    out = Dict{String,Any}()
    for i in 1:2:length(parts)
        k = strip(parts[i], ['\'', '"'])
        v = parts[i+1]
        lv = lowercase(v)
        out[k] = lv == "true" ? true : lv == "false" ? false : something(tryparse(Float64, v), strip(v, ['\'', '"']))
    end
    out
end

"""
    particle_options(raw) -> ParticleOptions

The particle options of an estimation statement (the preprocessor's `particle.*` names, flags and all) or of keywords
(`filter_algorithm`, `number_of_particles`, `resampling`, `resampling_threshold`, `resampling_method`,
`proposal_approximation`, `distribution_approximation`, `cpf_weights`, `nonlinear_filter_initialization`,
`particle_filter_options`, `unscented_alpha`, ...; keywords win over the statement), as check_particle_filter_options.m. That file refuses
a negative `unscented_kappa`, which the unscented transform allows (above minus the number of dimensions, see `_check_unscented`): it is
refused here with `replicate` only.
"""
function particle_options(raw::AbstractDict; replicate::Bool=false)
    po = ParticleOptions()
    pfo = nothing
    kws = Set(k for k in keys(raw) if k in _PARTICLE_KW)
    for (k, v0) in raw
        startswith(k, "particle.") || continue
        v = _nl_unwrap1(v0)
        sub = k[length("particle.")+1:end]
        if sub == "filter_algorithm"
            po.filter_algorithm = string(v)
        elseif sub == "number_of_particles"
            po.number_of_particles = Int(v)
        elseif sub == "resampling.threshold"
            po.resampling_threshold = Float64(v)
        elseif sub == "initialization"
            po.initialization = Int(v)
        elseif sub == "particle_filter_options"
            pfo = v
        elseif sub == "pruning"
            po.pruning = _est_flag(v)
        elseif sub in ("initial_state_prior_std", "unscented.alpha", "unscented.beta", "unscented.kappa")          # MATLAB lines
            setfield!(po, Symbol(replace(sub, "." => "_")), Float64(v))
        elseif sub in ("mixture_state_variables", "mixture_structural_shocks", "mixture_measurement_shocks")
            setfield!(po, Symbol(sub), Int(v))
        elseif sub == "status"
        elseif split(sub, ".")[1] in ("resampling", "proposal_approximation", "distribution_approximation", "cpf_weights_method")
        else
            throw(Unsupported("particle option $k is not supported"))
        end
    end
    for (group, field, kw) in (("resampling.status", :resampling, "resampling"), ("resampling.method", :resampling_method, "resampling_method"),
                               ("proposal_approximation", :proposal_approximation, "proposal_approximation"),
                               ("distribution_approximation", :distribution_approximation, "distribution_approximation"),
                               ("cpf_weights_method", :cpf_weights, "cpf_weights"))
        kw in kws && continue
        any(k -> startswith(k, "particle.$group."), keys(raw)) || continue
        setfield!(po, field, _particle_choice(raw, group, String(get(raw, "filter_algorithm", po.filter_algorithm)), replicate))
    end
    for k in sort(collect(kws))
        v = _nl_unwrap1(raw[k])
        if k == "particle_filter_options"
            pfo = v
        elseif k == "nonlinear_filter_initialization"
            po.initialization = Int(v)
        elseif k == "number_of_particles"
            po.number_of_particles = Int(v)
        elseif k == "resampling_threshold"
            po.resampling_threshold = Float64(v)
        elseif k == "particle_pruning"
            po.pruning = _est_flag(v)
        elseif k in ("unscented_alpha", "unscented_beta", "unscented_kappa", "initial_state_prior_std")
            setfield!(po, Symbol(k), Float64(v))
        else
            setfield!(po, Symbol(k), string(v))
        end
    end
    if pfo !== nothing && !(pfo isa AbstractString && isempty(pfo))
        for (k, v) in (pfo isa AbstractString ? _parse_key_values(pfo) : Dict{String,Any}(string(a) => b for (a, b) in pfo))
            if k == "pruning"
                v isa Bool || throw(EstimationError("check_particle_filter_options:: the pruning options takes only true or false"))
                po.pruning = v
            elseif k in ("unscented_alpha", "unscented_beta", "unscented_kappa", "initial_state_prior_std")
                ((k in ("unscented_alpha", "initial_state_prior_std") && v <= 0) || (v < 0 && (k != "unscented_kappa" || replicate))) &&
                    throw(EstimationError("check_particle_filter_options:: the $k option takes a positive argument"))
                setfield!(po, Symbol(k), Float64(v))
            elseif k in ("mixture_state_variables", "mixture_structural_shocks", "mixture_measurement_shocks")
                v > 0 || throw(EstimationError("check_particle_filter_options:: the $k option takes a positive integer"))
                setfield!(po, Symbol(k), Int(v))
            else
                throw(Unsupported("particle_filter_options: $k is not supported"))
            end
        end
    end
    _check_particle_options(po)
    po
end

"""
The method that Dynare's particle filters take from the switches `options_.particle.<group>.<method>` (the statement sets all of a group, a
MATLAB line one of them; Dynare's defaults for the others): the first that is on, in the order in which the filter asks.
"""
function _particle_choice(raw::AbstractDict, group::AbstractString, filter::AbstractString, replicate::Bool=false)
    defaults = ("systematic", "kitagawa", "unscented", "amisanotristani")
    on(k) = (v = get(raw, "particle.$group.$k", nothing); v === nothing ? k in defaults : _est_flag(_nl_unwrap1(v)))
    both(a, b) = on(a) && on(b) && throw(EstimationError("options_.particle.$group.$a and .$b are both on: Dynare 7.2 mixes the two there; switch one of them off"))
    order = if group == "resampling.status"
        ("systematic", "generic", "none")
    elseif group == "resampling.method"
        filter == "apf" && on("smooth") && return "smooth"
        ("kitagawa", "stratified", "smooth", "residual", "multinomial")
    elseif group == "cpf_weights_method"
        filter == "cpf" && both("amisanotristani", "murrayjonesparslow")
        ("amisanotristani", "murrayjonesparslow")
    elseif group == "proposal_approximation" && filter != "gmf"
        ("montecarlo", "cubature", "unscented")
    else
        group == "distribution_approximation" && filter == "gf" && (both("montecarlo", "cubature"); both("montecarlo", "unscented"))
        ("cubature", "unscented", "montecarlo")
    end
    k = findfirst(on, order)
    k === nothing && throw(EstimationError("options_.particle.$group: no method is switched on"))
    # Dynare's sis filter resamples below the threshold and moves the particles in the other periods when both are on
    replicate && group == "resampling.status" && order[k] == "generic" && on("none") && return "generic and none"
    order[k]
end

function _check_particle_options(po::ParticleOptions)
    if !haskey(NONLINEAR_FILTERS, po.filter_algorithm)
        throw(EstimationError("Estimation: Unknown filter $(po.filter_algorithm)"))
    end
    po.resampling in ("systematic", "none", "generic", "generic and none") || throw(EstimationError("unknown resampling option $(po.resampling)"))
    po.resampling_method in ("kitagawa", "stratified", "smooth") ||
        throw(Unsupported("resampling_method=$(po.resampling_method): Dynare 7.2 stops with 'Unknown sampling method!' (resample.m only has kitagawa, stratified and smooth)"))
    for (nm, v) in (("proposal_approximation", po.proposal_approximation), ("distribution_approximation", po.distribution_approximation))
        v in ("unscented", "cubature", "montecarlo") || throw(EstimationError("unknown $nm $v"))
    end
    po.cpf_weights in ("amisanotristani", "murrayjonesparslow") || throw(EstimationError("unknown cpf_weights $(po.cpf_weights)"))
    po.initialization in (1, 2, 3) || throw(EstimationError("Unknown initialization option!"))
    po.number_of_particles >= 1 || throw(EstimationError("number_of_particles must be positive"))
    if po.pruning && po.filter_algorithm in ("gf", "nlkf", "cpf")
        nm = Dict("gf" => "gaussian_filter", "nlkf" => "nonlinear_kalman_filter", "cpf" => "conditional_particle_filter")[po.filter_algorithm]
        throw(Unsupported("$nm: pruning is not yet implemented (Dynare 7.2 stops too)"))
    end
    po.filter_algorithm == "apf" && po.resampling_method == "smooth" &&
        throw(Unsupported("auxiliary_particle_filter: resampling_method=smooth is not supported (Dynare 7.2)"))
    po
end

"What Dynare 7.2 refuses or cannot do and the corrected filters can: refused with `replicate_dynare_bugs`."
function _check_as_dynare(po::ParticleOptions, missing_data::Bool)
    if po.replicate_dynare_bugs
        missing_data && throw(EstimationError("initial_estimation_checks:: particle filtering does not support missing observations (Dynare 7.2; leave replicate_dynare_bugs out to use JDyn's filters, which handle them)"))
        po.filter_algorithm == "cpf" && po.cpf_weights == "murrayjonesparslow" && po.proposal_approximation != "unscented" &&
            throw(Unsupported("cpf_weights=murrayjonesparslow with proposal_approximation=cubature or montecarlo: Dynare 7.2 uses a (points x points) matrix as the predicted state variance there"))
    elseif missing_data
        @info "the data have missing observations: the nonlinear filters use the observed series of each period (Dynare refuses missing observations at order > 1). A low-frequency aggregate of a high-frequency variable needs an accumulator variable in the model: see docs/NONLINEAR_FILTERS.md." _id = :nonlinear_missing_observations
    end
    nothing
end

"""
The scale of the unscented sigma points for `n` states and `q` shocks. The points lie `sqrt(alpha^2 (dim + kappa))` standard deviations from the mean: with Dynare's
default (alpha = kappa = 1) the further out the larger the model. The default is Dynare's; `nlkf` gets an advisory from six dimensions on
(docs/NONLINEAR_FILTERS.md has the measurements).
"""
function _check_unscented(po::ParticleOptions, n::Int, q::Int)
    alg = po.filter_algorithm
    alg in ("nlkf", "gf", "gmf", "cpf") || return nothing
    "unscented" in (alg == "gf" || alg == "gmf" ? (po.proposal_approximation, po.distribution_approximation) : (po.proposal_approximation,)) || return nothing
    dim = alg == "cpf" ? q : n + q
    dim + po.unscented_kappa > 0 ||
        throw(EstimationError("unscented_kappa = $(po.unscented_kappa): it must be greater than minus the number of $(alg == "cpf" ? "shocks" : "states and shocks") ($dim)"))
    if alg == "nlkf" && !po.replicate_dynare_bugs && dim >= 6 && po.unscented_alpha == 1 && po.unscented_kappa == 1
        @warn "filter_algorithm = nlkf: the model has $dim states and shocks, and Dynare's default unscented_kappa = 1 puts the filter's sigma points " *
              "$(round(sqrt(dim + 1); digits=1)) standard deviations from the mean. The likelihood can then be off by several log points. A better value is 3 minus the number of " *
              "states and shocks: particle_filter_options = ('unscented_kappa', $(3 - dim)) in the estimation command. See docs/NONLINEAR_FILTERS.md." _id = :nlkf_unscented_kappa maxlog = 1
    end
    nothing
end

"""
Complete an order-2 `Estimation`: the particle options, the checks of initial_estimation_checks.m and
select_qz_criterium_value.m, and the restricted variable lists of dynare_estimation_init.m.
"""
function _setup_nonlinear!(est::Estimation, raw::Dict{String,Any})
    o = est.options
    m = est.model
    ord = Int(o["order"])
    # options_.k_order_solver persists from an earlier statement (stoch_simul(order=3) sets it): the likelihood then solves with Kord (no rank check of Z22)
    o["k_order_solver"] = _est_flag(get(raw, "k_order_solver", false))
    o["loglinear"] && throw(EstimationError("non_linear_dsge_likelihood: It is not possible to use a non linear filter with the option loglinear!"))
    o["prefilter"] == 1 && throw(EstimationError("initial_estimation_checks:: particle filtering does not support the prefilter option"))
    o["prefilter"] != 0 && throw(EstimationError("prefilter with a nonlinear filter is not supported"))
    o["nl_extensions"] = nl_extensions(est, ord; chosen=_pop_nl_settings!(raw), online=sampling_method(est) == ONLINE)      # src/nonlinear_options.jl
    isempty(m.occbin_constraints) || throw(Unsupported("OccBin constraints with a second-order approximation (nonlinear filters) are not a Dynare feature"))
    enkf = _nl_enkf_options!(m, raw)              # filter_algorithm = enkf (not in Dynare): its options, else nothing
    po = particle_options(raw; replicate=_model_replicate_bugs(m))
    po.replicate_dynare_bugs = _model_replicate_bugs(m)
    _check_as_dynare(po, any(isnan, est.data))
    model_pruning = _est_flag(get(raw, "pruning", false))
    po.filter_algorithm == "cpf" && model_pruning &&
        throw(Unsupported("filter_algorithm=cpf with the pruning option: Dynare 7.2 stops with an error (iterate_law_of_motion called with pruning but without the pruned states)"))
    kind = get(raw, "particle_rng", nothing)
    seed = Float64(_nl_unwrap1(get(raw, "particle_seed", 0)))
    user_qz = solver_option(m, "qz_criterium", nothing)
    user_qz = user_qz === nothing ? nothing : Float64(user_qz)
    # select_qz_criterium_value.m, particle branch
    if po.initialization == 3
        o["qz_criterium"] = (user_qz === nothing || user_qz <= 1) ? 1 + 1e-6 : user_qz
    else
        o["qz_criterium"] = user_qz === nothing ? 1 - 1e-6 : user_qz
    end
    k2, mf0, mf1, order_var = _restricted_positions(est)
    o["particle"] = po
    enkf === nothing && _check_unscented(po, length(mf0), length(m.exo_names))
    if enkf !== nothing
        ord == 2 || throw(Unsupported("filter_algorithm=enkf is available at order 2 only"))
        po.filter_algorithm = "enkf"
        o["enkf"] = enkf
    end
    ord = Int(o["order"])
    o["nl"] = NLSetup(po, kind, seed, model_pruning, k2, mf0, mf1, order_var, ord)
    est.last_filter = "nonlinear ($(po.filter_algorithm))"
    est
end

"`dr.restrict_var_list`, `bayestopt_.mf0`, `bayestopt_.mf1` and `dr.order_var` (dynare_estimation_init.m)."
function _restricted_positions(est::Estimation)
    order_var, _, cnt = dr_ordering(est.model.lead_lag_incidence)
    obs_dr = invperm(order_var)[est.obs_decl]
    state_dr = collect(cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth)
    k2 = sort(union(obs_dr, state_dr))
    k2, Int[findfirst(==(s), k2) for s in state_dr], Int[findfirst(==(s), k2) for s in obs_dr], order_var
end

struct _NLReject <: Exception
    info::Int
    penalty::Float64
    msg::String
end

"""
    _nl_reduced_form(est, theta, Q, H) -> NLReducedForm

Second-order reduced form and initial state distribution at `theta` (the `ReducedForm` of non_linear_dsge_likelihood.m).
Throws `_NLReject` with Dynare's info codes.
"""
function _nl_reduced_form(est::Estimation, theta::AbstractVector, Q::Matrix{Float64}, H::Matrix{Float64})
    m = est.model
    o = est.options
    nl::NLSetup = o["nl"]
    po = nl.po
    local ys, params
    try
        ys, params = steady_state(m; params=model_params(est, theta))
    catch e
        e isa SteadyStateError && throw(_NLReject(e.code == 24 ? 24 : 20, 0.1, "steady state: $(e.msg)"))
        (e isa DomainError || e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException) &&
            throw(_NLReject(20, 0.1, "steady state: $(sprint(showerror, e))"))
        rethrow()
    end
    params = Vector{Float64}(params)
    steady_state_introduced_nan(m, model_params(est, theta), params) &&
        throw(_NLReject(24, 0.1, "the steady-state computation made a parameter NaN (info 24)"))
    ys = Vector{Float64}(ys)
    dr = _nl_solve(est, theta, ys, params, Q)
    rf = _nl_restricted_rules(nl, dr, ys, Q, H)
    ext = o["nl_extensions"]::NLExtensions
    active(ext) && (o["nl_solved"] = (Vector{Float64}(theta), dr, Q, params))            # for the trends and the endogenous prior
    if ext.shocks !== nothing
        # permanent: the agents expect the variances of the period for ever (the steady state is the same)
        rf.path = reduced_form_path(rf, ext.shocks, ext.permanent ? (Qt -> _nl_restricted_rules(nl, _nl_solve(est, theta, ys, params, Qt), ys, Qt, H)) : nothing)
    end
    mf0, k2 = nl.mf0, nl.k2
    ghx, ghu = rf.ghx, rf.ghu
    rf.StateVectorMean = rf.constant[mf0]
    if _has_initial_state_block(m)
        sv, at = dr_ordering(m.lead_lag_incidence)[2], nl.order_var[k2[mf0]]
        a0, named = _fis_state(m, sv, ys, params, false)[at], _fis_named(m, sv)[at]
        any(named .& (rf.state_variables_steady_state .+ a0 .!= rf.StateVectorMean)) && !dynare_bug("initial-state-block-ignored", po.replicate_dynare_bugs) &&
            set_initial_state!(rf, a0, named)
    end
    if po.initialization == 1
        # kalman_transition_matrix(dr, restrict_var_list, restrict_columns); lyapunov_symm
        A = zeros(length(k2), length(k2))
        A[:, mf0] = ghx
        V = try
            lyapunov_symm(A, ghu * Q * ghu'; qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])[1]
        catch e
            (e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException || e isa ErrorException || e isa DomainError) || rethrow()
            throw(_NLReject(201, 0.1, "the initial state covariance matrix could not be computed (info 201)"))
        end
        rf.StateVectorVariance = Matrix{Float64}(V[mf0, mf0])
    elseif po.initialization == 2
        rf.StateVectorVariance = _nl_simulated_state_variance(est, rf, dr)
    else
        rf.StateVectorVariance = po.initial_state_prior_std * Matrix{Float64}(I, length(mf0), length(mf0))
    end
    V = rf.StateVectorVariance
    (all(isfinite, V) && (_ispd(V) || (semidefinite_root(V) !== nothing &&
                                       !dynare_bug("nonlinear-singular-initial-covariance", po.replicate_dynare_bugs)))) ||
        throw(_NLReject(201, 0.1, "the initial state covariance matrix is not positive definite (info 201)"))
    rf
end

"""
The state of period 0 that a filter_initial_state block sets, `a0` in deviations from the steady state: the mean of the initial distribution in the filters of order 2 and higher.
A state that the block names (`named`) has the stated value itself, without the second-order constant that these filters add to the steady state when there is no block; the others
keep the mean that they have without it (Jacob, 30 December 2026). The covariance matrix stays that of `nonlinear_filter_initialization`.
"""
function set_initial_state!(rf::NLReducedForm, a0::Vector{Float64}, named::AbstractVector{Bool})
    rf.initial_state = a0
    rf.StateVectorMean = ifelse.(named, rf.state_variables_steady_state .+ a0, rf.StateVectorMean)
    rf
end

"The decision rules at `theta` for agents who expect the shock covariance matrix `Q`; `_NLReject` with Dynare's info codes."
function _nl_solve(est::Estimation, theta::AbstractVector, ys::Vector{Float64}, params::Vector{Float64}, Q::Matrix{Float64})
    m, o = est.model, est.options
    order = Int(o["order"])
    try
        return solve_decision_rule(m, order; kos=(order >= 3 || get(o, "k_order_solver", false) == true), ys=ys, params=params,
                                   pruning=false, loglinear=false, qz_criterium=o["qz_criterium"], Sigma_e=Q)
    catch e
        e isa Union{KOrderError,BlanchardKahnError} || rethrow()
        pen = 0.1
        try                                                        # Dynare's penalty of the failed first-order solution
            first_order(m; params=model_params(est, theta), qz_criterium=o["qz_criterium"])
        catch e2
            e2 isa BlanchardKahnError && isfinite(e2.penalty) && (pen = e2.penalty)
            e2 isa Union{BlanchardKahnError,SteadyStateError} || rethrow()
        end
        throw(_NLReject(3, pen, "solution: $(e.msg)"))
    end
end

"The rows of the restricted variables: the reduced form without its initial distribution."
function _nl_restricted_rules(nl::NLSetup, dr, ys::Vector{Float64}, Q::Matrix{Float64}, H::Matrix{Float64})
    k2, mf0 = nl.k2, nl.mf0
    G(nm) = Matrix{Float64}(dr[nm][k2, :])
    ghx, ghu, ghxx, ghuu, ghxu = G("ghx"), G("ghu"), G("ghxx"), G("ghuu"), G("ghxu")
    (all(isfinite, ghx) && all(isfinite, ghu) && all(isfinite, ghxx) && all(isfinite, ghuu) && all(isfinite, ghxu)) ||
        throw(_NLReject(6, 0.1, "the decision rule contains NaN or Inf"))
    ghs2 = Vector{Float64}(vec(dr["ghs2"])[k2])
    yss = ys[nl.order_var[k2]]
    if nl.order == 3
        G3 = [G(nm) for nm in ("ghxxx", "ghuuu", "ghxxu", "ghxuu", "ghxss", "ghuss")]
        all(A -> all(isfinite, A), G3) || throw(_NLReject(6, 0.1, "the decision rule contains NaN or Inf"))
        NLReducedForm(ghx, ghu, ghxx, ghuu, ghxu, ghs2, yss, yss .+ 0.5 .* ghs2, yss[mf0], nl.mf0, nl.mf1, Q, H,
                      Float64[], zeros(0, 0), 3, G3...)
    else
        NLReducedForm(ghx, ghu, ghxx, ghuu, ghxu, ghs2, yss, yss .+ 0.5 .* ghs2, yss[mf0], nl.mf0, nl.mf1, Q, H,
                      Float64[], zeros(0, 0))
    end
end

"The steady state (declaration order) at the initial values of the estimated parameters: the `endo_steady_state` the likelihood is called with."
function _nl_start_steady(est::Estimation)
    get!(est.options, "nl_ys_start") do
        try
            Vector{Float64}(steady_state(est.model; params=model_params(est, est.x0))[1])
        catch e
            e isa SteadyStateError && throw(_NLReject(20, 0.1, "steady state at the initial values: $(e.msg)"))
            rethrow()
        end
    end
end

"Octave's cov(x') for the rows of x (variables): sequential sums, as Octave's cov."
function _octave_cov(x::AbstractMatrix{Float64})
    ns, cnt = size(x)
    mu = Vector{Float64}(undef, ns)
    for i in 1:ns
        s = 0.0
        for k in 1:cnt; s += x[i, k]; end
        mu[i] = s / cnt
    end
    xc = x .- mu
    C = Matrix{Float64}(undef, ns, ns)
    for j in 1:ns, i in 1:j
        s = 0.0
        @inbounds for k in 1:cnt; s += xc[i, k] * xc[j, k]; end
        C[i, j] = C[j, i] = s
    end
    C ./ (cnt - 1)
end

# The generator a likelihood evaluation inside an MCMC chain draws the initial-state simulation from (the chain's: Dynare's global stream); nothing outside chains.
const NL_ACTIVE_STREAM = Ref{Any}(nothing)

"""
`nonlinear_filter_initialization=2` (non_linear_dsge_likelihood.m): `simult(endo_steady_state, dr, M_, options_)` over 5000 periods
(pruned if `particle.pruning`; shocks `transpose(randn(nxs, 5000))*chol(Sigma_e)` drawn from the run's global random stream, which
the filter itself leaves alone: Dynare saves and restores the generator state around it), and the covariance of the state variables
over the periods 2001 to 5000. Throws `_NLReject` 202 when the simulation is not finite.
"""
function _nl_simulated_state_variance(est::Estimation, rf::NLReducedForm, dr)
    nl::NLSetup = est.options["nl"]
    r = NL_ACTIVE_STREAM[] === nothing ? dynare_rng(est.model) : NL_ACTIVE_STREAM[]
    V = _simulated_state_variance(dr, rf.Q, nl.order, nl.po.pruning, _nl_start_steady(est), nl.order_var[nl.k2[nl.mf0]], r,
                                  Int(est.model.info["maximum_lag"]); replicate=nl.po.replicate_dynare_bugs)
    V === nothing && throw(_NLReject(202, 0.1, "the simulated initial state contains NaN or Inf (info 202)"))
    V
end

"The covariance of the variables `cols` (declaration order) over periods 2001 to 5000 of a simulation from `y0`; `nothing` when it is not finite."
function _simulated_state_variance(dr, Q::Matrix{Float64}, order::Int, pruning::Bool, y0::Vector{Float64}, cols::Vector{Int}, r, maximum_lag::Int; replicate::Bool=false)
    periods = 5000
    iv = findall(!=(0), diag(Q))
    ex = zeros(periods, size(Q, 1))
    if !isempty(iv)
        U = octave_exact() ? ochol(Q[iv, iv]) : Matrix(cholesky(Symmetric(Q[iv, iv])).U)
        draws = permutedims(randn(r, length(iv), periods))
        ex[:, iv] .= octave_exact() ? omtimes(draws, U) : draws * U
    end
    maximum_lag == 0 && throw(EstimationError("nonlinear_filter_initialization=2: a model without lagged variables gives a simulation with fewer than 5000 periods (Dynare stops with an index error)"))
    y = simulate(dr, ex; order=order, pruning=pruning, y0=y0)
    ysim = permutedims(y[2001:5000, cols])                   # states x periods
    # Dynare: isnan || (isinf && ~pruning) (`particle-initialization-2-finite-check`)
    (any(isnan, ysim) || (any(isinf, ysim) && (!pruning || !dynare_bug("particle-initialization-2-finite-check", replicate)))) && return nothing
    Matrix{Float64}(_octave_cov(ysim))
end

"The random-number stream of one likelihood evaluation (reset at every evaluation, as Dynare's filters reseed with 'default')."
function _nl_stream(est::Estimation)
    nl::NLSetup = est.options["nl"]
    kind = nl.kind === nothing ? rng_kind(est.model) : nl.kind
    kind = kind isa AbstractString ? Symbol(kind) : kind
    if nl.po.filter_algorithm == "gmf" && kind == :octave
        # gaussian_mixture_filter.m does not reseed: it draws from the run's generators where they stand (non_linear_dsge_likelihood.m saves the state
        # before the filter and restores it after, so every evaluation starts from the same state)
        g = dynare_rng(est.model)
        g isa OctaveRNG && return OctaveStream(deepcopy(g))
    end
    make_stream(kind, nl.seed)
end

"""
    _nonlinear_dsge_likelihood(est, theta; bounds, with_lik) -> (fval, info, penalty, loglik, logprior, lik)

Dynare's `non_linear_dsge_likelihood` with the layout of `_dsge_likelihood`.
"""
# The last run of a nonlinear filter in this process, `(LIK, rf)` (diagnostics and tests; `nothing` before the first).
const _NL_LAST = Ref{Any}(nothing)
nl_last_run() = _NL_LAST[]

function _nonlinear_dsge_likelihood(est::Estimation, theta::AbstractVector; bounds=(est.lb, est.ub), with_lik=false, rf_out=nothing)
    o = est.options
    nl::NLSetup = o["nl"]
    theta = Float64.(theta)
    est.last_info = ""
    est.last_info_code = 0
    reject(info, pen, msg) = (est.last_info = msg; est.last_info_code = info; (Inf, info, pen, NaN, NaN, Float64[]))
    lb, ub = bounds
    if any(theta .< lb)
        k = findall(theta .< lb)
        return reject(41, sum(abs2, lb[k] - theta[k]), "below the lower bound (info 41)")
    end
    if any(theta .> ub)
        k = findall(theta .> ub)
        return reject(42, sum(abs2, theta[k] - ub[k]), "above the upper bound (info 42)")
    end
    Q, Hm = covariances(est, theta)
    if !isempty(est.groups.cx) && !_ispd(Q[est.Q_check, est.Q_check])
        return reject(43, _ispd_penalty(Q[est.Q_check, est.Q_check]), "covariance matrix of the structural shocks is not positive definite (info 43)")
    end
    if (!isempty(est.groups.cn) || !isempty(est.calibrated_cov_ME)) && !_ispd(Hm[est.H_check, est.H_check])
        return reject(44, _ispd_penalty(Hm[est.H_check, est.H_check]), "covariance matrix of the measurement errors is not positive definite (info 44)")
    end
    isempty(_endo_restrictions(est.model)) ||
        warn_once(est.model, "irf_calibration and moment_calibration: the restrictions are not imposed in an estimation at order > 1 (as in Dynare 7.2, which says nothing)")
    haskey(o, "enkf") && return _sim_nonlinear_likelihood(est, theta, with_lik)     # src/obc_sim_estimation.jl
    local rf
    try
        rf = _nl_reduced_form(est, theta, Q, Hm)
    catch e
        e isa _NLReject || rethrow()
        return reject(e.info, e.penalty, e.msg)
    end
    rf_out === nothing || (rf_out[] = rf)
    ext = o["nl_extensions"]::NLExtensions
    Y = ext.trends ? _nl_data(est, ext, o["nl_solved"][4]) : permutedims(est.data)
    start = Int(o["presample"]) + 1
    filter = NONLINEAR_FILTERS[nl.po.filter_algorithm]
    stream = _nl_stream(est)
    LIK, lik, cplx = try
        if nl.po.filter_algorithm == "cpf"
            filter(rf, Y, start, nl.po, stream; model_pruning=nl.model_pruning)
        else
            filter(rf, Y, start, nl.po, stream)
        end
    catch e
        e isa DimensionMismatch && throw(EstimationError("filter_algorithm=$(nl.po.filter_algorithm): the covariance matrix of the shocks or of the states has reduced rank, for instance " *
            "because a shock has no variance, and this filter needs full rank (Dynare 7.2 stops with a dimension error): take such shocks out, or use filter_algorithm=sis"))
        (e isa LinearAlgebra.SingularException || e isa LinearAlgebra.PosDefException || e isa LinearAlgebra.LAPACKException) &&
            throw(NonlinearFilterError("$(nl.po.filter_algorithm): $(sprint(showerror, e))"))
        rethrow()
    end
    o["nl_last"] = (LIK=LIK, rf=rf)                      # the last filter run (diagnostics, tests)
    _NL_LAST[] = o["nl_last"]
    haskey(o, "nl_record") && push!(o["nl_record"], LIK)   # est.options["nl_record"] = Float64[] records every filter run (tests)
    cplx && return reject(46, 0.1, "the likelihood is complex (info 46)")
    isnan(LIK) && return reject(45, 0.1, "the likelihood is NaN (info 45)")
    isinf(LIK) && return reject(50, 0.1, "the likelihood is Inf (info 50)")
    lnprior = logpdf(est.prior, theta)
    if isinf(lnprior) || isnan(lnprior)
        info = isnan(lnprior) ? 47 : 40
        est.last_info = "the prior density is zero, infinite or NaN (info $info)"
        est.last_info_code = info
        return Inf, info, 0.1, -LIK, lnprior, Float64[]
    end
    contrib = with_lik !== false ? lik[Int(o["presample"])+1:end] : Float64[]
    LIK - lnprior - _nl_endogenous_prior(est, theta), 0, 0.0, -LIK, lnprior, contrib
end

"""
    nonlinear_filter_likelihood(est, theta) -> (LIK, lik, rf)

The filter alone at `theta` (no prior, no bounds): minus the log likelihood from period presample+1, the log density of
every period and the reduced form used (`nothing` with `filter_algorithm = enkf`). Throws `EstimationError` when the point is rejected.
"""
function nonlinear_filter_likelihood(est::Estimation, theta::AbstractVector)
    Int(est.options["order"]) >= 2 && haskey(est.options, "nl") || throw(EstimationError("not a nonlinear-filter estimation"))
    nl::NLSetup = est.options["nl"]
    theta = Float64.(theta)
    if haskey(est.options, "enkf")                       # filter_algorithm = enkf has no particle reduced form
        res = try
            _sim_run_smooth_model(est, theta)
        catch e
            e isa _SimReject && throw(EstimationError(e.msg))
            rethrow()
        end
        return res.LIK, res.lik, nothing
    end
    Q, Hm = covariances(est, theta)
    rf = try
        _nl_reduced_form(est, theta, Q, Hm)
    catch e
        e isa _NLReject && throw(EstimationError("the model cannot be solved at theta: $(e.msg)"))
        rethrow()
    end
    filter = NONLINEAR_FILTERS[nl.po.filter_algorithm]
    kw = nl.po.filter_algorithm == "cpf" ? (; model_pruning=nl.model_pruning) : (;)
    ext = est.options["nl_extensions"]::NLExtensions
    Y = ext.trends ? _nl_data(est, ext, est.options["nl_solved"][4]) : permutedims(est.data)
    LIK, lik, _ = filter(rf, Y, Int(est.options["presample"]) + 1, nl.po, _nl_stream(est); kw...)
    LIK, lik, rf
end

# filter_algorithm = enkf (keyword or estimation option) or `options_.particle.enkf = true;` in the .mod file: move the choice and
# the enkf_* settings out of `raw`
function _nl_enkf_options!(m::Model, raw::Dict{String,Any})
    native = Dict{String,Any}()
    mp = get(m.matlab_options, "particle", nothing)
    if mp isa MStruct
        for (k, v) in _flat_options(mp)
            startswith(k, "enkf") && (native[k] = v)
        end
    end
    for k in collect(keys(raw))
        startswith(k, "particle.enkf") && (native[k[10:end]] = pop!(raw, k))
    end
    algo = haskey(raw, "filter_algorithm") ? string(_nl_unwrap1(raw["filter_algorithm"])) : nothing
    use = algo == "enkf" ||
          (algo === nothing && _nl_unwrap1(get(raw, "particle.filter_algorithm", "sis")) == "enkf") ||
          (algo === nothing && haskey(native, "enkf") && _sf_flag(native["enkf"], "particle.enkf"))
    given = Dict{String,Any}(k => pop!(raw, k) for k in collect(keys(raw)) if startswith(k, "enkf_"))
    if !use
        isempty(given) || throw(ArgumentError("$(join(sort(collect(keys(given))), ", ")): options of filter_algorithm='enkf'"))
        any(k -> k != "enkf", keys(native)) && throw(ArgumentError("options_.particle.enkf_*: options of filter_algorithm='enkf'"))
        return nothing
    end
    delete!(raw, "filter_algorithm"); delete!(raw, "particle.filter_algorithm")
    delete!(native, "enkf")
    s = enkf_settings(merge(native, given), "enkf_")
    s.burnin == 0 || throw(ArgumentError("enkf_burnin: an option of models with occasionally binding constraints (obc_enkf_burnin); a smooth model starts from its simulated unconditional distribution"))
    s.guided_start || throw(ArgumentError("enkf_guided_start: an option of models with occasionally binding constraints (obc_enkf_guided_start)"))
    s.initial_scale == 1 || throw(ArgumentError("enkf_initial_scale: an option of models with occasionally binding constraints (obc_enkf_initial_scale)"))
    s
end

"The last initial check's parameters and value: with random draws in the filter's start a second evaluation is another number (Dynare stores this one with `options_.debug`)."
const _NL_INITIAL = Ref{Any}(nothing)

"The checks of `initial_estimation_checks.m` for a nonlinear filter."
function _initial_checks_nonlinear(est::Estimation)
    m = est.model
    # the measurement-error variances at the initial values (estimated or calibrated)
    _, Hm = covariances(est, est.x0)
    if haskey(est.options, "enkf")                      # the ensemble filter needs no measurement error
    elseif !any(!iszero, Hm)
        throw(EstimationError("initial_estimation_checks:: particle filtering requires measurement error on the observables"))
    elseif count(>(0), diag(Hm)) < length(est.varobs)
        throw(EstimationError("initial_estimation_checks:: particle filtering requires as many measurement errors as observed variables"))
    elseif !_ispd(Hm)
        throw(EstimationError("initial_estimation_checks:: the measurement error matrix must be positive definite"))
    end
    fval, info, = _nonlinear_dsge_likelihood(est, est.x0; bounds=(fill(-Inf, est.n), fill(Inf, est.n)))
    _NL_INITIAL[] = (copy(est.x0), Float64(fval))
    if info == 45
        throw(EstimationError("The initial value of the likelihood is NaN"))
    elseif info == 46
        throw(EstimationError("The initial value of the likelihood is complex"))
    elseif info > 0
        if info in (3, 4, 5)
            ev = try
                first_order(m; params=model_params(est, est.x0), qz_criterium=est.options["qz_criterium"]).eigenvalues
            catch e
                e isa BlanchardKahnError ? e.eigenvalues : ComplexF64[]
            end
            any(abs.(1 .- abs.(ev)) .< abs(est.options["qz_criterium"] - 1)) &&
                throw(EstimationError("Your model has at least one unit root and you are using a nonlinear filter. Please set nonlinear_filter_initialization=3."))
        end
    end
    nothing
end

const _PARTICLE_ALGORITHMS = Dict("sis" => "sequential_importance_particle_filter", "apf" => "auxiliary_particle_filter", "gf" => "gaussian_filter",
    "gmf" => "gaussian_mixture_filter", "cpf" => "conditional_particle_filter", "nlkf" => "nonlinear_kalman_filter")

"""
`options_.particle` as `check_particle_filter_options.m` leaves it (the fields of default_option_values.m with the statement's
values, and `algorithm`), for the MATLAB lines of a .mod file that read it after an `estimation` statement.
"""
function _particle_struct(po::ParticleOptions)
    flags(names, on) = (s = MStruct(); for n in names; s[n] = n == on; end; s)
    P = MStruct()
    P.status = true
    P.initialization = Float64(po.initialization)
    P.initial_state_prior_std = po.initial_state_prior_std
    P.number_of_particles = Float64(po.number_of_particles)
    P.smolyak_accuracy = 3.0
    P.pruning = po.pruning
    P.approximation_method = "unscented"
    u = MStruct(); u.alpha = po.unscented_alpha; u.beta = po.unscented_beta; u.kappa = po.unscented_kappa
    P.unscented = u
    r = MStruct()
    r.status = flags(["systematic", "none", "generic"], po.resampling)
    po.resampling == "generic and none" && (r.status.none = true; r.status.generic = true)
    r.threshold = po.resampling_threshold
    r.method = flags(["kitagawa", "smooth", "stratified"], po.resampling_method)
    r.number_of_partitions = 200.0
    P.resampling = r
    P.filter_algorithm = po.filter_algorithm
    P.proposal_approximation = flags(["cubature", "unscented", "montecarlo"], po.proposal_approximation)
    P.distribution_approximation = flags(["cubature", "unscented", "montecarlo"], po.distribution_approximation)
    P.mixture_state_variables = Float64(po.mixture_state_variables)
    P.mixture_structural_shocks = Float64(po.mixture_structural_shocks)
    P.mixture_measurement_shocks = Float64(po.mixture_measurement_shocks)
    P.cpf_weights_method = flags(["amisanotristani", "murrayjonesparslow"], po.cpf_weights)
    P.particle_filter_options = ""
    P.algorithm = get(_PARTICLE_ALGORITHMS, po.filter_algorithm, "Ensemble Kalman Filter")          # enkf is not Dynare's
    P
end

"`options_.threads` (default_option_values.m, one thread everywhere)."
function _threads_struct()
    T = MStruct()
    k = MStruct(); k.sparse_hessian_times_B_kronecker_C = 1.0
    T.kronecker = k
    for n in ("local_state_space_iteration_2", "local_state_space_iteration_3", "local_state_space_iteration_k", "perfect_foresight_problem",
              "perfect_foresight_block_problem", "k_order_perturbation", "pardiso")
        T[n] = 1.0
    end
    T
end
