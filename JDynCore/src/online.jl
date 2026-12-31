# The online particle sampler of Liu and West (2001) (`posterior_sampling_method='online'`): port of pydyn/online.py, itself a port of Dynare 7.2's
# matlab/estimation/online/online_auxiliary_filter.m and matlab/nonlinear-filters/solve_model_for_online_filter.m.
#
# One cloud of particles carries states and parameters together and goes through the sample once, one observation at a time. The final cloud of
# parameters stands for the posterior. It is an approximation whose error does not vanish as the sample grows and is not measured by anything
# the run reports: docs/ONLINE.md says why its results need care.
#
# Dynare's faults corrected here (src/dynare_bugs.jl): online-student-weights, online-resampling-threshold, online-pruning-states-stuck,
# online-percentile-index, online-subplot-grid.

"""
Result of the online sampler. `particles` (particles x parameters) is `param'` of Dynare's `<dname>/online/parameters_particles_final.mat`; `mean`, `median`,
`std`, `lower` and `upper` (parameters x periods) are the trajectories Dynare prints and plots (95% limits); `history[t]` the parameters x particles cloud after
period t; `frozen_at` the period after which the covariance of the parameter step stopped moving (0: never; only with `replicate_dynare_bugs`).
"""
struct OnlineResult
    method::String
    particles::Matrix{Float64}
    names::Vector{String}
    mean::Matrix{Float64}
    median::Matrix{Float64}
    std::Matrix{Float64}
    lower::Matrix{Float64}
    upper::Matrix{Float64}
    history::Vector{Matrix{Float64}}
    weights::Vector{Float64}
    frozen_at::Int
    rng::Any
end

function as_mcmc(r::OnlineResult)
    n = size(r.particles, 1)
    MCMCResult(reshape(copy(r.particles), 1, n, :), fill(NaN, 1, n), [NaN], r.names, r.particles[1:1, :], 0.0, trues(1, n), nothing,
               Dict{Symbol,Any}(:method => r.method, :issmc => true, :result => r))
end
_sampler_mean_variance(r::OnlineResult) = _particle_mean_variance(permutedims(r.particles), size(r.particles, 1))

"What the k-order MEX files of order 3 need: dr, M_, options_ and the unfolded tensors."
struct KOrderForm
    dr::Dict{String,Any}
    M::Dict{String,Any}
    options::Dict{String,Any}
    udr::Dict{String,Any}
end

"The model at a parameter vector: the reduced form, its transition (order 2) or k-order form (order 3), and the parameters of the model."
struct OnlineModel
    rf::NLReducedForm
    tr::Union{Nothing,Transition}
    korder::Union{Nothing,KOrderForm,Tuple{PolynomialRule,Vector{Float64}}}      # Octave mode: the arguments of the MEX file; default: the rule and the steady state of its rows
    dr::Dict{String,Any}
    params::Vector{Float64}
end

"`solve_model_for_online_filter.m`."
mutable struct OnlineSolver
    est::Estimation
    order::Int
    lb::Vector{Float64}
    ub::Vector{Float64}
    k2::Vector{Int}
    mf0::Vector{Int}
    mf1::Vector{Int}
    order_var::Vector{Int}
    ext::NLExtensions
    last_error::String
end
function OnlineSolver(est::Estimation, order::Int, lb, ub, ext::NLExtensions)
    k2, mf0, mf1, order_var = _restricted_positions(est)
    OnlineSolver(est, order, lb, ub, k2, mf0, mf1, order_var, ext, "")
end

"""
The model at `theta`, or `nothing` where Dynare's `info(1)` is not zero (`last_error` says why). `t`: the period, whose shock variances are used
with `heteroskedastic_filter` (0: the normal ones).
"""
function online_model(s::OnlineSolver, theta::AbstractVector{Float64}, t::Int=0)::Union{Nothing,OnlineModel}
    est, m = s.est, s.est.model
    no(msg) = (s.last_error = msg; nothing)
    (any(theta .< s.lb) || any(theta .> s.ub)) && return no("a parameter is outside its bounds")
    Q, H = covariances(est, theta)
    (!isempty(est.groups.cx) && !_ispd(Q[est.Q_check, est.Q_check])) && return no("the covariance matrix of the shocks is not positive definite")
    ((!isempty(est.groups.cn) || !isempty(est.calibrated_cov_ME)) && !_ispd(H[est.H_check, est.H_check])) &&
        return no("the covariance matrix of the measurement errors is not positive definite")
    local ys, params, dr
    Qt = Q
    try
        ys, params = steady_state(m; params=model_params(est, theta))
        ys, params = Vector{Float64}(ys), Vector{Float64}(params)
        (t > 0 && s.ext.shocks !== nothing) && (Qt = shock_covariance(Q, s.ext.shocks, t))
        dr = s.order == 1 ? as_dr(first_order(m; ys=ys, params=params, qz_criterium=est.options["qz_criterium"])) :
             solve_decision_rule(m, s.order; kos=(s.order >= 3 || get(est.options, "k_order_solver", false) == true), ys=ys, params=params, pruning=false,
                                 loglinear=false, qz_criterium=est.options["qz_criterium"], Sigma_e=s.ext.permanent ? Qt : Q)
    catch e
        e isa Union{SteadyStateError,BlanchardKahnError,KOrderError} && return no(e.msg)
        e isa Union{DomainError,LinearAlgebra.SingularException,LinearAlgebra.LAPACKException} && return no(sprint(showerror, e))
        rethrow()
    end
    k2 = s.k2
    G(nm) = Matrix{Float64}(dr[nm][k2, :])
    ghx, ghu = G("ghx"), G("ghu")
    yss = ys[s.order_var[k2]]
    (all(isfinite, ghx) && all(isfinite, ghu) && all(isfinite, yss)) || return no("the decision rule contains NaN or Inf")
    ns, ne = size(ghx, 2), size(ghu, 2)
    z = zeros(0, 0)
    if s.order == 2
        ghs2 = Vector{Float64}(vec(dr["ghs2"])[k2])
        rf = NLReducedForm(ghx, ghu, G("ghxx"), G("ghuu"), G("ghxu"), ghs2, yss, yss .+ 0.5 .* ghs2, yss[s.mf0], s.mf0, s.mf1, Qt, H, Float64[], z)
        return OnlineModel(rf, Transition(rf, 1), nothing, dr, params)
    end
    rf = NLReducedForm(ghx, ghu, z, z, z, zeros(length(k2)), yss, yss, yss[s.mf0], s.mf0, s.mf1, Qt, H, Float64[], z)
    s.order == 1 && return OnlineModel(rf, nothing, nothing, dr, params)
    OnlineModel(rf, nothing, _korder_form(m, dr, ys, k2, s.order), dr, params)
end

"`ReducedForm.dr` and `udr = folded_to_unfolded_dr(dr, M_, options_)` for local_state_space_iteration_k."
function _korder_form(m::Model, dr, ys::Vector{Float64}, k2::Vector{Int}, order::Int)
    order_var, _, c = dr_ordering(m.lead_lag_incidence)
    octave_exact() || return (PolynomialRule(dr, order, c.npred + c.nboth + m.n_exo; rows=k2), ys[order_var[k2]])
    M = Dict{String,Any}("nstatic" => Float64(c.nstatic), "npred" => Float64(c.npred), "nboth" => Float64(c.nboth), "nfwrd" => Float64(c.nfwrd),
                         "exo_nbr" => Float64(m.n_exo))
    opt = Dict{String,Any}("order" => Float64(order), "threads" => Dict{String,Any}("local_state_space_iteration_k" => 1.0))
    g = Dict{String,Any}("g_$i" => reshape(Matrix{Float64}(dr["g_$i"]), m.n_endo, :) for i in 0:order)
    udr = mex_call("folded_to_unfolded_dr", 1, g, M, Dict{String,Any}("order" => Float64(order)))[1]
    KOrderForm(Dict{String,Any}("order_var" => Float64.(order_var), "ys" => ys, "restrict_var_list" => Float64.(k2)), M, opt, udr)
end

_omul(A, B; ta::Bool=false, tb::Bool=false) = octave_exact() ? omtimes(A, B; ta=ta, tb=tb) : (ta ? A' : A) * (tb ? B' : B)

"One particle one period forward: the restricted variables (levels). `xp`: the pruned state (order 2 with pruning), whose next value is then in `om.tr.pr`."
function _online_move(om::OnlineModel, x::Vector{Float64}, xp::Union{Nothing,Vector{Float64}}, eps::Vector{Float64})::Vector{Float64}
    rf = om.rf
    if om.korder !== nothing
        k = om.korder
        if k isa Tuple
            p, yss = k
            return p.c .+ yss .+ p.G * _monomials!(Vector{Float64}(undef, p.s.len), p.s, vcat(x .- rf.state_variables_steady_state, eps))
        end
        yhat = reshape(x .- rf.state_variables_steady_state, :, 1)
        return vec(mex_call("local_state_space_iteration_k", 1, yhat, reshape(eps, :, 1), k.dr, k.M, k.options, k.udr)[1])
    elseif om.tr === nothing
        y = rf.constant .+ vec(_omul(rf.ghx, x .- rf.state_variables_steady_state))
        return any(!=(0), eps) ? y .+ vec(_omul(rf.ghu, eps)) : y
    end
    copy(vec(iterate_law_of_motion!(om.tr, reshape(x, :, 1), reshape(eps, :, 1), xp === nothing ? nothing : reshape(xp, :, 1))))
end

"`sum(e.*(H\\e), 1)`."
_online_quad(H::Matrix{Float64}, e::Vector{Float64}) = _sdot(e, octave_exact() ? vec(omldivide(H, e)) : H \ e)
_online_det(H::Matrix{Float64}) = octave_exact() && size(H, 1) <= _OLA_KMAX ? octave_inv_det_rcond(H, false)[2] : det(H)

function _online_chol(A::Matrix{Float64}, what::AbstractString)
    U = _chol_upper(A)
    U === nothing && throw(EstimationError("online: chol: input matrix must be positive definite ($what)"))
    Matrix(U')
end

function _online_kitagawa(w::Vector{Float64}, noise::Float64)
    s = 0.0
    for v in w; s += v; end
    n = length(w)
    s >= (n - 1 + noise) * (1.0 / n) || throw(EstimationError("online: kitagawa: index out of bound (the weights do not add up to one: all of them are zero, or not finite)"))
    kitagawa(w, noise)
end

"`options_.particle.initialization`: the variance of the initial states (their mean is the steady state at every order, or the state of a filter_initial_state block)."
function _online_initial_variance(s::OnlineSolver, om::OnlineModel, po::ParticleOptions, r)
    rf, o = om.rf, s.est.options
    n = length(s.mf0)
    po.initialization == 3 && return po.initial_state_prior_std .* Matrix{Float64}(I, n, n)
    if po.initialization == 2
        V = _simulated_state_variance(om.dr, rf.Q, s.order, po.pruning && s.order > 1, Vector{Float64}(vec(om.dr["ys"])), s.order_var[s.k2[s.mf0]], r,
                                      Int(s.est.model.info["maximum_lag"]))
        V === nothing && throw(EstimationError("online: the simulated initial state contains NaN or Inf (info 202)"))
        return V
    end
    A = zeros(length(s.k2), length(s.k2))
    A[:, s.mf0] = rf.ghx
    V = lyapunov_symm(A, _omul(_omul(rf.ghu, rf.Q), rf.ghu; tb=true); qz_criterium=o["qz_criterium"], complex_threshold=o["lyapunov_complex_threshold"])[1]
    Matrix{Float64}(V[s.mf0, s.mf0])
end

"""
    online_filter(est; sampler_options, seed, rng, verbose) -> OnlineResult

The sampler on the data of `est`, at the order of `est`. `est.x0` sets the distribution of the initial states. Dynare sets its generators to
the 'default' seed (0) here whatever options_.DynareRandomStreams.seed says; `seed` gives another one.
"""
function online_filter(est::Estimation; sampler_options=nothing, seed=nothing, rng=nothing, verbose::Bool=false)
    spec = sampler_options === nothing ? get(est.options, "posterior_sampler_options", nothing) : sampler_options
    fields = sampler_options === nothing ? get(est.options, "posterior_sampler_fields", Pair{String,Any}[]) : Pair{String,Any}[]
    opts = JDynCore.sampler_options(ONLINE, spec; fields=fields)
    kind = _mcmc_kind(est, rng)
    s0 = seed === nothing ? 0 : Int(seed)
    _online(est, opts, kind == :octave ? OctaveRNG(s0) : Random.Xoshiro(s0), verbose)
end

function _online(est::Estimation, opts, r, verbose::Bool)
    o = est.options
    order = Int(o["order"])
    order == 1 && o["loglinear"] && throw(EstimationError("online: loglinear is not supported (Dynare's filter takes the decision rule in logs and the steady state in levels)"))
    po::ParticleOptions = haskey(o, "nl") ? (o["nl"]::NLSetup).po : get(ParticleOptions, o, "online_particle")
    haskey(o, "enkf") && throw(EstimationError("online: the sampler has its own filter; filter_algorithm = enkf cannot be combined with it"))
    pruning = po.pruning && order > 1
    N, delta = Int(opts["particles"]), Float64(opts["liu_west_delta"])
    tries, second = Int(opts["liu_west_max_resampling_tries"]), _est_flag(opts["second_resampling"])
    o["prefilter"] != 0 && order > 1 && throw(EstimationError("initial_estimation_checks:: particle filtering does not support the prefilter option"))
    Y = permutedims(est.data)
    any(isnan, Y) && throw(EstimationError("online: the data have missing observations; Dynare 7.2's filter does not handle them"))
    ext = get(() -> nl_extensions(est, order; online=true), o, "nl_extensions")::NLExtensions
    lb, ub = prior_bounds(est.prior, o["prior_trunc"])
    s = OnlineSolver(est, order, lb, ub, ext)
    om0 = online_model(s, Vector{Float64}(est.x0))
    om0 === nothing && throw(EstimationError("online: the model cannot be solved at the initial parameters: $(s.last_error)"))
    npar, T, q = est.n, size(Y, 2), size(om0.rf.Q, 1)
    S = _online_chol(_online_initial_variance(s, om0, po, r), "the variance of the initial states")
    X = _omul(S, randn(r, size(S, 2), N)) .+ om0.rf.state_variables_steady_state
    if _has_initial_state_block(est.model)                                 # filter_initial_state: the mean of the initial distribution
        a0 = _fis_state(est.model, dr_ordering(est.model.lead_lag_incidence)[2], Vector{Float64}(vec(om0.dr["ys"])), om0.params, false)[s.order_var[s.k2[s.mf0]]]
        all(iszero, a0) || dynare_bug("initial-state-block-ignored", _est_flag(get(o, "replicate_dynare_bugs", false)) || _model_replicate_bugs(est.model)) || (X .+= a0)
    end
    Xp = pruning && order == 2 ? copy(X) : nothing
    # the parameter particles
    xparam = Matrix{Float64}(undef, npar, N)
    for i in 1:N
        while true
            cand = prior_draw(est.prior, lb, ub, r)
            online_model(s, cand) === nothing && continue
            xparam[:, i] = cand
            break
        end
    end
    weights = fill(1.0 / N, N)
    if ext.endogenous_prior                            # drawn from the declared prior: weighted by the endogenous one
        lw = Float64[_nl_endogenous_prior(est, xparam[:, i]) for i in 1:N]
        top = maximum(lw)
        isfinite(top) || throw(EstimationError("online: the endogenous prior is not finite at any particle drawn from the prior"))
        weights = exp.(lw .- top)
        weights ./= _ssum(weights)
    end
    _online_run!(s, Y, X, Xp, xparam, weights, r, delta, tries, second, po.resampling_threshold, q, copy(est.names), verbose)
end

const _COLLAPSED = "the particles have collapsed to (almost) one point. Use more particles, or another sampler; docs/ONLINE.md, \"When the particles collapse\""
"Stops when the cloud of a parameter has shrunk to a millionth of its spread at the start: no sample tells that much, a few particles have taken all the weight."
_online_collapsed(sigma, first_sd::Vector{Float64}, t::Int) =
    all(k -> sqrt(sigma[k, k]) > 1e-6 * first_sd[k], eachindex(first_sd)) || throw(EstimationError("online: in period $t " * _COLLAPSED))

"""
Warns, and returns whether it did, where the weights of period `t` leave no more particles that count, 1/sum(w^2), than there are parameters: the covariance matrix of
the next parameter step then rests on too few points. The run goes on.
"""
function _online_few_particles(weights::Vector{Float64}, npar::Int, t::Int)
    e = neff(weights)
    e > npar && return false
    @warn "online: in period $t a few particles have nearly all the weight: the effective number of particles is $(round(e; sigdigits=2)), for $npar estimated parameters " *
          "($(length(weights)) particles). The run goes on, but the posterior that it reports can be much too narrow and off-centre, and later periods can be affected too (this " *
          "is said once). More particles help (posterior_sampler_options), or another sampler: docs/ONLINE.md, \"When the particles collapse\"." _group = :online_particles
    true
end

function _online_run!(s::OnlineSolver, Y::Matrix{Float64}, X::Matrix{Float64}, Xp::Union{Nothing,Matrix{Float64}}, xparam::Matrix{Float64},
                      weights::Vector{Float64}, r, delta::Float64, tries::Int, second::Bool, threshold::Float64, q::Int, names, verbose::Bool)
    npar, N = size(xparam)
    T = size(Y, 2)
    rep = _est_flag(get(s.est.options, "replicate_dynare_bugs", false)) || _model_replicate_bugs(s.est.model)
    squared = dynare_bug("online-student-weights", rep)
    stuck = Xp !== nothing && dynare_bug("online-pruning-states-stuck", rep)
    mf0, mf1 = s.mf0, s.mf1
    a = (3 * delta - 1) / (2 * delta)
    b2 = 1 - a * a
    const_lik = _glog(2 * pi) * length(mf1)
    cst = _gexp(_glgamma(2.0) - _glgamma(1.5))
    mean_t, med_t, std_t, lo_t, up_t = (zeros(npar, T) for _ in 1:5)
    history = Matrix{Float64}[]
    chol_sigma, first_sd = zeros(npar, npar), zeros(npar)
    update, frozen, warned = true, 0, rep                                  # (warned: about too few effective particles; not with Dynare's bugs reproduced)
    noshock = zeros(q)
    tau, wt = zeros(N), zeros(N)
    param = xparam
    column(::Nothing, i) = nothing
    column(A, i) = A[:, i]
    for t in 1:T
        y = Y[:, t]
        observed(om) = s.ext.trends ? y .- _trend(s.est, om.params, s.est.nobs)[:, t] : y
        m_bar = vec(_omul(xparam, weights))
        temp = xparam .- m_bar
        if update
            sigma = _omul(weights' .* temp, temp; tb=true)
            chol_sigma = _online_chol(b2 .* sigma, "the covariance of the parameter particles: in period $t " * _COLLAPSED)
            # rounding often lets a cloud of one point through chol: its standard deviations would be reported as 1e-14
            t == 1 && (first_sd = sqrt.(diag(sigma)))
            rep || _online_collapsed(sigma, first_sd, t)
        end
        fore = (1 - a) .* m_bar .+ a .* xparam
        for i in 1:N                                                       # prediction without shocks
            tau[i] = squared ? 0.0 : -Inf                                  # corrected: in logarithms
            om = online_model(s, fore[:, i], t)
            om === nothing && continue
            e = observed(om) .- _online_move(om, X[:, i], column(Xp, i), noshock)[mf1]
            if squared
                z = _online_quad(om.rf.H, e)
                tau[i] = weights[i] * (cst / (sqrt(3 * pi) * _gpow(1 + _gpow(z, 2.0) / 3, 2.0)) + 1e-99)
            elseif weights[i] > 0                                          # as the corrected auxiliary particle filter
                L = _online_chol(_first_stage_scale(om.rf, om.rf.H), "the scale of the first stage")
                tau[i] = log(weights[i]) + student_log_density!(zeros(1), reshape(e, :, 1), L, 3.0)[1]
            end
        end
        if !squared
            top = maximum(tau)
            isfinite(top) || throw(EstimationError("online: period $t: the model cannot be solved at any particle of the first stage"))
            tau .= exp.(tau .- top)
        end
        tau ./= _ssum(tau)
        idx = _online_kitagawa(tau, rand(r))
        X = X[:, idx]
        xparam = fore[:, idx]
        Xp === nothing || (Xp = Xp[:, idx])
        stage1 = weights[idx] ./ tau[idx]
        for i in 1:N                                                       # new parameters, states and weights
            wt[i] = 0.0
            count_, solved = 0, false
            while !solved && count_ < tries
                count_ += 1
                cand = xparam[:, i] .+ vec(_omul(chol_sigma, _nrand(r, npar)))
                (all(cand .>= s.lb) && all(cand .<= s.ub)) || continue
                om = online_model(s, cand, t)
                om === nothing && continue
                solved = true
                xparam[:, i] = cand
                L = s.ext.shocks === nothing ? _online_chol(om.rf.Q, "the covariance of the shocks") : _shock_root(om.rf.Q)
                eps = vec(_omul(L, _nrand(r, q)))
                tmp = _online_move(om, X[:, i], column(Xp, i), eps)
                X[:, i] = tmp[mf0]
                (Xp === nothing || stuck) || (Xp[:, i] = om.tr.pr[mf0, 1])
                e = observed(om) .- tmp[mf1]
                wt[i] = stage1[i] * _gexp(-0.5 * (const_lik + _glog(_online_det(om.rf.H)) + _online_quad(om.rf.H, e)))
            end
            count_ == tries &&                                             # (Dynare stops even when the last try succeeded)
                throw(EstimationError("Liu & West online filter: unable to solve the model in $tries tries. The last error message was: $(s.last_error)"))
        end
        total = _ssum(wt)
        (total > 0 && isfinite(total)) ||
            throw(EstimationError("online: the weights of period $t are all zero (or not finite): no particle is compatible with the observation. Use more particles or larger measurement errors."))
        weights = wt ./ total
        warned = warned || _online_few_particles(weights, npar, t)         # (before `second_resampling` makes them equal)
        # Liu and West compute the variance of the kernel anew in every period; Dynare stops once neff is below threshold * periods
        if update && t < T && neff(weights) < threshold * T && dynare_bug("online-resampling-threshold", rep)
            update, frozen = false, t
        end
        if second
            idx = _online_kitagawa(weights, rand(r))
            X = X[:, idx]
            Xp === nothing || (Xp = Xp[:, idx])
            xparam = xparam[:, idx]
            fill!(weights, 1.0 / N)
            _online_equal_moments!(view(mean_t, :, t), view(std_t, :, t), view(lo_t, :, t), view(med_t, :, t), view(up_t, :, t), xparam, rep)
            t == T && (param = xparam)
        else
            _online_weighted_moments!(view(mean_t, :, t), view(std_t, :, t), view(lo_t, :, t), view(med_t, :, t), view(up_t, :, t), xparam, weights)
            t == T && (param = xparam[:, _online_kitagawa(weights, rand(r))])
        end
        push!(history, copy(xparam))
        rep || t < T || _online_collapsed(Diagonal(std_t[:, t] .^ 2), first_sd, t)
        if verbose
            @info "Subsample with the first $t observations"
            for k in 1:npar
                println(@sprintf("  %-20s %10.6f %10.6f %10.6f", names[k], lo_t[k, t], mean_t[k, t], up_t[k, t]))
            end
        end
    end
    OnlineResult(ONLINE, permutedims(param), names, mean_t, med_t, std_t, lo_t, up_t, history, weights, frozen, r)
end

"The moments after a second resampling: equal weights; the limits are the first order statistics at or above p times the number of particles, which Dynare needs to be an integer."
function _online_equal_moments!(mu, sd, lo, med, up, x::Matrix{Float64}, rep::Bool)
    npar, N = size(x)
    for k in 1:npar; mu[k] = _ssum(view(x, k, :)) / N; end
    D = x .- mu
    V = (octave_exact() ? omtimes(D, D; tb=true, same=true) : D * D') ./ (N - 1)
    pos = map((0.025, 0.5, 0.975)) do p
        k = p * N
        isinteger(k) || !dynare_bug("online-percentile-index", rep) || throw(EstimationError("online: index ($k): subscripts must be integers. Dynare 7.2 with second_resampling needs `particles` to be a multiple of 40"))
        max(ceil(Int, k - 1e-9), 1)
    end
    for k in 1:npar
        sd[k] = sqrt(V[k, k])
        v = sort(x[k, :])
        lo[k], med[k], up[k] = v[pos[1]], v[pos[2]], v[pos[3]]
    end
end

function _online_weighted_moments!(mu, sd, lo, med, up, x::Matrix{Float64}, w::Vector{Float64})
    npar, N = size(x)
    mu .= vec(_omul(x, w))
    D = x .- mu
    V = _omul(D, D .* w'; tb=true)
    for k in 1:npar
        sd[k] = sqrt(V[k, k])
        at = sortperm(view(x, k, :); alg=MergeSort)
        cw = 0.0
        passed = 0
        for j in 1:N
            cw += w[at[j]]
            v = x[k, at[j]]
            passed == 0 && cw >= 0.025 && (lo[k] = v; passed = 1)
            passed == 1 && cw >= 0.5 && (med[k] = v; passed = 2)
            passed == 2 && cw >= 0.975 && (up[k] = v; passed = 3)
            passed == 3 && break
        end
    end
end

"`<dname>/online/parameters_particles-<t>.mat` and `parameters_particles_final.mat`."
function _write_sampler_files(m::Model, r::OnlineResult)
    dir = output_folder(m, "online")
    mkpath(dir)
    for (t, x) in enumerate(r.history)
        mat_write(joinpath(dir, "parameters_particles-$t.mat"), Dict{String,Any}("xparam" => x))
    end
    mat_write(joinpath(dir, "parameters_particles_final.mat"), Dict{String,Any}("param" => permutedims(r.particles)))
    nothing
end

"The rows and columns of the figure; Dynare's grid is too small for 3, 7, 8, 13, ... parameters, and Dynare draws the figure whatever `nograph` says."
function _online_grid(npar::Int, rep::Bool)
    nr, nc = ceil(Int, sqrt(npar)), floor(Int, sqrt(npar))
    nr * nc < npar || return nr, nc
    dynare_bug("online-subplot-grid", rep) &&
        throw(EstimationError("online: subplot: INDEX value out of range. Dynare 7.2's figure of the online sampler has a grid of $nr x $nc panels for $npar parameters and stops here, also with nograph"))
    nr, cld(npar, nr)
end

"The figure of the trajectories (online_auxiliary_filter.m): the mean of each parameter and the band with 95% of the particles."
function online_trajectory_figure(est::Estimation, r::OnlineResult)
    npar, T = size(r.mean)
    nr, nc = _online_grid(npar, _model_replicate_bugs(est.model))
    panels = [Panel(dynare_parameter_name(est, k), [Curve(1:T, r.lower[k, :]; kind=:band, y2=r.upper[k, :], color="#e6e6e6"), Curve(1:T, r.mean[k, :]; color="#000000")])
              for k in 1:npar]
    Figure(string(est.model.name, "_param_traj1"), "Parameters Trajectories", nr, nc, panels)
end
