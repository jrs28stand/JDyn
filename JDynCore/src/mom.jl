# This file is part of JDyn.
#
# It follows matlab/+mom/*.m of Dynare 7.2 (Copyright (C) 2020-2026 Dynare Team, GPL-3.0-or-later; Willi Mutschler, Johannes Pfeifer) and
# pydyn/mom.py, its translation in pydyn (GPL-3.0-or-later); modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
# the GNU General Public License (file LICENSE) for details.
#
# Method of moments estimation: the numbers of Dynare's `+mom` toolbox (GMM, SMM and IRF matching).
#
#   here                                 m-file
#   MomProblem, _mom_objective           mom.objective_function (and what dynare_minimize_objective, posterior_sampler and mode_check need of it)
#   matched_irfs_blocks                  mom.matched_irfs_blocks
#   matched_moments_block                mom.matched_moments_block
#   mom_data_moments                     mom.get_data_moments
#   optimal_weighting_matrix             mom.optimal_weighting_matrix
#   laplace_prior                        mom.transform_prior_to_laplace_prior
#   mom_standard_errors, mom_j_test      mom.standard_errors, mom.Jtest
#
# The statement `method_of_moments` (mom.run with its options, results, files and figures) is in mom_run.jl. An `Estimation` whose options hold a
# `MomProblem` under "mom" has mom.objective_function as its objective, so the optimisers, samplers and posterior statistics are those of estimation.

"An `error()` of the toolbox; the text is Dynare's."
_mom_error(msg) = throw(EstimationError(msg))
const _MOM_E = "method_of_moments: "

# ---------------------------------------------------------------------------------------------------- small linear algebra
_mom_mul(a::Matrix{Float64}, b::Matrix{Float64}) = octave_exact() ? omtimes(a, b) : a * b
_mom_mulv(a::Matrix{Float64}, b::Vector{Float64}) = octave_exact() ? vec(omtimes(a, reshape(b, :, 1))) : a * b
_mom_dot(a::Vector{Float64}, b::Vector{Float64}) = octave_exact() ? _sqdot(a, b) : dot(a, b)
"`a\\eye(n)`"
function _mom_inverse(a::Matrix{Float64})
    n = size(a, 1)
    octave_exact() && return Matrix{Float64}(reshape(omldivide(a, Matrix{Float64}(I, n, n)), n, n))
    F = lu(a; check=false)
    issuccess(F) ? F \ Matrix{Float64}(I, n, n) : fill(Inf, n, n)
end
"`chol(a)`: the upper factor, or `nothing` where Octave's `chol` stops."
function _mom_chol(a::AbstractMatrix)
    a = Matrix{Float64}(a)
    if octave_exact()
        r, flag = _rpotrf(Matrix(UpperTriangular(a)), 'U')
        return flag != 0 ? nothing : Matrix(UpperTriangular(r))
    end
    all(isfinite, a) || return nothing
    F = cholesky(Symmetric(a); check=false)
    issuccess(F) ? Matrix(F.U) : nothing
end

# ---------------------------------------------------------------------------------------------------- the blocks
"""
    matched_irfs_blocks(matched_irfs, matched_irfs_weights, varobs_id, exo_nbr, endo_names, exo_names; replicate=false)
        -> (data_irfs, weight_mat, irf_index, max_irf_horizon)

`matched_irfs`: a vector of `(variable, shock, rows)`, `rows` a vector of `(periods, values, weights)`; `matched_irfs_weights`: a vector of `(var1, periods1,
shock1, var2, periods2, shock2, values)`. `irf_index` counts column by column in the array (horizon, observed variable, shock).
"""
function matched_irfs_blocks(matched_irfs, matched_irfs_weights, varobs_id::Vector{Int}, exo_nbr::Int, endo_names, exo_names; replicate::Bool=false)
    err = _MOM_E
    T = Int(maximum(maximum(p) for (_, _, rows) in matched_irfs for (p, _, _) in rows))
    nobs = length(varobs_id)
    data = fill(NaN, T, nobs, exo_nbr)
    weight = Dict{Tuple{Int,Int},Float64}()
    function position(period, obs, shock)
        (isinteger(period) && period >= 1) || _mom_error("$(err)the 'periods' of matched_irfs must be positive integers")
        Int(period) + T * (obs - 1 + nobs * (shock - 1))
    end
    find(names, v, what) = something(findfirst(==(v), names), 0) |> k -> k == 0 ? _mom_error("$(err)unknown $what $v") : k
    for (var, shock, rows) in matched_irfs
        iv, ishock = find(endo_names, var, "endogenous variable"), find(exo_names, shock, "shock")
        io = findfirst(==(iv), varobs_id)
        io === nothing && _mom_error("$(err)You specified an IRF matching involving variable $var, but it is not declared as a varobs!")
        head = "$(err)You specified an IRF matching involving variable $var and shock $shock, but "
        allp, allv, allw = Float64[], Float64[], Float64[]
        for (p, v, w) in rows
            allunique(p) || _mom_error(head * "there were duplicate 'periods' in the specification!")
            length(v) == 1 && (v = fill(v[1], length(p)))
            length(v) == length(p) || _mom_error(head * "the length of 'periods' does not match the length of 'values'!")
            length(w) == 1 && (w = fill(w[1], length(p)))
            length(w) == length(p) || _mom_error(head * "the length of 'periods' does not match the length of 'weights'!")
            append!(allp, p); append!(allv, v); append!(allw, w)
        end
        # the m-file's "overall check" looks at the last row of periods only
        if !allunique(allp) && !dynare_bug("mom-duplicate-irf-periods", replicate)
            _mom_error(head * "there were duplicate 'periods' in the specification!")
        end
        for (p, v, w) in zip(allp, allv, allw)
            k = position(p, io, ishock)
            data[Int(p), io, ishock] = v
            w != 1 && (weight[(k, k)] = w)
        end
    end
    for (var1, p1, shock1, var2, p2, shock2, vals) in matched_irfs_weights
        i1, i2 = find(endo_names, var1, "endogenous variable"), find(endo_names, var2, "endogenous variable")
        for (i, name) in ((i1, var1), (i2, var2))
            i in varobs_id || _mom_error("$(err)You specified a weight for an IRF matching involving variable $name, but it is not a varobs!")
        end
        o1, o2 = findfirst(==(i1), varobs_id), findfirst(==(i2), varobs_id)
        s1, s2 = find(exo_names, shock1, "shock"), find(exo_names, shock2, "shock")
        head = "$(err)You specified a 'matched_irfs_weights' entry for an IRF matching involving $var1/$shock1 and $var2/$shock2,\n" * " "^19
        length(p1) == length(p2) || _mom_error(head * "but the horizons do not have the same length!")
        max(maximum(p1), maximum(p2)) > T && _mom_error(head * "but the horizon is larger than the maximum one declared in the 'matched_irfs' block!")
        length(vals) == 1 && length(p1) > 1 && (vals = fill(vals[1], length(p1)))
        length(vals) == length(p1) || _mom_error(head * "but the horizons do not match the length of 'weights'!")
        for (a, b, w) in zip(p1, p2, vals)
            k1, k2 = position(a, o1, s1), position(b, o2, s2)
            weight[(k1, k2)] = weight[(k2, k1)] = w
        end
    end
    flat = vec(data)
    index = findall(!isnan, flat)
    where_ = Dict(k => j for (j, k) in enumerate(index))
    W = Matrix{Float64}(I, length(index), length(index))
    for ((a, b), w) in weight
        haskey(where_, a) && haskey(where_, b) && (W[where_[a], where_[b]] = w)
    end
    flat[index], W, index, T
end

const MomentRow = NTuple{3,Vector{Float64}}                       # variables (declaration), leads/lags, powers
"""
    matched_moments_block(moments, method; log=println) -> Vector of (variables, leads/lags, powers)

Duplicates are removed; for GMM the transformed form (powers written out, the latest period at 0, the period-0 variable first) is returned, for SMM the
original one.
"""
function matched_moments_block(moments::Vector{MomentRow}, method::AbstractString; log=println)
    method == "GMM" && any(r -> sum(r[3]) > 2, moments) &&
        _mom_error("$(_MOM_E)GMM does not yet support product moments higher than 2. Change your 'matched_moments' block!")
    new = map(moments) do (v, lag, p)
        if any(>(1), p)
            r = Int.(p)
            rep(x) = reduce(vcat, [fill(x[i], r[i]) for i in eachindex(x)])
            v, lag, p = rep(v), rep(lag), ones(sum(r))
        end
        lag = lag .- maximum(lag)
        k = sortperm(-lag; alg=MergeSort)                            # sort(..., 'descend'): stable
        (v[k], lag[k], p[k])
    end
    keep = Int[]
    seen = Set{Vector{Float64}}()                                     # unique(A, 'rows'): the first of several equal rows
    for (i, r) in enumerate(new)
        key = vcat(sum(r[3]), r...)
        key in seen || (push!(seen, key); push!(keep, i))
    end
    dup = setdiff(eachindex(moments), keep)
    if !isempty(dup)
        log("Duplicate declared moments found and removed in 'matched_moments' block in rows:\n $(join(dup, "  ")).")
        log("Dynare will continue with remaining moment conditions")
    end
    MomentRow[method == "SMM" ? moments[i] : new[i] for i in keep]
end

_mom_power(x::Float64, p::Int) = p == 1 ? x : p == 2 ? x * x : p == 3 ? x * x * x : octave_exact() ? _gpow(x, Float64(p)) : x^p
"The product `y(t+lag1, v1)^p1 * y(t+lag2, v2)^p2 * ...` for each t (NaN outside the sample) into `out`; its mean without the NaNs."
function _mom_product!(out::Vector{Float64}, y::Matrix{Float64}, cols::Vector{Int}, lags::Vector{Int}, powers::Vector{Int})
    T = size(y, 1)
    lo, hi = 1 - min(0, minimum(lags)), T - max(0, maximum(lags))
    fill!(out, NaN)
    @inbounds for k in eachindex(cols)
        c, l, p = cols[k], lags[k], powers[k]
        if k == 1
            for t in lo:hi; out[t] = _mom_power(y[t+l, c], p); end
        else
            for t in lo:hi; out[t] = out[t] * _mom_power(y[t+l, c], p); end
        end
    end
    s, n = 0.0, 0
    @inbounds for t in lo:hi
        v = out[t]
        isnan(v) || (s += v; n += 1)
    end
    n == 0 ? NaN : s / n
end
"The columns of `obs_var` (decision-rule positions), lags and powers of a matched moment as integers."
function _mom_int_rows(moments, obs_var::Vector{Int}, inv_order_var::Vector{Int})
    map(moments) do (v, lag, p)
        cols = Int[something(findfirst(==(inv_order_var[Int(k)]), obs_var), 0) for k in v]
        any(==(0), cols) && _mom_error("$(_MOM_E)a matched moment involves a variable that is not a varobs!")
        (cols, Int.(lag), Int.(p))
    end
end
"""
    mom_data_moments(data, rows; full=true) -> (moments, m_data)

`mom.get_data_moments`: `rows` from `_mom_int_rows`; `m_data` (periods x moments) holds the products, NaN replaced by the moment.
"""
function mom_data_moments(data::Matrix{Float64}, rows; full::Bool=true)
    T, n = size(data, 1), length(rows)
    out = fill(NaN, n)
    m_data = full ? fill(NaN, T, n) : zeros(0, 0)
    tmp = zeros(T)
    for (j, (cols, lags, powers)) in enumerate(rows)
        out[j] = _mom_product!(tmp, data, cols, lags, powers)
        full && for t in 1:T; m_data[t, j] = isnan(tmp[t]) ? out[j] : tmp[t]; end
    end
    out, m_data
end

"`gamma = gamma + h(t-v,:)'*h(t,:)` for t = 1+v:T (CorrMatrix of optimal_weighting_matrix.m)"
function _mom_corr(h::Matrix{Float64}, v::Int)
    T, n = size(h)
    g = zeros(n, n)
    @inbounds for j in 1:n, i in 1:n
        s = 0.0
        for t in v+1:T; s += h[t-v, i] * h[t, j]; end
        g[i, j] = s / T
    end
    g
end
"The Newey-West covariance (Bartlett kernel, `q_lag` lags) of the moment conditions."
function moments_covariance(m_data::Matrix{Float64}, moments::Vector{Float64}, q_lag::Int)
    h = m_data .- moments'
    S = _mom_corr(h, 0)
    for i in 1:q_lag
        g = _mom_corr(h, i)
        S = S .+ (1 - i / (q_lag + 1)) .* (g .+ g')
    end
    S
end
"The inverse of `moments_covariance`."
function optimal_weighting_matrix(m_data::Matrix{Float64}, moments::Vector{Float64}, q_lag::Int)
    W = _mom_inverse(moments_covariance(m_data, moments, q_lag))
    (W .+ W') ./ 2
end

"Non-normal priors become normal ones with the same mean and standard deviation (penalised estimation)."
function laplace_prior(pr::Prior; log=println, replicate::Bool=false)
    k = (pr.shape .!= 0) .& (pr.shape .!= 3)
    if any(k)
        log("\nNon-normal priors specified. Penalized estimation uses a Laplace type of approximation:" *
            "\nOnly the prior mean and standard deviation are relevant, all other shape information, except for the parameter bounds, is ignored.\n\n")
        shape, p3, p4 = copy(pr.shape), copy(pr.p3), copy(pr.p4)
        nn = pr.shape .!= 3
        shape[nn] .= 3; p3[nn] .= -Inf; p4[nn] .= Inf
        pr = Prior(shape, copy(pr.p1), copy(pr.p2), p3, p4; names=copy(pr.names), replicate_dynare_bugs=replicate)
    end
    inf = pr.names[isinf.(pr.p2)]
    isempty(inf) || log("The parameter(s) $(join(inf, ", ")) have infinite prior variance. This implies a flat prior.\nDynare disables the matrix singularity warning")
    pr
end

# ---------------------------------------------------------------------------------------------------- the problem
"The numbers of the last evaluation that got as far as the moments."
struct MomEvaluation
    Q::Float64
    model_moments::Vector{Float64}
    irf_model_varobs::Array{Float64,3}
    derivs::Union{Nothing,Matrix{Float64}}
end

const _MomRules = @NamedTuple{key::Any, ys::Vector{Float64}, params::Vector{Float64}, dr::Dict{String,Any}, Q::Matrix{Float64}}
"What `mom.run` puts together for the objective function (`method`: `:GMM`, `:SMM` or `:IRF_MATCHING`)."
Base.@kwdef mutable struct MomProblem
    method::Symbol
    order::Int = 1
    pruning::Bool = false
    k_order_solver::Bool = false
    linear::Bool = false                         # a linear model asked for at a higher order: the rules are those of order 1
    replicate::Bool = false
    order_var::Vector{Int} = Int[]
    state_var::Vector{Int} = Int[]
    inv_order_var::Vector{Int} = Int[]
    state_rows::Vector{Int} = Int[]              # rows of the states in decision-rule order
    obs_var::Vector{Int} = Int[]                 # options_mom_.mom.obs_var
    data_moments::Vector{Float64} = Float64[]
    # IRF matching
    W::Matrix{Float64} = zeros(0, 0)
    W_diagonal::Union{Nothing,Vector{Float64}} = nothing
    Winv_logdet::Float64 = 0.0
    irf_index::Vector{Int} = Int[]
    irf::Int = 0
    varobs_id::Vector{Int} = Int[]
    relative_irf::Bool = false
    drop::Int = 100
    replic::Int = 1
    tiny::Float64 = 1e-14
    rng::Any = nothing
    seed::Float64 = 24051986.0
    transform::Any = nothing                     # the irf_matching_file: (irfs, params, Sigma_e, ys, theta) -> (irfs, error flag)
    matched_shocks::Vector{Int} = Int[]
    draws::Dict{Tuple{Int,Int},Vector{Array{Float64,3}}} = Dict{Tuple{Int,Int},Vector{Array{Float64,3}}}()
    # GMM and SMM
    moments::Vector{MomentRow} = MomentRow[]
    rows::Vector{Tuple{Vector{Int},Vector{Int},Vector{Int}}} = Tuple{Vector{Int},Vector{Int},Vector{Int}}[]
    first::BitVector = BitVector()               # first moments
    m_data::Matrix{Float64} = zeros(0, 0)
    prefilter::Bool = false
    ar::Int = 0
    Sw::Matrix{Float64} = zeros(0, 0)
    Woptflag::Bool = false
    scaling::Float64 = 1.0
    se_tolx::Float64 = 1e-5
    kernel_lag::Int = 20
    lyapunov::NamedTuple = _pruned_options()
    analytic_standard_errors::Bool = false
    analytic_jacobian::Bool = false
    analytic_derivation_mode::Int = 0
    standard_errors_method::String = "check"     # options_.mom_standard_errors_method: "check", "adaptive" or "off"
    filter::Dict{String,Any} = Dict{String,Any}("hp_filter" => 0.0, "one_sided_hp_filter" => 0.0, "bandpass" => false, "bandpass_K" => 12, "passband" => (6, 32))
    penalized::Bool = false
    long::Int = 0
    shock_series::Matrix{Float64} = zeros(0, 0)
    ME_shock_series::Matrix{Float64} = zeros(0, 0)
    variance_correction_factor::Float64 = 1.0
    # the state of the evaluations
    compute_derivs::Bool = false
    want_all_irfs::Bool = false
    last::Union{Nothing,MomEvaluation} = nothing
    residuals::Vector{Float64} = Float64[]
    jacobian::Matrix{Float64} = zeros(0, 0)      # of the residuals; 0 x 0 when it was not computed
    gradient::Vector{Float64} = Float64[]
    rules_kept::Vector{_MomRules} = _MomRules[]
    moments_jacobian::Matrix{Float64} = zeros(0, 0)
end
mom_nbr(P::MomProblem) = length(P.data_moments) > 0 ? length(P.data_moments) : length(P.moments)
_mom_problem(est) = (P = get(est.options, "mom", nothing); P isa MomProblem ? P : nothing)

"Positions of the model's variables in decision-rule order, and whether the model is linear (stochastic_solvers.m, irf.m)."
function _mom_model!(P::MomProblem, m::Model, obs_decl::Vector{Int})
    ov, sv, cnt = dr_ordering(m.lead_lag_incidence)
    P.order_var, P.state_var, P.inv_order_var = ov, sv, invperm(ov)
    P.state_rows = collect(cnt.nstatic+1:cnt.nstatic+cnt.npred+cnt.nboth)
    P.obs_var = P.inv_order_var[obs_decl]
    P.linear = P.order > 1 && _hessian_eq_zero_dynare(m)
    P.linear && P.method != :IRF_MATCHING && (P.order = 1)            # IRF matching keeps the shock sizes of the higher orders (objective_function.m)
    P
end

# ---------------------------------------------------------------------------------------------------- the model solution
"`(info(1), info(4), message)` for a failure of the steady state or of the solution (compute_decision_rules and objective_function.m), or `nothing`."
function _mom_solution_failure(e, kos::Bool)
    if e isa SteadyStateError
        c = e.code in (19, 20, 21, 22, 23, 24) ? e.code : 22
        return c, (c in (19, 20, 21, 23) && isfinite(e.penalty)) ? e.penalty : 0.1, "steady state: $(e.msg)"
    elseif e isa BlanchardKahnError
        kos && return 9, 0.1, "solution: $(e.msg)"                    # k_order_pert.m: every failure of the k-order library is info 9
        iv = bk_info_vector(e)
        code = Int(iv[1])
        return code, (code in (3, 4, 5, 6) || 401 <= code <= 413) && isfinite(iv[2]) ? iv[2] : 0.1, "solution: $(e.msg)"
    elseif e isa KOrderError
        return 9, 0.1, "solution: $(e.msg)"
    elseif e isa DomainError || e isa LinearAlgebra.SingularException || e isa LinearAlgebra.LAPACKException
        return 22, 0.1, "steady state or solution: $(sprint(showerror, e))"
    end
    nothing
end

"`dr.ghs2` for another Sigma_e: the last step of dyn_second_order_solver.m."
function _mom_risk_correction(dr::Dict{String,Any}, Q::Matrix{Float64})
    LHS, RHS = dr["_risk"]
    v = reshape(vec(Q), :, 1)
    d = copy(dr)
    d["ghs2"] = octave_exact() ? vec(omldivide(LHS, reshape(-vec(omtimes(RHS, v)), :, 1))) : vec(LHS \ reshape(-(RHS * v), :, 1))
    d
end

"`compute_decision_rules`: `(ys, params, dr)` with `dr` in Dynare's layout. The errors of the solvers pass through."
function _mom_solution(est::Estimation, P::MomProblem, theta::Vector{Float64}, Q::Matrix{Float64})
    m = est.model
    if P.order == 1 || P.linear
        ys, G, H, params = solve(est, theta)
        dr = Dict{String,Any}("ys" => ys, "ghx" => G[P.order_var, P.state_var], "ghu" => H[P.order_var, :], "order_var" => P.order_var,
                              "state_var" => P.state_var, "order" => 1, "pruning" => false)
        return ys::Vector{Float64}, params::Vector{Float64}, dr
    end
    pm, qz = model_params(est, theta), est.options["qz_criterium"]
    kos = P.k_order_solver || P.order > 2
    # the point was solved before, or only the shocks' parameters moved (finite differences): the steady state and the rules stay, but for the correction for risk
    key = STEADY_STATE_REUSE[] && !is_discretionary(m) ? (pm, exo_steady(m), _initval_vector(m), qz) : nothing
    at = key === nothing ? nothing : findlast(r -> isequal(r.key, key), P.rules_kept)
    if at !== nothing
        r = P.rules_kept[at]
        r.Q == Q && return r.ys, r.params, r.dr
        haskey(r.dr, "_risk") && return r.ys, r.params, _mom_risk_correction(r.dr, Q)
    end
    ys, params, dr = if kos
        y, p = at === nothing ? steady_state(m; params=pm) : (P.rules_kept[at].ys, P.rules_kept[at].params)
        p = Vector{Float64}(p); y = Vector{Float64}(y)
        steady_state_introduced_nan(m, pm, p) && throw(SteadyStateError("the steady-state computation made a parameter NaN (info 24)", 24))
        y, p, Base.invokelatest(k_order, m; order=P.order, ys=y, params=p, pruning=P.pruning, loglinear=false, qz_criterium=qz, Sigma_e=Q)
    else
        sol = Base.invokelatest(first_order, m; params=pm, qz_criterium=qz, loglinear=false)
        steady_state_introduced_nan(m, pm, sol.params) && throw(SteadyStateError("the steady-state computation made a parameter NaN (info 24)", 24))
        Vector{Float64}(sol.ys), Vector{Float64}(sol.params), Base.invokelatest(second_order_dr, m; sol=sol, Sigma_e=Q, pruning=P.pruning)
    end
    if key !== nothing
        at === nothing || deleteat!(P.rules_kept, at)
        push!(P.rules_kept, (key=key, ys=ys, params=params, dr=dr, Q=copy(Q)))
        length(P.rules_kept) > 16 && popfirst!(P.rules_kept)
    end
    ys, params, dr
end

# ---------------------------------------------------------------------------------------------------- IRF matching
"The shocks of every evaluation above order 1: for each shock of the model `replic` draws (periods, shocks); a shock without variance keeps its column."
function _mom_common_draws(P::MomProblem, periods::Int, replic::Int, n_exo::Int)
    get!(P.draws, (periods, replic)) do
        rng = OctaveRNG(P.seed)
        [(D = zeros(periods, n_exo, replic); for r in 1:replic; D[:, :, r] = randn(rng, periods, n_exo); end; D) for _ in 1:n_exo]
    end
end

"The impulse responses of `mom.objective_function` before the irf_matching_file: (horizon, endogenous, shocks), NaN for shocks not in `shocks`."
function mom_model_irfs(P::MomProblem, m::Model, ys::Vector{Float64}, dr, Q::Matrix{Float64}, shocks=1:m.n_exo)
    T, n, nx = P.irf, m.n_endo, m.n_exo
    cs = octave_exact() ? _mom_lower_chol(Q, P.tiny) : get_lower_cholesky_covariance(Q; add_tiny=P.tiny)
    out = fill(NaN, T, n, nx)
    if P.order == 1 || P.linear
        ex = zeros(T, nx)
        for i in shocks
            scaled = P.relative_irf && P.order > 1
            ex[1, :] = scaled ? cs[:, i] ./ cs[i, i] ./ 100 : cs[:, i]
            y = simulate(dr, ex; order=1)
            for j in 1:n, t in 1:T
                v = y[t, j] - ys[j]
                out[t, j, i] = P.relative_irf && P.order == 1 ? 100 * v / cs[i, i] : v
            end
        end
        return out
    end
    L, active = T + P.drop, findall(!=(0), diag(Q))
    U = _mom_chol(Q[active, active])
    U === nothing && _mom_error("chol: input matrix must be positive definite")
    # irf.m draws from the global stream at every call, so that two evaluations at the same parameters differ; the corrected objective uses one set of
    # draws, taken as SMM takes its own (run.m: a generator seeded with options_mom_.mom.seed)
    common = !dynare_bug("mom-irf-new-shocks-each-evaluation", P.replicate)
    kept = common ? _mom_common_draws(P, L, P.replic, nx) : nothing
    ex1 = zeros(L, nx)
    for i in shocks
        e1 = P.relative_irf ? cs[:, i] ./ cs[i, i] ./ 100 : cs[:, i]
        acc = zeros(T, n)
        for r in 1:P.replic
            z = common ? kept[i][:, active, r] : Matrix{Float64}(randn(P.rng, L, length(active)))
            ex1[:, active] = _mom_mul(z, U)
            ex2 = copy(ex1)
            ex2[P.drop+1, :] .+= e1
            y1 = simulate(dr, ex1; order=P.order, pruning=P.pruning)
            y2 = simulate(dr, ex2; order=P.order, pruning=P.pruning)
            for j in 1:n, t in 1:T; acc[t, j] += y2[P.drop+t, j] - y1[P.drop+t, j]; end
        end
        acc ./= P.replic
        any(isnan, acc) && !P.pruning && throw(_Rejected(181, 0.1, "simulations of the IRFs explode (info 181)"))
        out[:, :, i] = acc
    end
    out
end
"get_lower_cholesky_covariance.m with Octave's `chol(A, 'lower')`"
function _mom_lower_chol(S::Matrix{Float64}, tiny::Float64)
    nz = findall(!=(0), diag(S))
    out = zeros(size(S))
    A = S[nz, nz]
    L, flag = _rpotrf(A, 'L')
    if flag != 0
        L, flag = _rpotrf(A + tiny * I, 'L')
        flag != 0 && _mom_error("chol: input matrix must be positive definite")
    end
    out[nz, nz] = Matrix(LowerTriangular(L))
    out
end

function _mom_irf_distance(P::MomProblem, m::Model, theta, ys, params, dr, Q)
    # without a transformation and at order 1 only the matched shocks are needed
    full = P.transform !== nothing || P.order > 1 || P.want_all_irfs
    irfs = mom_model_irfs(P, m, ys, dr, Q, full ? (1:m.n_exo) : P.matched_shocks)
    if P.transform !== nothing
        r = P.transform(irfs, params, Q, ys, theta)
        irfs = r[1]::Array{Float64,3}
        r[2] && throw(_Rejected(182, 0.1, "method_of_moments: the irf_matching_file reported an error (info 182)"))
    end
    varobs = irfs[:, P.varobs_id, :]
    model = varobs[P.irf_index]
    d = P.data_moments .- model
    q = _mom_quadratic(d, P.W, P.W_diagonal)
    P.last = MomEvaluation(q, model, varobs, nothing)
    n = length(P.data_moments)
    lnlik = n / 2 * _MOM_LOG_HALF_PI - 1 / 2 * P.Winv_logdet - 1 / 2 * q
    isinf(lnlik) && throw(_Rejected(50, 0.1, "the likelihood is Inf (info 50)"))
    isnan(lnlik) && throw(_Rejected(45, 0.1, "the likelihood is NaN (info 45)"))
    lnlik
end
const _MOM_LOG_HALF_PI = log(1 / 2 / pi)
"`transpose(d)*W*d` with a sparse `W`: each column's nonzeros in turn"
function _mom_quadratic(d::Vector{Float64}, W::Matrix{Float64}, w::Union{Nothing,Vector{Float64}})
    s = 0.0
    @inbounds for j in eachindex(d)
        t = 0.0
        if w === nothing
            for i in eachindex(d); W[i, j] != 0 && (t += d[i] * W[i, j]); end
        else
            t = d[j] * w[j]
        end
        s += t * d[j]
    end
    s
end

# ---------------------------------------------------------------------------------------------------- GMM and SMM: the moments
"`get_filtered_time_series(y, zeros(1, n), options_mom_)`, the band-pass filter's lost rows as NaN."
function _mom_filter(P::MomProblem, y::Matrix{Float64})
    o = P.filter
    (o["hp_filter"] != 0 || o["one_sided_hp_filter"] != 0 || o["bandpass"]) || return y
    z = Matrix{Float64}(Base.invokelatest(get_filtered_time_series, y, zeros(size(y, 2)), o))
    o["bandpass"] && (pad = fill(NaN, Int(o["bandpass_K"]), size(y, 2)); z = vcat(pad, z, pad))
    z
end
function _mom_demean(y::Matrix{Float64})
    out = copy(y)
    for j in axes(y, 2)
        s, n = 0.0, 0
        for v in view(y, :, j); isnan(v) || (s += v; n += 1); end
        n > 0 && (out[:, j] .= view(y, :, j) .- s / n)
    end
    out
end
"`oo_.mom.data_moments` and `oo_.mom.m_data` of run.m: first moments of the raw data, the others of the filtered (or demeaned) data."
function mom_set_data_moments!(P::MomProblem, raw::Matrix{Float64})
    P.first = BitVector([sum(abs, p) == 1 for (_, _, p) in P.moments])
    P.rows = _mom_int_rows(P.moments, P.obs_var, P.inv_order_var)
    n = length(P.moments)
    P.data_moments, P.m_data = fill(NaN, n), fill(NaN, size(raw, 1), n)
    for (k, y) in ((P.first, raw), (.!P.first, _mom_filter(P, P.prefilter ? _mom_demean(raw) : raw)))
        any(k) || continue
        P.data_moments[k], P.m_data[:, k] = mom_data_moments(y, P.rows[k])
    end
    P
end

_mom_chol_or_stop(a) = (r = _mom_chol(a); r === nothing ? _mom_error("chol: input matrix must be positive definite") : r)
"The decision rules of the states and the observed variables only (a simulation needs no others), and the places of the observed variables among them."
function _mom_observed_rules(dr, obs_decl::Vector{Int})
    ys, ov, sv = dr["ys"]::Vector{Float64}, Vector{Int}(dr["order_var"]), Vector{Int}(dr["state_var"])
    keep = sort(union(sv, obs_decl))
    at = Dict{Int,Int}(v => i for (i, v) in enumerate(keep))
    rows = findall(v -> haskey(at, v), ov)
    out = Dict{String,Any}("ys" => ys[keep], "order_var" => Int[at[v] for v in ov[rows]], "state_var" => Int[at[v] for v in sv],
                           "order" => dr["order"], "pruning" => get(dr, "pruning", false))
    for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2", "ghxxx", "ghxxu", "ghxuu", "ghuuu", "ghxss", "ghuss")
        g = get(dr, k, nothing)
        g === nothing || (out[k] = g isa AbstractVector ? g[rows] : g[rows, :])
    end
    out, Int[at[v] for v in obs_decl]
end
"The moments of one long simulation (SMM)."
function mom_simulated_moments(P::MomProblem, obs_decl::Vector{Int}, dr, Q::Matrix{Float64}, H::Matrix{Float64})
    active = findall(!=(0), diag(Q))
    ex = zeros(size(P.shock_series))
    ex[:, active] = _mom_mul(P.shock_series[:, active], _mom_chol_or_stop(Q[active, active]))
    if !octave_exact() && (P.order < 3 || P.order == 3 && P.pruning)
        dr, obs_decl = _mom_observed_rules(dr, obs_decl)
    end
    sim = simulate(dr, ex; order=P.order, pruning=P.pruning)
    all(isfinite, sim) || throw(_Rejected(180, 0.1, "simulated moments: the simulation contains NaN or Inf (info 180)"))
    y = sim[end-P.long+1:end, obs_decl]
    k = findall(!=(0), diag(H))
    if !isempty(k)
        me = zeros(P.long, size(H, 1))
        me[:, k] = _mom_mul(P.ME_shock_series[:, k], _mom_chol_or_stop(H[k, k]))
        y = y .+ me
    end
    out = fill(NaN, length(P.moments))
    any(P.first) && (out[P.first] = mom_data_moments(y, P.rows[P.first]; full=false)[1])
    P.prefilter && (y = _mom_demean(y))
    any(!, P.first) && (out[.!P.first] = mom_data_moments(_mom_filter(P, y), P.rows[.!P.first]; full=false)[1])
    out
end

"`Rules` whose variables are counted in decision-rule order; `states`: the rows of the states."
function _rules_in_dr_order(dr, states::AbstractVector{Int})
    g(k) = Matrix{Float64}(reshape(Float64.(dr[k]), n, :))
    n = size(dr["ghx"], 1)
    ghx, ghu = g("ghx"), g("ghu")
    all_ = collect(1:n)
    Rules(Vector{Float64}(dr["ys"])[dr["order_var"]], ghx, ghu, all_, collect(Int, states), n, size(ghx, 2), size(ghu, 2), first(states) - 1, all_, collect(Int, states), true,
          g("ghxx"), g("ghxu"), g("ghuu"), vec(Float64.(dr["ghs2"])))
end

"The matched moments from the (pruned) state space (GMM), with `derivs` (`_mom_solution_derivatives`) also their derivatives."
function mom_theoretical_moments(P::MomProblem, dr, Q::Matrix{Float64}; derivs=nothing)
    if derivs === nothing && P.order > 1 && !octave_exact() && !_PM_BIG[]
        fast = _pm_moments(_rules_in_dr_order(dr, P.state_rows), P.order == 3 ? dr : nothing, Q, P.obs_var, P.ar, Float64(P.lyapunov[:qz_criterium]), P.replicate)
        fast === nothing && throw(ModelError(_PM_UNIT_ROOTS))
        E, V, Vi = fast
    else
        r = pruned_system(dr, Q, P.state_rows, P.obs_var, P.order, P.ar, P.lyapunov; derivs=derivs, replicate=P.replicate)
        E, V, Vi = vec(r[:E_y])::Vector{Float64}, r[:Var_y]::Matrix{Float64}, r[:Var_yi]::Vector{Matrix{Float64}}
    end
    n = length(P.moments)
    out = zeros(n)
    D = nothing
    if derivs !== nothing
        dE, dV, dVi = r[:dE_y], r[:dVar_y], r[:dVar_yi]
        dE = reshape(dE, length(E), :)
        D = zeros(n, size(dE, 2))
    end
    for (j, (cols, lags, powers)) in enumerate(P.rows)
        a = cols[1]
        if sum(powers) == 1
            out[j] = E[a]
            D === nothing || (D[j, :] = dE[a, :])
            continue
        end
        b, lag = cols[2], -lags[2]
        same = all(==(0), lags)
        c = same ? V[a, b] : Vi[lag][a, b]
        out[j] = P.prefilter ? c : c + E[a] * E[b]
        D === nothing && continue
        for p in axes(D, 2)
            dc = same ? dV[a, b, p] : dVi[lag][a, b, p]
            D[j, p] = P.prefilter ? dc : dc + dE[a, p] * E[b] + E[a] * dE[b, p]
        end
    end
    out, D
end

"The derivatives of the perturbation solution with respect to the estimated parameters (get_perturbation_params_derivs.m), for `pruned_system`."
function _mom_solution_derivatives(est::Estimation, P::MomProblem, theta, ys, params, dr, Q::Matrix{Float64})
    m, g = est.model, est.groups
    (isempty(g.vn) && isempty(g.cn)) ||
        _mom_error("Analytic computation of standard errrors does not (yet) support measurement errors.\nInstead, define them explicitly as varexo and provide measurement equations in the model definition.\nAlternatively, use numerical standard errors.")
    stderr_, pars = Int[k for (_, k, _) in g.vx], Int[k for (_, k, _) in g.p]
    corr = Tuple{Int,Int}[(Int(k[1]), Int(k[2])) for (_, k, _) in g.cx]
    held = _ad_fixed_cov(est, _ad_bug(est))
    mode, order = P.analytic_derivation_mode, P.order
    D = nothing
    if octave_exact() && order <= 2 && mode != -1 && !(order == 2 && !isempty(held))
        C = copy(est.corr0)
        for (i, (a, b)) in enumerate(corr); C[a, b] = C[b, a] = theta[length(stderr_)+i]; end
        fd = mode == -2 ? _ad_finite_differences(m, pars, params, order) : nothing
        ghx, ghu = dr["ghx"], dr["ghu"]
        B = _ad_perturbation_params_derivs(m, ys, params, ghx, ghu, Q, C, pars, stderr_, corr; fixed_cov=held, fd=fd)
        D = Dict{Symbol,Any}(:dYss => B.dYss, :dghx => B.dghx, :dghu => B.dghu, :dSigma_e => B.dSigma_e, :dOm => B.dOm)
        if order == 2
            dg2 = fd === nothing ? _ad_model_dg2(m, ys, params, B.dys, pars) : fd.dg2
            S = Base.invokelatest(_ad_second_order_derivs, m, B, dr, ys, params, ghx, ghu, Q, pars, length(stderr_) + length(corr), dg2)
            for k in keys(S); D[k] = S[k]; end
        end
        D[:n_shock_params] = length(stderr_) + length(corr)
    else
        rules(p, Sg) = (r = steady_state(m; params=p); solve_decision_rule(m, order; ys=Vector{Float64}(r[1]), params=Vector{Float64}(r[2]), pruning=P.pruning, loglinear=false,
                                                                         qz_criterium=est.options["qz_criterium"], Sigma_e=Sg, kos=order > 2 || P.k_order_solver))
        D = Base.invokelatest(solution_derivatives, m, dr, Q, ys, params, pars, stderr_, corr; order=order, mode=mode, rules=rules, held=held, replicate=P.replicate,
                                 qz_criterium=est.options["qz_criterium"])
    end
    D[:indpstderr], D[:indpcorr] = stderr_, corr
    D[:dYssfull] = hcat(zeros(size(D[:dYss], 1), D[:n_shock_params]), D[:dYss])
    D
end

"`(xparam-p1)'/diag(p2.^2)*(xparam-p1)`"
_mom_penalty(est::Estimation, theta) = (d = theta .- est.prior.p1; _mom_dot(d ./ est.prior.p2 .^ 2, d))

"""
GMM: the calibrated measurement errors `H` belong to the contemporaneous second moments of the observed variables; they are in no mean, lagged product or derivative.
Dynare 7.2 leaves them out (`mom-gmm-calibrated-measurement-error`); SMM adds simulated errors to its simulation.
"""
function _mom_add_measurement_errors!(model::Vector{Float64}, P::MomProblem, H::AbstractMatrix)
    noise = Float64[sum(powers) == 2 && all(==(0), lags) ? H[cols[1], cols[2]] : 0.0 for (cols, lags, powers) in P.rows]
    any(!iszero, noise) && !dynare_bug("mom-gmm-calibrated-measurement-error", P.replicate) && (model .+= noise)
    model
end

function _mom_distance(est::Estimation, P::MomProblem, theta, ys, params, dr, Q, H)
    derivs = nothing
    if P.method == :GMM
        D = P.compute_derivs ? Base.invokelatest(_mom_solution_derivatives, est, P, theta, ys, params, dr, Q) : nothing
        model, derivs = Base.invokelatest(mom_theoretical_moments, P, dr, Q; derivs=D)::Tuple{Vector{Float64},Any}
        _mom_add_measurement_errors!(model, P, H)
    else
        model = Base.invokelatest(mom_simulated_moments, P, est.obs_decl, dr, Q, H)::Vector{Float64}
    end
    Sw = sqrt(P.scaling) .* P.Sw
    r = _mom_mulv(Sw, P.data_moments .- model)
    q = _mom_dot(r, r)
    P.last = MomEvaluation(q, model, zeros(0, 0, 0), derivs)
    P.residuals = Float64[]
    isinf(q) && throw(_Rejected(177, 0.1, "method_of_moments: the sum of squared residuals is Inf (info 177)"))
    isnan(q) && throw(_Rejected(178, 0.1, "method_of_moments: the sum of squared residuals is NaN (info 178)"))
    fval = q
    d, p2 = theta .- est.prior.p1, est.prior.p2
    P.residuals = P.penalized ? vcat(r, d ./ p2) : r
    P.penalized && (fval = fval + _mom_penalty(est, theta))
    if derivs !== nothing && P.analytic_jacobian
        J = zeros(length(r), size(derivs, 2))
        for k in axes(J, 2); J[:, k] = _mom_mulv(Sw, -derivs[:, k]); end
        # df(jp) = dresiduals'*residuals + residuals'*dresiduals, with the penalty's derivative
        grad = Float64[2.0 * _mom_dot(J[:, k], r) for k in axes(J, 2)]
        if P.penalized
            J = vcat(J, Matrix(Diagonal(1.0 ./ p2)))
            grad = grad .+ 1.0 ./ p2 .^ 2 .* d .+ d ./ p2 .^ 2
        end
        P.jacobian, P.gradient = J, grad
    end
    fval
end

"""
`mom.objective_function` after `check_bounds_and_definiteness_estimation` (called by `_dsge_likelihood_body`, whose tuple it returns): minus the log posterior
kernel for IRF matching, the weighted sum of squared moment differences (plus the penalty) for GMM and SMM.
"""
function _mom_objective(est::Estimation, P::MomProblem, theta::Vector{Float64}, Q::Matrix{Float64}, H::Matrix{Float64}, reject::F, with_lik) where {F}
    P.last = nothing
    P.jacobian = zeros(0, 0)
    P.residuals = Float64[]
    with_lik === false || with_lik === :opg || _mom_error("$(_MOM_E)the objective has no per-period contributions")
    local ys, params, dr
    try
        ys, params, dr = _mom_solution(est, P, theta, Q)
    catch e
        f = _mom_solution_failure(e, P.k_order_solver || P.order > 2)
        f === nothing && rethrow()
        return reject(f...)
    end
    try
        if P.method == :IRF_MATCHING
            ll = Base.invokelatest(_mom_irf_distance, P, est.model, theta, ys, params, dr, Q)::Float64
            lp = logpdf(est.prior, theta)
            isinf(lp) && return reject(40, 0.1, "the prior density is zero or infinite (info 40)")
            isnan(lp) && return reject(47, 0.1, "the prior density is NaN (info 47)")
            return (-(ll + lp), 0, 0.0, ll, lp, Float64[])
        end
        fval = Base.invokelatest(_mom_distance, est, P, theta, ys, params, dr, Q, H)::Float64          # (compiled for the method in use only)
        return (fval, 0, 0.0, -fval, 0.0, Float64[])
    catch e
        e isa _Rejected && return reject(e.info, e.penalty, e.msg)
        e isa LinearAlgebra.LAPACKException || e isa LinearAlgebra.SingularException || rethrow()
        return reject(178, 0.1, "model moments: $(sprint(showerror, e))")
    end
end

"`mom.objective_function` with `compute_derivs` and `analytic_jacobian`: `(fval, code, penalty, gradient, nothing)`, the gradient NaN where the objective is not defined."
function mom_score(est::Estimation, P::MomProblem, theta)
    P.compute_derivs = true
    r = try
        _dsge_likelihood(est, theta)
    finally
        P.compute_derivs = false
    end
    r[1], r[2], r[3], (r[2] != 0 || isempty(P.jacobian)) ? fill(NaN, est.n) : copy(P.gradient), nothing
end
"`df` with `vector_output`: the Jacobian of `mom_residuals`."
function mom_residuals_jacobian(est::Estimation, P::MomProblem, theta)
    mom_score(est, P, theta)
    isempty(P.jacobian) ? fill(NaN, mom_nbr(P) + (P.penalized ? est.n : 0), est.n) : copy(P.jacobian)
end
"""
`fval` with `options_mom_.mom.vector_output` (lsqnonlin): the weighted moment differences, with the penalised estimator followed by the scaled deviations from the
prior mean; `huge_number` in `mom_nbr` elements where the objective is not defined.
"""
function mom_residuals(est::Estimation, P::MomProblem, theta)
    r = _dsge_likelihood(est, theta)
    code, n = r[2], mom_nbr(P)
    code == 0 && return copy(P.residuals)
    # objective_function.m gives mom_nbr numbers where the model cannot be solved, without those of the penalty
    huge = Float64(get(est.options, "huge_number", 1e7))
    P.penalized && !dynare_bug("mom-simplex-penalized", P.replicate) && return fill(huge, n + est.n)
    code in (177, 178) ? [Inf] : fill(huge, n)
end
"`lnprior` of mode_check.m: the log prior density (IRF matching) or the penalty of the penalised GMM/SMM."
mom_penalty_or_prior(est::Estimation, P::MomProblem, theta) = P.method != :IRF_MATCHING && P.penalized ? _mom_penalty(est, theta) : logpdf(est.prior, theta)

# ---------------------------------------------------------------------------------------------------- standard errors, J test
"`sqrt(diag(V))`: complex where a variance is negative, as in Octave"
function _mom_sqrt_diag(V::AbstractMatrix)
    d = diag(V)
    eltype(d) <: Complex || !any(<(0), d) || (d = complex(d))
    s = eltype(d) <: Complex ? sqrt.(d) : Float64[isnan(x) ? NaN : sqrt(x) for x in d]
    eltype(s) <: Complex && all(x -> imag(x) == 0, s) ? real.(s) : s
end

"`[stderr_values, asympt_cov_mat] = mom.standard_errors(...)` at `theta`."
function mom_standard_errors(est::Estimation, P::MomProblem, theta::Vector{Float64}, model_moments::Vector{Float64}, derivs; log=println, warn=x -> @warn(x))
    n = est.n
    none = (fill(NaN, n), fill(NaN, n, n))
    how = octave_exact() ? "off" : P.standard_errors_method
    how == "adaptive" && return _mom_adaptive_standard_errors(est, P, theta, model_moments, log, warn)
    if P.analytic_standard_errors
        log("\nComputing standard errors using analytical derivatives of moments")
        D = derivs::Matrix{Float64}
        bad = findall(vec(any(isnan, D; dims=1)))
        if !isempty(bad)
            foreach(i -> log("No standard errors available for parameter $(est.names[i])"), bad)
            warn("There are NaN in the analytical Jacobian of Moments. Check your bounds and/or priors, or use a different optimizer.")
            return none
        end
    else
        log("\nComputing standard errors using numerical derivatives of moments")
        D = zeros(length(model_moments), n)
        for i in 1:n
            vals, info = Vector{Float64}[], Int[]
            for step in (P.se_tolx, -P.se_tolx)
                x = copy(theta); x[i] = x[i] + step
                push!(info, _dsge_likelihood(est, x)[2])
                push!(vals, P.last === nothing ? Float64[] : P.last.model_moments)
            end
            if any(!=(0), info)
                head = "$(_MOM_E)Cannot compute the Jacobian using finite differences for parameter $(est.names[i])"
                info[1] == 42 && warn(head * " due to hitting the upper bound - no standard errors available.")
                info[2] == 41 && warn(head * " due to hitting the lower bound - no standard errors available.")
                info[1] != 42 && info[2] != 41 && warn("$head - no standard errors available\n (info $(join(info, ", ")))\nCheck your priors or use a different optimizer.")
                return none
            end
            D[:, i] = (vals[1] .- vals[2]) ./ (2 * P.se_tolx)
        end
        how == "check" && _mom_check_step(est, P, theta, D, model_moments, warn)
    end
    P.moments_jacobian = D
    T = Float64(est.nobs)
    # run.m stores SMM's factor 1+1/tau in options_mom_.mom, standard_errors.m looks for it in options_mom_ (and would multiply T by it)
    P.method == :SMM && !dynare_bug("mom-smm-variance-factor", P.replicate) && (T = T / P.variance_correction_factor)
    Dt, Sw = permutedims(D), P.Sw
    WW = octave_exact() ? omtimes(Sw, Sw; ta=true, same=true) : Sw' * Sw
    A = _mom_inverse(_mom_mul(_mom_mul(Dt, WW), D))
    if P.Woptflag
        cov = 1 / T .* A
    else
        S = _mom_inverse(optimal_weighting_matrix(P.m_data, model_moments, P.kernel_lag))
        cov = 1 / T .* A
        for x in (Dt, WW, S, WW, D, A); cov = _mom_mul(cov, x); end
    end
    _mom_sqrt_diag(cov), cov
end

# ---- standard errors with steps chosen from the numbers, and a check of Dynare's step (options_.mom_standard_errors_method; as pydyn's mom.py)
"A standard error that moves by more than this (relative) with the error of the derivatives is reported as unreliable."
const _MOM_UNRELIABLE = 0.05
"The model moments at `x`, or `nothing`."
function _mom_moments_at(est::Estimation, P::MomProblem, x::Vector{Float64})
    P.last = nothing
    _dsge_likelihood(est, x)[2] == 0 && P.last !== nothing ? copy(P.last.model_moments) : nothing
end

"""
The covariance matrix of standard_errors.m from a QR factorisation of the weighted Jacobian with columns of length one: `D'WD` is not formed (its condition number is
the square), and the covariance of the moments is used as it is, not as the inverse of its inverse.
"""
function _mom_sandwich(est::Estimation, P::MomProblem, D::Matrix{Float64}, S::Union{Nothing,Matrix{Float64}})
    n, T = est.n, Float64(est.nobs)
    P.method == :SMM && !dynare_bug("mom-smm-variance-factor", P.replicate) && (T = T / P.variance_correction_factor)
    M = P.Sw * D
    size_ = [(s = norm(view(M, :, i)); s == 0 ? 1.0 : s) for i in 1:n]
    F = qr(M ./ size_')
    any(iszero, diag(F.R)) && return fill(Inf, n, n)
    G = (F.R \ Matrix(F.Q)') ./ size_
    S === nothing && return G * G' ./ T
    G = G * P.Sw
    G * S * G' ./ T
end
_mom_sandwich_middle(P::MomProblem, model_moments) = P.Woptflag ? nothing : moments_covariance(P.m_data, model_moments, P.kernel_lag)

"""
`(D, E)`: the Jacobian of the model moments by central differences with four relative steps, a Richardson step between neighbours and, for each parameter, the pair that
agrees best; `E` is the difference between the two. A column is NaN where fewer than three of the steps have a solution on both sides.
"""
function _mom_adaptive_jacobian(est::Estimation, P::MomProblem, theta::Vector{Float64}, k::Int)
    D, E = fill(NaN, k, est.n), fill(NaN, k, est.n)
    for i in 1:est.n
        d = map((1e-3, 1e-4, 1e-5, 1e-6)) do r
            h = r * max(abs(theta[i]), 1e-3)
            up, down = copy(theta), copy(theta)
            up[i] += h; down[i] -= h
            a = _mom_moments_at(est, P, up)
            b = a === nothing ? nothing : _mom_moments_at(est, P, down)
            b === nothing ? nothing : (a .- b) ./ (up[i] - down[i])                     # the step as it is in floating point
        end
        rich = [(100 .* d[j+1] .- d[j]) ./ 99 for j in 1:3 if d[j] !== nothing && d[j+1] !== nothing]
        length(rich) < 2 && continue
        j = argmin([norm(P.Sw * (rich[q] - rich[q+1])) for q in 1:length(rich)-1])
        D[:, i], E[:, i] = rich[j], rich[j+1] .- rich[j]
    end
    D, E
end

"Standard errors with `_mom_adaptive_jacobian` and `_mom_sandwich`, whatever se_tolx and analytic_standard_errors say; warns where they still move with the error of the derivatives."
function _mom_adaptive_standard_errors(est::Estimation, P::MomProblem, theta::Vector{Float64}, model_moments::Vector{Float64}, log, warn)
    log("\nComputing standard errors using numerical derivatives of moments with adaptive steps")
    D, E = _mom_adaptive_jacobian(est, P, theta, length(model_moments))
    P.moments_jacobian = D
    bad = findall(vec(any(isnan, D; dims=1)))
    if !isempty(bad)
        warn("$(_MOM_E)no standard errors: the model cannot be solved on both sides of the estimate (or a bound is too close) for " * join(est.names[bad], ", "))
        return fill(NaN, est.n), fill(NaN, est.n, est.n)
    end
    S = _mom_sandwich_middle(P, model_moments)
    cov = _mom_sandwich(est, P, D, S)
    se = _mom_sqrt_diag(cov)
    move = [maximum(s -> abs(_mom_sqrt_diag(_mom_sandwich(est, P, D .+ s .* E, S))[i] / se[i] - 1), (1, -1)) for i in 1:est.n]
    _mom_warn_unreliable(est.names, move, warn, "the parameters may not be identified by these moments")
    se, cov
end
function _mom_warn_unreliable(names, move, warn, why)
    bad = [i for i in sortperm([isnan(x) ? Inf : x for x in move]; rev=true) if !(move[i] <= _MOM_UNRELIABLE)]
    isempty(bad) && return
    txt(i) = isfinite(move[i]) && move[i] < 10 ? "$(round(Int, 100 * move[i]))% ($(names[i]))" : "more than 1000% ($(names[i]))"
    warn("$(_MOM_E)the standard errors are not reliable: they move with the numerical error of the derivatives, by " * join(txt.(first(bad, 5)), ", ") *
         (length(bad) > 5 ? " and $(length(bad) - 5) more" : "") * "; $why.")
end

"""
Warns when `se_tolx` is too small for the rounding error of the moments. That error is seen at 8 parameter vectors a few units in the last place away; the standard
errors are then recomputed (linear algebra only) with random combinations of those errors in the columns of the Jacobian. A step that is too large is not seen.
"""
function _mom_check_step(est::Estimation, P::MomProblem, theta::Vector{Float64}, D::Matrix{Float64}, model_moments::Vector{Float64}, warn)
    all(isfinite, D) || return
    rng, h, last = Random.Xoshiro(1), P.se_tolx, P.last
    V = Vector{Float64}[]
    for _ in 1:8
        x = theta .* (1 .+ eps() .* rand(rng, -3:3, est.n))
        v = _mom_moments_at(est, P, x)
        v === nothing || push!(V, v .- D * (x .- theta))                                # without what the parameters' change explains
    end
    P.last = last
    length(V) < 2 && return
    A = reduce(hcat, V)
    noise = (A .- sum(A; dims=2) ./ size(A, 2)) ./ (sqrt(size(A, 2) - 1) * sqrt(2) * h)          # noise * N(0, I) has their covariance
    wrong = [((x + h) - (x - h)) / (2h) - 1 for x in theta]                                # the step that was not taken exactly
    S = _mom_sandwich_middle(P, model_moments)
    se = _mom_sqrt_diag(_mom_sandwich(est, P, D, S))
    off = [abs.(_mom_sqrt_diag(_mom_sandwich(est, P, D .* (1 .+ wrong') .+ noise * randn(rng, size(A, 2), est.n), S)) ./ se .- 1) for _ in 1:40]
    mid(v) = (w = sort(v; by=x -> isnan(x) ? Inf : x); (w[20] + w[21]) / 2)
    _mom_warn_unreliable(est.names, [mid([o[i] for o in off]) / 0.6745 for i in 1:est.n], warn,
                         "se_tolx=$h is too small for this model (Dynare's default is 1e-5; options_.mom_standard_errors_method = 'adaptive' chooses the steps)")
end

"`J_test = mom.Jtest(...)`: Hansen's test of the overidentifying restrictions (`nothing` when there are none)."
function mom_j_test(est::Estimation, P::MomProblem, theta, Q::Float64, model_moments::Vector{Float64})
    n = length(P.moments) - est.n
    n <= 0 && return nothing
    fval = Q
    if !P.Woptflag
        keep = P.Sw
        P.Sw = _mom_chol_or_stop(optimal_weighting_matrix(P.m_data, model_moments, P.kernel_lag))
        try
            r = _dsge_likelihood(est, theta)
            fval = r[1]
            # fval is the minimised function: with a penalised estimator the distance of the parameters from the prior is in it
            P.penalized && r[2] == 0 && !dynare_bug("mom-j-test-includes-penalty", P.replicate) && (fval = P.last.Q)
        finally
            P.Sw = keep
        end
    end
    factor = P.variance_correction_factor
    # the simulated moments add variance: the statistic is divided by 1+1/tau
    P.method == :SMM && !dynare_bug("mom-smm-variance-factor", P.replicate) && (factor = 1 / factor)
    j = est.nobs * factor * fval / P.scaling
    p = octave_exact() ? 1 - _o_gammainc(j / 2, n / 2) : SpecialFunctions.gamma_inc(n / 2, j / 2)[2]           # 1-chi2cdf(j_stat, n)
    (j_stat=Float64(j), degrees_freedom=Float64(n), p_val=Float64(p))
end
