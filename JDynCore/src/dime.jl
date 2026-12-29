# DIME, the Differential-Independence Mixture Ensemble sampler of G. Boehl (2022) (`posterior_sampling_method='dime_mcmc'`): port of
# pydyn/dime.py, itself a port of Dynare 7.2's matlab/estimation/smc/{dime, logsumexp, trace_plot_dime}.m. The starting ensemble comes from
# smc_samplers_initialization.m (`_smc_init`, src/smc.jl).
#
# An ensemble of `nchain` chains moves by differential-evolution steps (the difference of two chains of the other half of the ensemble) and, with
# probability `aimh_prob`, by independent Metropolis-Hastings draws from a Student distribution fitted to the ensemble's history. docs/DIME.md.
#
# Dynare's faults corrected here (src/dynare_bugs.jl): dime-missing-jacobian, dime-initial-log-posterior, dime-tune-one-more, dime-posterior-mean-divisor,
# dime-logpost-index (src/posterior.jl).

"""
Result of the DIME sampler: `chains` (iterations x chains x parameters) and `lprobs` (iterations x chains) as in Dynare's `<dname>/dime/chains.mat`,
`tune`, the first iteration of the posterior sample (`first`), the starting ensemble (chains x parameters) with its log prior and log likelihood.
`kept_draws(res)` is the posterior sample, `as_mcmc(res)` the same as one chain without burn-in.
"""
struct DIMEResult
    method::String
    chains::Array{Float64,3}
    lprobs::Matrix{Float64}
    tune::Int
    first::Int
    names::Vector{String}
    particles::Matrix{Float64}
    log_prior0::Vector{Float64}
    log_likelihood0::Vector{Float64}
    rng::Any                           # the generator after the last iteration
    replicate::Bool                    # Dynare's faults reproduced
end

"The kept iterations of all chains: draws x parameters, the iterations running fastest."
kept_draws(r::DIMEResult) = reshape(r.chains[r.first:end, :, :], :, size(r.chains, 3))
kept_log_posterior(r::DIMEResult) = vec(r.lprobs[r.first:end, :])

function as_mcmc(r::DIMEResult)
    X = kept_draws(r)
    n = size(X, 1)
    MCMCResult(reshape(X, 1, n, :), reshape(kept_log_posterior(r), 1, n), [NaN], r.names, X[1:1, :], 0.0, trues(1, n), nothing,
               Dict{Symbol,Any}(:method => r.method, :issmc => true, :result => r))
end

"`logsumexp.m`: log(sum(exp(x))) with the largest element taken out."
function logsumexp(x::AbstractVector{Float64})
    k = 0; top = -Inf
    for i in eachindex(x)                                     # max: the first of the largest, NaN left out
        isnan(x[i]) && continue
        (k == 0 || x[i] > top) && ((k, top) = (i, x[i]))
    end
    k == 0 && return NaN
    s = 0.0
    for i in eachindex(x)
        i == k || (s += _gexp(x[i] - top))
    end
    top + _glog1p(s)
end

"`randi([1 imax], 1, n)` as Octave 8.4's randi.m draws it (it may take more uniforms than it returns)."
function _octave_randi(r, imax::Int, n::Int)
    imax < 1 && throw(EstimationError("randi: require IMIN <= IMAX"))
    flint = 2.0^53
    k = floor((flint + 1) / imax)
    p = (k * imax) / (flint + 1)
    while true
        m = ceil(Int, n / p + 10 * sqrt(n / p - n))
        prim = Float64[]
        for u in _urand(r, m)
            v = floor(u * (flint + 1))
            v < k * imax && push!(prim, v)
        end
        length(prim) >= n && return Int[1 + floor(Int, prim[i] / k) for i in 1:n]
    end
end

"`check_bounds` of dime.m: a finite bound at which the prior density does not vanish is widened by 0.01 (both tests sit under `~isinf(ub)`)."
function _dime_bounds(prior::Prior, lb::Vector{Float64}, ub::Vector{Float64})
    nlb, nub = copy(lb), copy(ub)
    at_mean = dprior_logpdf(prior, prior.p1)
    crit = _glog(1e-16)
    for j in eachindex(prior.p1)
        isinf(ub[j]) && continue
        x = copy(prior.p1); x[j] = ub[j]
        dprior_logpdf(prior, x .- 1e-16) - at_mean > crit && (nub[j] += 1e-2)
        x = copy(prior.p1); x[j] = lb[j]
        dprior_logpdf(prior, x .+ 1e-16) - at_mean > crit && (nlb[j] -= 1e-2)
    end
    nlb, nub
end

"`ptransform` of dime.m: the columns with a bound to the unconstrained space and back."
function _to_unconstrained(x::Matrix{Float64}, lb, ub)
    out = copy(x)
    for j in axes(x, 2)
        lo, hi = lb[j], ub[j]
        isinf(lo) && continue
        for i in axes(x, 1)
            if isinf(hi)
                out[i, j] = _mlog(x[i, j] - lo)
            else
                y = (x[i, j] - lo) / (hi - lo)
                out[i, j] = _mlog(y / (1 - y))
            end
        end
    end
    out
end
function _to_constrained(x::Matrix{Float64}, lb, ub)
    out = copy(x)
    for j in axes(x, 2)
        lo, hi = lb[j], ub[j]
        isinf(lo) && continue
        for i in axes(x, 1)
            out[i, j] = isinf(hi) ? lo + _gexp(x[i, j]) : lo + (hi - lo) / (1 + _gexp(-x[i, j]))
        end
    end
    out
end

"""
`log |d theta / d x|` of `_to_constrained` at each row of `x`. The chains move in `x`, so their target is the posterior density of `theta` times this factor;
dime.m leaves it out (`dime-missing-jacobian`).
"""
function _log_jacobian(x::Matrix{Float64}, lb, ub)
    out = zeros(size(x, 1))
    for j in axes(x, 2)
        lo, hi = lb[j], ub[j]
        isinf(lo) && continue                                 # not transformed
        for i in axes(x, 1)
            if isinf(hi)
                out[i] += x[i, j]
            else                                              # the logistic density, without overflow at either end
                a = abs(x[i, j])
                out[i] += log(hi - lo) - a - 2 * log1p(exp(-a))
            end
        end
    end
    out
end

"Octave's `mean(x)` and `cov(x)` of the columns of `x`."
function _column_mean_cov(x::Matrix{Float64})
    n = size(x, 1)
    mu = [_ssum(view(x, :, j)) / n for j in axes(x, 2)]
    z = x .- mu'
    mu, (octave_exact() ? omtimes(z, z; ta=true, same=true) : z' * z) ./ (n - 1)
end

"`multivariate_student_pdf.m` at the rows of `X`."
function _student_pdf_rows(X::Matrix{Float64}, mean::Vector{Float64}, R::Matrix{Float64}, df::Float64)
    octave_exact() || return Float64[multivariate_student_pdf(view(X, i, :), mean, R, df) for i in axes(X, 1)]
    n, nn = size(X)
    n == 0 && return Float64[]
    t1 = _ogamma(0.5 * (nn + df)) / (_ogamma(0.5 * df) * _gpow(df * pi, 0.5 * nn))
    pd = 1.0
    for i in 1:nn; pd *= R[i, i]; end
    t2 = t1 / pd
    q = omrdivide(X .- mean', R)
    ex = 0.5 * (nn + df)
    map(1:n) do i
        s = 0.0
        for j in 1:nn; s += q[i, j] * q[i, j]; end
        b = 1 + s / df
        t2 / (n == 1 ? _gpow(b, ex) : _oelpow(b, ex))            # a 1x1 base is Octave's scalar power
    end
end

"`rand_multivariate_student(mean, R, df, n)`: n x length(mean)."
function _student_rows(r, mean::Vector{Float64}, R::Matrix{Float64}, df::Int, n::Int)
    d = length(mean)
    z = reshape(_nrand(r, n * d), n, d)
    z = octave_exact() ? omtimes(z, R) : z * R
    w = reshape(_nrand(r, n * df), n, df)
    out = Matrix{Float64}(undef, n, d)
    for i in 1:n
        s = 0.0
        for j in 1:df; s += w[i, j] * w[i, j]; end
        f = sqrt(df / s)
        for j in 1:d; out[i, j] = mean[j] + z[i, j] * f; end
    end
    out
end

"The log posteriors (`log_prob_fun`) of the rows of `X`."
function _dime_log_posteriors(kernel::F, X::Matrix{Float64}) where {F}
    Float64[kernel(X[i, :]) for i in axes(X, 1)]
end

function _dime_size(o, key, default)
    v = get(o, key, nothing)
    v === nothing ? default : Int(v)
end

function _dime(est::Estimation, opts, seed::Int, kind::Symbol, initial, verbose::Bool)
    ndim = est.n
    g0 = opts["gamma"] === nothing ? 2.38 / sqrt(2 * ndim) : Float64(opts["gamma"])
    nchain = _dime_size(opts, "nchain", 5 * ndim)
    niter = Int(opts["niter"])
    tune = _dime_size(opts, "tune", cld(50000, nchain))
    sigma, aimh, rho = Float64(opts["sigma"]), Float64(opts["aimh_prob"]), Float64(opts["rho"])
    isinteger(opts["df_proposal_dist"]) || throw(EstimationError("dime: df_proposal_dist must be an integer (randn(n, df))"))
    dft = Int(opts["df_proposal_dist"])
    nchain < 6 && throw(EstimationError("check_posterior_sampler_options:: DIME requires nchain to be at least 6 (got $nchain). The algorithm needs at least 2 chains per half-ensemble for differential evolution proposals."))
    tune > niter && throw(EstimationError("dime: number of ensemble iterations to keep (tune=$tune) exceeds number of iterations (niter=$niter)!"))
    rep = _est_flag(get(est.options, "replicate_dynare_bugs", false)) || _model_replicate_bugs(est.model)
    one_more = dynare_bug("dime-tune-one-more", rep)
    one_more && tune == niter && throw(EstimationError("dime: tune=$tune with niter=$niter: Dynare 7.2 keeps the iterations niter-tune to niter and stops with an index out of bound (GetAllPosteriorDraws.m); use tune < niter"))
    one_more || tune >= 1 || throw(EstimationError("dime: tune=$tune: tune is the number of iterations to keep and has to be at least 1"))
    nchain == 6 && throw(EstimationError("dime: nchain=6: Dynare 7.2 stops (randi: require IMIN <= IMAX, dime.m draws an index among cursize-2 = 0); use nchain of 7 or more"))
    nchain < 2 * ndim && @warn "dime: nchain=$nchain is less than 2*ndim=$(2ndim). The ensemble covariance will be rank-deficient, which may slow convergence of the AIMH proposals. Recommended: nchain >= 5*ndim = $(5ndim)."
    mlb, mub = _smc_bounds(est)                                # mh_bounds: the priors' support (Dynare: and the bounds of estimated_params)
    plb, pub, tempered, r = _smc_setup(est, kind, seed, nchain, (mlb, mub))
    kernel = x -> Float64(log_posterior(est, x; bounds=(mlb, mub)))
    lb, ub = _dime_bounds(est.prior, mlb, mub)
    P0, lprior, ll = _smc_init(est, nchain, plb, pub, tempered, kind, seed, initial)
    start = ll .+ lprior                                       # the log posterior, as at every later point
    any(start .!= ll) && dynare_bug("dime-initial-log-posterior", rep) && (start = copy(ll))
    jacobian = any(isfinite, lb) && !dynare_bug("dime-missing-jacobian", rep)
    chains, lprobs = _dime_run!(kernel, r, _to_unconstrained(P0, lb, ub), start, lb, ub, g0, niter, dft, sigma, aimh, rho, jacobian, verbose)
    DIMEResult(DIME, chains, lprobs, tune, niter - tune + !one_more, copy(est.names), P0, lprior, ll, r, rep)
end

function _dime_run!(kernel::F, r, x::Matrix{Float64}, lprob::Vector{Float64}, lb, ub, g0, niter, dft, sigma, aimh, rho, jacobian::Bool, verbose) where {F}
    nchain, ndim = size(x)
    ljx = jacobian ? _log_jacobian(x, lb, ub) : zeros(nchain)          # the log Jacobian at the current points
    chains = zeros(niter, nchain, ndim)
    lprobs = zeros(niter, nchain)
    prop_cov = Matrix{Float64}(I, ndim, ndim)
    prop_mean = zeros(ndim)
    fix = 1e-16 .* prop_cov
    naccepted = 1
    cumlw = -Inf
    isplit = nchain ÷ 2 + 1
    halves = (collect(1:isplit), collect(isplit+1:nchain))
    for it in 1:niter
        for (idcur, idref) in ((halves[2], halves[1]), (halves[1], halves[2]))
            cur, ref = length(idcur), length(idref)
            i1 = (0:cur-1) .+ _octave_randi(r, cur - 1, cur)
            i2 = (0:cur-1) .+ _octave_randi(r, cur - 2, cur)
            for a in 1:cur
                i2[a] >= i1[a] && (i2[a] += 1)
            end
            f = sigma .* _nrand(r, cur)
            q = Matrix{Float64}(undef, cur, ndim)
            for j in 1:ndim, a in 1:cur
                q[a, j] = x[idcur[a], j] + g0 * (x[idref[mod(i1[a], ref)+1], j] - x[idref[mod(i2[a], ref)+1], j]) + f[a]
            end
            factors = zeros(cur)
            xch = findall(u -> u <= aimh, _urand(r, cur))
            scaled = prop_cov .* (dft - 2) ./ dft
            R, p = _chol_or_info(scaled .+ fix)
            if p != 0
                @warn "dime: proposal covariance is not positive definite at iteration $it. This may indicate too few chains or badly defined posterior/priors. Using modified Cholesky (chol_SE) to proceed." maxlog = 5
                R = chol_SE(scaled)[1]
            end
            if !isempty(xch)
                cand = _student_rows(r, prop_mean, R, dft, length(xch))
                old = _student_pdf_rows(x[idcur[xch], :], prop_mean, R, Float64(dft))
                new = _student_pdf_rows(cand, prop_mean, R, Float64(dft))
                q[xch, :] = cand
                factors[xch] = _glog.(old) .- _glog.(new)
            end
            newlp = _dime_log_posteriors(kernel, _to_constrained(q, lb, ub))
            ljq = jacobian ? _log_jacobian(q, lb, ub) : zeros(cur)
            u = _urand(r, cur)
            for a in 1:cur
                k = idcur[a]
                diff = factors[a] + newlp[a] - lprob[k]
                jacobian && (diff += ljq[a] - ljx[k])
                if diff > _glog(u[a])
                    naccepted += 1
                    x[k, :] = @view q[a, :]
                    lprob[k] = newlp[a]
                    ljx[k] = ljq[a]
                end
            end
        end
        chains[it, :, :] = _to_constrained(x, lb, ub)
        lprobs[it, :] = lprob
        # the weight of the current ensemble (the density of what is sampled, that of x), and the proposal distribution
        lw = logsumexp(jacobian ? lprob .+ ljx : lprob) + _glog(Float64(naccepted)) - _glog(Float64(nchain))
        nmean, ncov = _column_mean_cov(x)
        new = logsumexp([cumlw, lw])
        a, b = _gexp(cumlw - new), _gexp(lw - new)
        prop_cov = a .* prop_cov .+ b .* ncov
        prop_mean = a .* prop_mean .+ b .* nmean
        cumlw = new + _glog(rho)
        verbose && @info @sprintf("%d/%d  %10.3f  %1.2e  %5.2f%%", it, niter, maximum(lprob), sqrt(var_(sort(lprob))), 100 * naccepted / nchain)
        naccepted = 0
    end
    chains, lprobs
end

"`[R, p] = chol(A)`: the upper factor and 0, or a number other than 0."
function _chol_or_info(A::Matrix{Float64})
    if octave_exact()
        try
            return Matrix{Float64}(ochol(A)), 0
        catch e
            e isa LinearAlgebra.PosDefException || rethrow()
            return A, 1
        end
    end
    F = cholesky(Symmetric(A); check=false)
    issuccess(F) ? (Matrix(F.U), 0) : (A, 1)
end

"The point with the highest log posterior of all iterations, that value, and the covariance of all the points (compute_posterior_covariance_matrix.m)."
function posterior_mode_and_covariance(r::DIMEResult)
    lp, at = findmax(x -> isnan(x) ? -Inf : x, r.lprobs)
    r.chains[at[1], at[2], :], lp, _column_mean_cov(reshape(r.chains, :, size(r.chains, 3)))[2]
end

"`oo_.posterior.metropolis.{mean, Variance}` (GetPosteriorMeanVariance.m, which divides by the number of parameters: `dime-posterior-mean-divisor`)."
function _sampler_mean_variance(r::DIMEResult)
    X = permutedims(kept_draws(r))
    wrong = size(X, 1) != size(X, 2) && dynare_bug("dime-posterior-mean-divisor", r.replicate)
    _particle_mean_variance(X, size(X, wrong ? 1 : 2))
end
"`sum(X,2)/n` and `(X-mean)*(X-mean)'/n` for `X` parameters x draws."
function _particle_mean_variance(X::Matrix{Float64}, n::Int)
    mu = [_ssum(view(X, i, :)) / n for i in axes(X, 1)]
    Z = X .- mu
    mu, (octave_exact() ? omtimes(Z, Z; tb=true) : Z * Z') ./ n
end

"`<dname>/dime/chains.mat` and `particles-1-<niter>.mat`; files of an earlier run are removed first."
function _write_sampler_files(m::Model, r::DIMEResult)
    dir = output_folder(m, "dime")
    mkpath(dir)
    for f in readdir(dir)
        (f == "chains.mat" || (startswith(f, "particles") && endswith(f, ".mat"))) && rm(joinpath(dir, f))
    end
    mat_write(joinpath(dir, "particles-1-$(size(r.chains, 1)).mat"), Dict{String,Any}("particles" => permutedims(r.particles),
        "tlogpostkernel" => reshape(copy(r.log_prior0), :, 1), "loglikelihood" => reshape(copy(r.log_likelihood0), :, 1)))
    mat_write(joinpath(dir, "chains.mat"), Dict{String,Any}("chains" => r.chains, "lprobs" => r.lprobs, "tune" => Float64(r.tune)))
    nothing
end

"The figure of `trace_plot_dime.m`: the log posterior of every chain, the iterations before the sample in another colour."
function dime_trace_figure(r::DIMEResult, name::AbstractString)
    niter, nchain = size(r.lprobs)
    last_ = r.lprobs[end, :]
    top = maximum(last_); top = top > 0 ? 1.2top : top / 1.2
    low = minimum(last_); low = low > 0 ? low / 5 : 5low
    inside(v) = [isfinite(y) && low <= y <= top ? y : NaN for y in v]
    curves = Curve[]
    for c in 1:nchain
        push!(curves, Curve(1:r.first, inside(r.lprobs[1:r.first, c]); color="#d95319"))
        push!(curves, Curve(r.first:niter, inside(r.lprobs[r.first:end, c]); color="#0072bd"))
    end
    Figure(string(name, "_trace_lprob"), "DIME Convergence Diagnostics", 1, 1, [Panel("log posterior", curves)])
end
