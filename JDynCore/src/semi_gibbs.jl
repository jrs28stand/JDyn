# This file is part of JDyn.
#
# It follows matlab/{olsgibbs, surgibbs, mh_optimal_bandwidth, kernel_density_estimate}.m and matlab/distributions/rand_multivariate_normal.m of
# Dynare 7.2 (Copyright (C) 2004-2026 Dynare Team, GPL-3.0-or-later) and pydyn/semistructural/{gibbs, kde}.py, their translation in pydyn
# (GPL-3.0-or-later); modified in 2026.
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY; see
# the GNU General Public License (file LICENSE) for details.
#
# Gibbs samplers: `olsgibbs` (one equation, independent normal-gamma prior) and `surgibbs` (a system). The normal numbers are those of the run's
# stream in Dynare's order. The gamma numbers of `olsgibbs` are Octave's `randg`, which Dynare does not seed (src/replay.jl).
#
# The default mode computes the same draws to rounding with less work: `olsgibbs` factorises one k x k matrix per draw and takes the residual
# statistics from a QR factorisation made once; `surgibbs` computes the cross-products of the regressors once.

# ---------------------------------------------------------------------------------------------- posterior densities
"mh_optimal_bandwidth.m: Silverman's rule for a Gaussian kernel with the correction for repeated draws, on the draws in the order given."
function _ss_bandwidth(x::Vector{Float64})
    n = length(x)
    total = 0
    for i in 1:n
        j = i
        while j <= n && x[j] - x[i] < 2 * eps()
            j += 1
        end
        total += 2 * (j - i) - 1
    end
    p(a, b) = octave_exact() ? _gpow(a, b) : a^b
    h = 2 * sqrt(_ss_var(x)) * p(sqrt(pi) * (1 / (2 * sqrt(pi))) / (12 * n), 1 / 5)
    h * p(total / n, 1 / 5)
end

"""
kernel_density_estimate.m with a Gaussian kernel: `[abscissa density]` at `ng` points. As in Octave the points are counted from both ends, the draws are
spread on the grid one after the other, and the transforms are FFTW's, the product of the two taken with each product rounded.
Dynare places a draw by `ng` steps between the first and the last point, which are `ng - 1` steps apart: `replicate` (bug `kernel-density-grid-shift`).
"""
function _ss_kde(x::Vector{Float64}, h::Float64, ng::Int=512; replicate::Bool=false)
    w = _kde_take(ng)
    try
        _ss_kde!(w, x, h, ng, dynare_bug("kernel-density-grid-shift", replicate) ? ng : ng - 1)
    finally
        _kde_give(w)
    end
end
function _ss_kde!(w, x::Vector{Float64}, h::Float64, ng::Int, steps::Int)
    n = length(x)
    a, b = extrema(x)
    lo, hi = a - (b - a) / 3, b + (b - a) / 3
    grid = _olinspace(lo, hi, ng)
    inc = grid[2] - grid[1]
    xi, kk, ks, Q = w.xi, w.kk, w.ks, w.Q
    fill!(xi, 0.0)
    for v in x
        u = (v - lo) / (hi - lo) * steps
        k = floor(Int, u)
        t = u - k
        xi[k+1] += 1 - t
        xi[k+2] += t
    end
    c = 1 / sqrt(2 * pi)
    for i in 0:ng                                             # the kernel at i = -ng:ng-1; it depends on u^2 only
        u = (i * inc) / h
        v = c * _ss_exp(-0.5 * (u * u))
        kk[ng+1-i] = v
        i < ng && (kk[ng+1+i] = v)
    end
    s = _ss_sum(kk) * inc * n
    @inbounds for i in 1:ng                                   # circshift(kk / s, ng)
        ks[ng+i] = kk[i] / s; ks[i] = kk[ng+i] / s
    end
    A, B = w.A, w.B                                           # the transforms of real data: the other half is the conjugate
    _kde_fft!(w)
    m = 2ng
    @inbounds for k in 1:m
        if k <= ng + 1
            p, q = A[k], B[k]
        else
            p, q = conj(A[m-k+2]), conj(B[m-k+2])
        end
        Q[k] = complex(real(p) * real(q) - imag(p) * imag(q), real(p) * imag(q) + imag(p) * real(q))
    end
    _kde_bfft!(w)
    out = Matrix{Float64}(undef, ng, 2)
    @inbounds for i in 1:ng
        out[i, 1] = grid[i]; out[i, 2] = real(w.out[i]) / m
    end
    out
end

# Work space and plans of `_ss_kde`, kept for the next density: the statistics of the smoothed series ask for one per variable and period. FFTW's
# planner is not thread-safe, so the plans are made under the lock; each work space is used by one task at a time.
struct _KDEWork
    exact::Bool                                               # the system's FFTW (Octave mode)
    xi::Vector{Float64}; kk::Vector{Float64}; ks::Vector{Float64}
    A::Vector{ComplexF64}; B::Vector{ComplexF64}; Q::Vector{ComplexF64}; out::Vector{ComplexF64}
    pa::Any; pb::Any; pq::Any
end
const _KDE_POOL = Dict{Tuple{Int,Bool},Vector{_KDEWork}}()    # emptied in __init__
const _KDE_LOCK = ReentrantLock()
function _KDEWork(ng::Int, L)
    m = 2ng
    xi, kk, ks = zeros(m), zeros(m), zeros(m)
    A, B, Q, out = zeros(ComplexF64, ng + 1), zeros(ComplexF64, ng + 1), zeros(ComplexF64, m), zeros(ComplexF64, m)
    if L === false
        _KDEWork(false, xi, kk, ks, A, B, Q, out, FFTW.plan_rfft(ks; flags=FFTW.ESTIMATE), FFTW.plan_rfft(xi; flags=FFTW.ESTIMATE), FFTW.plan_bfft(Q; flags=FFTW.ESTIMATE))
    else
        r2c(x, y) = ccall(L.r2c, Ptr{Cvoid}, (Cint, Ptr{Float64}, Ptr{ComplexF64}, Cuint), m, x, y, _SS_FFTW_FLAGS)
        _KDEWork(true, xi, kk, ks, A, B, Q, out, r2c(ks, A), r2c(xi, B),
                 ccall(L.dft, Ptr{Cvoid}, (Cint, Ptr{ComplexF64}, Ptr{ComplexF64}, Cint, Cuint), m, Q, out, 1, _SS_FFTW_FLAGS))
    end
end
function _kde_take(ng::Int)
    L = octave_exact() ? _ss_fftw() : false
    lock(_KDE_LOCK) do
        v = get!(() -> _KDEWork[], _KDE_POOL, (ng, L !== false))
        isempty(v) ? _KDEWork(ng, L) : pop!(v)
    end::_KDEWork
end
_kde_give(w::_KDEWork) = (lock(() -> push!(_KDE_POOL[(length(w.xi) ÷ 2, w.exact)], w), _KDE_LOCK); nothing)
function _kde_fft!(w::_KDEWork)
    if w.exact
        ex = _ss_fftw().execute
        ccall(ex, Cvoid, (Ptr{Cvoid},), w.pa::Ptr{Cvoid}); ccall(ex, Cvoid, (Ptr{Cvoid},), w.pb::Ptr{Cvoid})
    else
        mul!(w.A, w.pa, w.ks); mul!(w.B, w.pb, w.xi)
    end
    nothing
end
function _kde_bfft!(w::_KDEWork)
    w.exact ? ccall(_ss_fftw().execute, Cvoid, (Ptr{Cvoid},), w.pq::Ptr{Cvoid}) : mul!(w.out, w.pq, w.Q)
    nothing
end

# The FFTW library of the system, which Octave uses, for Octave mode: the one of FFTW.jl is compiled with other instructions and rounds differently. It is
# opened in a namespace of its own (as LAPACK in reflapack.jl), or its calls of itself would go to the library of FFTW.jl.
const _SS_FFTW = Ref{Any}(nothing)                         # the functions used | false; reset in __init__
function _ss_fftw()
    r = _SS_FFTW[]
    r === nothing || return r
    _SS_FFTW[] = false
    Sys.islinux() || return false
    for f in _reflib_candidates("fftw3")
        h = ccall(:dlmopen, Ptr{Cvoid}, (Clong, Cstring, Cint), -1, f, 1)
        h == C_NULL && continue
        s = [_reflib_sym(h, x) for x in (:fftw_plan_dft_r2c_1d, :fftw_plan_dft_1d, :fftw_execute, :fftw_destroy_plan)]
        any(==(C_NULL), s) || return _SS_FFTW[] = (r2c=s[1], dft=s[2], execute=s[3], destroy=s[4])
    end
    false
end
const _SS_FFTW_FLAGS = UInt32((1 << 6) | (1 << 4))         # FFTW_ESTIMATE | FFTW_PRESERVE_INPUT
"The backward transform, not divided by the length."
function _ss_bfft(x::Vector{ComplexF64})
    L = octave_exact() ? _ss_fftw() : false
    L === false && return FFTW.plan_bfft(x; flags=FFTW.ESTIMATE) * x
    out = similar(x)
    p = ccall(L.dft, Ptr{Cvoid}, (Cint, Ptr{ComplexF64}, Ptr{ComplexF64}, Cint, Cuint), length(x), x, out, 1, _SS_FFTW_FLAGS)
    ccall(L.execute, Cvoid, (Ptr{Cvoid},), p); ccall(L.destroy, Cvoid, (Ptr{Cvoid},), p)
    out
end

function _ss_density(c::SemiRun, x::Vector{Float64})
    h, given = _ss_bandwidth(sort(x)), _ss_bandwidth(x)              # Dynare: on the draws as they come
    given != h && dynare_bug("gibbs-density-unsorted", c.rep) && (h = given)
    _ss_kde(x, h; replicate=c.rep)
end

_ss_isint(x) = x isa Real && isfinite(x) && x == trunc(x)
"Counts of a sampler: draws, draws left out, steps between the draws kept."
function _ss_counts(who, ndraws, discard, thin)
    0 <= discard < ndraws && thin >= 1 || merr("$who: needs thin >= 1 and 0 <= discarddraws < ndraws")
    Int(ndraws), Int(discard), Int(thin)
end

# ---------------------------------------------------------------------------------------------- olsgibbs
function _olsgibbs(c::SemiRun, ds::MDseries, eqtag::String, prior::Vector{Float64}, V0::Matrix{Float64}, s2, nu, ndraws, discard, thin, fitted, model_name,
                   param_names::SemiNames, ds_range)
    size(V0, 1) == size(V0, 2) == length(prior) ||
        merr("The 4th argument (BetaPriorVariance) must be a square matrix with the same dimension as the third argument (BetaPriorExpectation)")
    s2 isa Real || merr("The 5th argument (s2) must be a double")
    _ss_isint(nu) || merr("The 6th argument (nu) must be an integer")
    _ss_isint(ndraws) || merr("The 7th argument (ndraws) must be an integer")
    discard = something(discard, 0); thin = something(thin, 1)
    _ss_isint(discard) || merr("The 8th argument (discardeddraws), if provided, must be an integer")
    discard < ndraws || merr("The 8th argument (discardeddraws) must be smaller than the 7th argument (ndraws)")
    _ss_isint(thin) || merr("The 9th argument, must be an integer")
    ndraws, discard, thin = _ss_counts("olsgibbs", ndraws, discard, thin)
    fitted = _ss_check_fitted(fitted, "The 10th argument must be an Nx2 or Nx3 cell array")
    model_name === nothing && (model_name = eqtag)
    _ss_isname(model_name) || merr(model_name == eqtag ? "olsgibbs: '$model_name' is not a valid field name; pass model_name" : "The 11th argument must be a valid string")

    e = _ss_equations(c, _ss_data(ds, ds_range, "13th"), _ss_ast(c, [eqtag]), true, param_names)[1]
    X, y, names = e.X.data, e.Y.data[:, 1], e.X.names
    N, n = size(X, 1), length(names)
    n == length(prior) || merr("the length prior mean for beta must be the same as the number of parameters in the equation to be estimated.")
    n == 0 && merr("olsgibbs: there is no parameter to estimate in the equation")
    # eye(n)/V0: element by element for a diagonal prior variance (an infinite variance is a zero precision)
    Bi = isdiag(V0) ? diagm(Float64[v != 0 ? 1 / v : n == 1 ? Inf : 0.0 for v in diag(V0)]) :
         octave_exact() ? omrdivide(Matrix{Float64}(I, n, n), V0; warn=_ -> _ss_singular()) : _ss_solve(Matrix{Float64}(V0'), Matrix{Float64}(I, n, n))'
    draws = zeros((ndraws - discard) ÷ thin, n + 3)
    rng = _ss_rng(c, "olsgibbs")
    replay_current() === nothing && _unseeded_draws_notice()
    (octave_exact() ? _ols_draws_exact! : _ols_draws_fast!)(draws, rng, y, X, reshape(prior, 1, :), Matrix{Float64}(Bi), Float64(s2), Float64(nu), ndraws, discard, thin)

    o = _ss_slot(c, "olsgibbs", String(model_name))
    beta = [_ss_mean(draws[:, j]) for j in 1:n]
    V = _ss_cov(draws[:, 1:n])
    s2m, R2 = _ss_mean(draws[:, n+2]), _ss_mean(draws[:, n+3])
    o["draws"] = ret(draws)
    o["posterior"] = MStruct(["mean" => MStruct(["beta" => _ss_colm(beta), "h" => _ss_mean(draws[:, n+1])]),
                              "variance" => MStruct(["beta" => ret(V), "h" => _ss_var(draws[:, n+1])])])
    o["s2"], o["R2"] = s2m, R2
    fitname, f = _ss_fitted(fitted, eqtag, eqtag * "_olsgibbs_FIT")
    xb = SemiSeries(reshape(_ss_xb(X, beta), :, 1), [fitname], e.first, e.Y.freq)
    yhat = _ss_transform(f, _ss_add(xb, e.lhssub))
    o["Yhat"], o["YhatOrig"], o["Yobs"], o["resid"] = _ss_object(yhat), _ss_object(xb), _ss_object(e.Y), _ss_object(y .- xb.data[:, 1], [fitname], xb)
    ds = ds_merge(ds, _ss_object(yhat), true)
    o["posterior"]["density"] = MStruct(Pair{String,Any}[nm => _ss_density(c, draws[:, j]) for (j, nm) in enumerate(names)])
    pos = Int[_ss_param(c, nm) for nm in names]
    _setp!(c.h, pos, beta)
    o["pnames"] = _namecell(names)
    _ss_write_inc(c, "olsgibbs", model_name, pos, beta)
    _ss_noprint(c) || _ss_table("Bayesian estimation (with Gibbs sampling) of equation '$eqtag'",
        ["Dependent Variable: $(join(e.Y.names, ", "))", "No. Independent Variables: $n",
         "Observations: $N from $(_ss_date(e.first, e.Y.freq)) to $(_ss_date(e.last, e.Y.freq))\n"],
        ["s^2: $(_ss_f(s2m))", "R^2: $(_ss_f(R2))"], names, ["Posterior mean", "Posterior std."], hcat(beta, sqrt.(diag(V))))
    ds
end

"The loop of olsgibbs.m operation by operation."
function _ols_draws_exact!(out::Matrix{Float64}, rng, y::Vector{Float64}, X::Matrix{Float64}, prior::Matrix{Float64}, Bi::Matrix{Float64}, s2::Float64, nu::Float64,
                           ndraws::Int, discard::Int, thin::Int)
    n, df = size(X, 2), size(X, 1) + nu
    Y = reshape(y, :, 1)
    XtX, YtX, mB = _ss_mul(X, X; ta=true, same=true), _ss_mul(Y, X; ta=true), _ss_mul(prior, Bi)
    Id = Matrix{Float64}(I, n, n)
    vy, shape = _ss_var(y), fill(df / 2.0, 1, 1)
    h = 1.0 / s2 * nu
    period, line = 1, 0
    z = Matrix{Float64}(undef, 1, n)
    for i in 1:ndraws
        P = Bi .+ h .* XtX
        U = _ss_chol(Matrix{Float64}(omldivide(P, Id; warn=_ -> _ss_singular())))
        m = omrdivide(mB .+ h .* YtX, P; warn=_ -> _ss_singular())
        beta = m .+ _ss_mul(Random.randn!(rng, z), U)
        e = y .- vec(_ss_mul(X, permutedims(beta)))
        s2_ = (_ss_dot(e, e) + nu * s2) / df
        h = (2.0 / (df * s2_)) * replay_randg(shape, (1, 1), "double")[1]
        i <= discard && continue
        if period == thin
            line += 1; period = 1
            out[line, 1:n] = beta
            out[line, n+1], out[line, n+2], out[line, n+3] = h, s2_, 1 - _ss_var(e) / vy
        else
            period += 1
        end
    end
end

"""
The same draws: with J the reversal of the order, `chol(J P J) = R` gives `P^-1 = U'U` with `U = J R^-T J`, and the residual sum of squares is that of the
least-squares fit plus `|R_x (beta - b)|^2`.
"""
function _ols_draws_fast!(out::Matrix{Float64}, rng, y::Vector{Float64}, X::Matrix{Float64}, prior::Matrix{Float64}, Bi::Matrix{Float64}, s2::Float64, nu::Float64,
                          ndraws::Int, discard::Int, thin::Int)
    N, n = size(X)
    df = N + nu
    rev = n:-1:1
    F = qr(X)
    Rx = UpperTriangular(Matrix{Float64}(F.R))
    b0 = _ss_solve(Matrix{Float64}(F.R), (Matrix{Float64}(F.Q)' * y))
    e0 = y .- X * b0
    ssr0, ebar0, xbar = dot(e0, e0), sum(e0) / N, vec(sum(X; dims=1)) ./ N
    vy, shape = _ss_var(y), fill(df / 2.0, 1, 1)
    BiJ, XtXJ, mBJ, XtyJ = Bi[rev, rev], (X'X)[rev, rev], vec(prior * Bi)[rev], (X'y)[rev]
    P, b, z, beta, db, w = zeros(n, n), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n)
    recorded = replay_current() !== nothing
    a = df / 2.0
    h = 1.0 / s2 * nu
    period, line = 1, 0
    for i in 1:ndraws
        Random.randn!(rng, z)
        @. P = BiJ + h * XtXJ
        C = cholesky!(Symmetric(P); check=false)
        issuccess(C) || merr("chol: input matrix must be positive definite")
        @. b = mBJ + h * XtyJ
        # J P J = R'R: the mean is J (R \ (R' \ b)) and the deviation J (R \ J z)
        ldiv!(C.U', b)
        for j in 1:n; b[j] += z[n-j+1]; end
        ldiv!(C.U, b)
        for j in 1:n; beta[j] = b[n-j+1]; end
        @. db = beta - b0
        mul!(w, Rx, db)
        ssr = ssr0 + dot(w, w)
        s2_ = (ssr + nu * s2) / df
        g = recorded ? replay_randg(shape, (1, 1), "double")[1] : _gamma_sample(_REPLAY_RNG[], a)
        h = (2.0 / (df * s2_)) * g
        i <= discard && continue
        if period == thin
            line += 1; period = 1
            for j in 1:n; out[line, j] = beta[j]; end
            ebar = ebar0 - dot(xbar, db)
            out[line, n+1], out[line, n+2], out[line, n+3] = h, s2_, 1 - (ssr - N * ebar * ebar) / (N - 1) / vy
        else
            period += 1
        end
    end
end

# ---------------------------------------------------------------------------------------------- surgibbs
"Whether these names select something else than all the equations of the model in their order."
function _ss_selects(c::SemiRun, eqtags::Vector{String})
    isempty(eqtags) && return false
    all_ = [_ss_tag(e, "name") for e in _ss_ast(c, String[])]
    eqtags != all_
end

function _surgibbs(c::SemiRun, ds::MDseries, param_names::Vector{String}, beta0::Vector{Float64}, A::Matrix{Float64}, ndraws, discard, thin, eqtags::Vector{String}, model_name;
                   pnames::Cell=Cell(Any[param_names...], (1, length(param_names))))
    k = length(param_names)
    k > 0 || merr("The 2nd argument must be a cellstr")
    length(beta0) == k || merr("The 3rd argument must be a vector with the same length as param_names and the same ")
    size(A) == (k, k) && A == A' || merr("The 4th argument must be a symmetric matrix with the same dimension as beta0")
    _ss_isint(ndraws) || merr("The 5th argument must be an integer")
    if discard === nothing && thin === nothing && isempty(eqtags) && model_name === nothing
        dynare_bug("surgibbs-five-arguments", c.rep) && merr("'thin' undefined")
    end
    discard = something(discard, 0); thin = something(thin, 1)
    _ss_isint(discard) || merr("The 6th argument, if provided, must be an integer")
    _ss_isint(thin) || merr("The 7th argument, if provided, must be an integer")
    ndraws, discard, thin = _ss_counts("surgibbs", ndraws, discard, thin)
    if model_name === nothing
        model_name = "surgibbs_model_number_$(_ss_count(c, "surgibbs") + 1)"
    else
        _ss_isname(model_name) || merr("The 9th argument must be a valid string")
        _ss_selects(c, eqtags) && dynare_bug("surgibbs-tags-ignored", c.rep) && (eqtags = String[])
    end
    S = _ss_system(c, ds, param_names, eqtags, nothing)
    neqs, nobs, y = length(S.nobs), S.nobs[1], S.Y
    X = S.X[:, [something(findfirst(==(p), S.names), 0) for p in param_names]]
    o = _ss_slot(c, "surgibbs", String(model_name))
    o["dof"] = Float64(nobs)
    _ss_noprint(c) || println("surgibbs: estimating, please wait...")
    draws = zeros((ndraws - discard) ÷ thin, k)
    rng = _ss_rng(c, "surgibbs")
    scale = dynare_bug("surgibbs-wishart-scale", c.rep) ? Float64(nobs) : 1.0
    residsum = (octave_exact() ? _sur_draws_exact! : _sur_draws_fast!)(draws, rng, y, X, neqs, nobs, beta0, _ss_inv(A), scale, ndraws, discard, thin)

    kept = size(draws, 1)
    beta = [_ss_sum(draws[:, j]) / kept for j in 1:k]
    V = _ss_cov(draws)
    o["betadraws"] = ret(draws)
    o["posterior"] = MStruct(["mean" => MStruct(["beta" => _ss_colm(beta)]), "variance" => MStruct(["beta" => ret(V)])])
    yhat = _ss_xb(X, beta)
    resid = y .- yhat
    full = yhat .+ S.lhssub
    o["Yhat"], o["YhatOrig"], o["Yobs"], o["resid"] = _ss_colm(full), _ss_colm(yhat), _ss_colm(y), _ss_colm(resid)
    ds = ds_merge(ds, _ss_object(full, [model_name * "_FIT"], S.first), true)
    o["posterior"]["density"] = MStruct(Pair{String,Any}[nm => _ss_density(c, draws[:, j]) for (j, nm) in enumerate(param_names)])
    pos = Int[nm == "intercept" ? 0 : _ss_param(c, nm) for nm in param_names]
    on = findall(!=(0), pos)
    _setp!(c.h, pos[on], beta[on])
    o["param_idxs"], o["pnames"], o["neqs"] = _ss_colm(pos), pnames, Float64(neqs)
    s2 = _ss_dot(resid, resid) / nobs
    o["s2"] = s2
    E = reshape(residsum ./ kept, nobs, neqs)
    Sigma = _ss_mul(E, E; ta=true, same=true) ./ nobs
    # an equation without residual has no place in Sigma_e
    all(in(c.m.exo_names), S.residuals) && !dynare_bug("surgibbs-sigma-not-stored", c.rep) && _ss_set_sigma!(c, _ss_residuals(c, S.residuals), Sigma)
    R2 = _ss_system_r2(resid, y, _ss_inv(Matrix{Float64}(Sigma)), neqs)
    o["R2"] = R2
    _ss_write_inc(c, "surgibbs", model_name, pos, beta)
    _ss_noprint(c) || _ss_table("Gibbs Sampling on SUR",
        ["Model name: $model_name", "No. Equations: $neqs", "No. Independent Variables: $k", "Observations: $nobs"], ["s^2: $(_ss_f(s2))", "R^2: $(_ss_f(R2))"],
        param_names, ["Posterior mean", "Posterior std."], hcat(beta, sqrt.(diag(V))))
    ds
end

"The loop of surgibbs.m operation by operation; the sum of the residuals kept."
function _sur_draws_exact!(out::Matrix{Float64}, rng, y::Vector{Float64}, X::Matrix{Float64}, neqs::Int, nobs::Int, beta0::Vector{Float64}, A::Matrix{Float64}, scale::Float64,
                           ndraws::Int, discard::Int, thin::Int)
    k = size(X, 2)
    Y, B0, Xt = reshape(y, :, 1), reshape(beta0, :, 1), Matrix{Float64}(permutedims(X))
    Ab0 = _ss_mul(A, B0)
    beta = copy(B0)
    residsum = zeros(length(y))
    period, line = 1, 0
    left(L, Z) = Matrix{Float64}(permutedims(_ss_kronleft(permutedims(L), Z)))               # Z' * kron(L, eye(nobs))
    for i in 1:ndraws
        resid = y .- vec(_ss_mul(X, beta))
        E = reshape(resid, nobs, neqs)
        S = Matrix{Float64}(_ss_mul(E, E; ta=true, same=true))
        W0 = _ss_inv(Matrix{Float64}(_bv_rand_inverse_wishart(rng, neqs, nobs, _ss_chol(_ss_inv(scale == 1.0 ? S : S ./ scale)))))
        T = Matrix{Float64}(_ss_mul(left(W0, X), X))
        Ob = _ss_inv(T .+ A)
        W = Matrix{Float64}(omldivide(T, Xt; warn=_ -> _ss_singular()))
        bhat = _ss_mul(left(W0, Matrix{Float64}(permutedims(W))), Y)
        bbar = _ss_mul(Ob, _ss_mul(T, bhat) .+ Ab0)
        U = _ss_chol(Ob)
        beta = Matrix{Float64}(permutedims(permutedims(bbar) .+ _ss_mul(_bv_randn(rng, 1, k), U)))
        i <= discard && continue
        if period == thin
            line += 1; period = 1
            out[line, :] = beta
            residsum .+= resid
        else
            period += 1
        end
    end
    residsum
end

"The same draws: `inv(Omega) = G'G` with `G = Z chol(inv(S))`, so no inverse of Omega is formed."
function _sur_draws_fast!(out::Matrix{Float64}, rng, y::Vector{Float64}, X::Matrix{Float64}, neqs::Int, nobs::Int, beta0::Vector{Float64}, A::Matrix{Float64}, scale::Float64,
                          ndraws::Int, discard::Int, thin::Int)
    k = size(X, 2)
    block(i) = (i-1)*nobs+1:i*nobs
    XX = [X[block(i), :]' * X[block(j), :] for i in 1:neqs, j in 1:neqs]
    Xy = [X[block(i), :]' * y[block(j)] for i in 1:neqs, j in 1:neqs]
    Ab0 = A * beta0
    beta = copy(beta0)
    residsum = zeros(length(y))
    period, line = 1, 0
    T, b = zeros(k, k), zeros(k)
    for i in 1:ndraws
        resid = y .- X * beta
        E = reshape(resid, nobs, neqs)
        S = E' * E
        G = _bv_randn(rng, nobs, neqs) * _ss_chol(_ss_inv(S ./ scale))
        W = G' * G
        T .= A; b .= Ab0
        for q in 1:neqs, p in 1:neqs
            T .+= W[p, q] .* XX[p, q]
            b .+= W[p, q] .* Xy[p, q]
        end
        Ob = _ss_inv((T .+ T') ./ 2)
        beta = Ob * b .+ _ss_chol(Ob)' * vec(_bv_randn(rng, 1, k))
        i <= discard && continue
        if period == thin
            line += 1; period = 1
            out[line, :] = beta
            residsum .+= resid
        else
            period += 1
        end
    end
    residsum
end
