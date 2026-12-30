# The numbers of the `sbvar` command: a structural VAR with constant parameters under the prior of Sims and Zha: growth tables, impulse
# responses, forecasts and the marginal data density by Chib's identity with the Gibbs sampler of Waggoner and Zha (2003).
#
# Ported from pydyn (pydyn/ms_sbvar/{sbvar,_gibbs}.py), which follows matlab/ms-sbvar/{sbvar,ms_mardd,msstart2,msstart_setup}.m of Dynare
# 7.2 (Copyright (C) 2011-2026 Dynare Team) and, from contrib/ms-sbvar/TZcode/MatlabFiles, fn_calyrqm.m, fn_datana.m, fn_dataext.m,
# fn_impulse.m, fn_forecast.m, fn_varoots.m, fn_gibbsrvar_setup.m and fn_gibbsrvar.m (Copyright (C) 1997-2012 Tao Zha, Daniel Waggoner);
# GPL-3.0-or-later, modified in 2026. The parts of msstart2.m that can never run (forecasts under conditions: the number of conditions is
# set to 0 there) are not ported.

# ------------------------------------------------------------------------------------------------ dates and growth rates
"`fn_calyrqm.m`: the (year, subperiod) rows from `first` to `last_`."
function _ms_calendar(freq, first_, last_)
    first_[1] > last_[1] && _ms_err("Eyrqm(1) must be equal to or greater than Byrqm(1)")
    first_[1] == last_[1] && first_[2] > last_[2] && _ms_err("Eyrqm(2) must be equal to or greater than Byrqm(2) because of the same year")
    n = (last_[1] - first_[1]) * freq + last_[2] - first_[2] + 1
    out = zeros(n, 2)
    for i in 1:n
        t = first_[1] * freq + first_[2] - 1 + i - 1
        out[i, 1] = fld(t, freq); out[i, 2] = mod(t, freq) + 1
    end
    out
end

"The row of `date` (the first of its year when the subperiod is 0)."
function _ms_row(table, date, name)
    at = findfirst(==(date[1]), view(table, :, 1))
    (at === nothing || (name == "Byrqm" && date[2] > 0 && date[2] < table[at, 2])) &&
        _ms_err("$name is outside the date range indicated by xdatae(:,1:2)!")
    Int(at + (date[2] > 0 ? date[2] - table[at, 2] : 0))
end

"`fn_dataext.m`."
_ms_between(table, first_, last_) = table[_ms_row(table, first_, "Byrqm"):_ms_row(table, last_, "Eyrqm"), :]

"""
`fn_datana.m`: `(annual, by period)` growth over the same period of the last year, in percent, for the variables `logs` and levels times
100 for the others; every row starts with its date (year, subperiod; 0 for annual averages).
"""
function _ms_growth_tables(table, freq, logs::Vector{Int}, first_=nothing, last_=nothing)
    size(table, 1) < 2 * freq && _ms_err("We need at least two years of xdatae to get annual rates.  Check xdatae!!")
    x, year1 = first_ === nothing ? (table, Int(table[freq+1, 1])) : (_ms_between(table, first_, last_), first_[1] + 1)
    v = x[:, 3:end]
    levels = setdiff(1:size(v, 2), logs)
    function rates(a, lag)
        g = a[lag+1:end, :]
        for j in logs, i in axes(g, 1)
            g[i, j] = 100 * (_mexp(a[lag+i, j] - a[i, j]) - 1)
        end
        g[:, levels] .*= 100
        g
    end
    years = size(x, 1) ÷ freq
    means = zeros(years, size(v, 2))
    for i in 1:years, j in axes(v, 2)
        means[i, j] = _ssum(view(v, (i-1)*freq+1:i*freq, j)) / freq
    end
    annual = hcat(Float64.(year1 .+ (0:years-2)), zeros(years - 1), rates(means, 1))
    annual, hcat(x[freq+1:end, 1:2], rates(v, freq))
end

# ------------------------------------------------------------------------------------------------ impulse responses and forecasts
"`fn_impulse.m`: `imf[t, (shock-1)*nvar + variable]`."
function _ms_impulse(B, A0inv, nlags, steps)
    n = size(A0inv, 1)
    Ah = Matrix(permutedims(B))
    M = zeros(n * (steps + nlags + 1), n)
    M[1:n, :] = permutedims(A0inv)
    out = zeros(steps, n * n)
    out[1, :] = vec(M[1:n, :])
    for t in 1:steps-1
        m = n * min(t, nlags)
        new = _ms_mul(Ah[:, 1:m], M[1:m, :])
        M[n+1:n*(t+1), :] = M[1:n*t, :]
        M[1:n, :] = new
        out[t+1, :] = vec(new)
    end
    out
end

"`fn_forecast.m`: point forecasts from the regressors `last_` (lags, constant)."
function _ms_forecast_path(B, last_, nvar, steps)
    x = copy(last_)
    out = zeros(steps, nvar)
    K = length(x)
    for t in 1:steps
        out[t, :] = vec(_ms_mul(reshape(x, 1, :), B))
        x[nvar+1:K-1] = x[1:K-1-nvar]
        x[1:nvar] = out[t, :]
    end
    out
end

"`fn_varoots.m`: the eigenvalues of the companion matrix."
function _ms_inverse_roots(B, nvar, nlags)
    m = nvar * (nlags - 1)
    A = zeros(nvar * nlags, nvar * nlags)
    A[1:nvar, :] = permutedims(B[1:nvar*nlags, :])
    A[nvar+1:end, 1:m] = Matrix{Float64}(I, m, m)
    _aim_eig(A; vectors=false)[1]
end

# ------------------------------------------------------------------------------------------------ the Gibbs sampler
const _MS_BUFFER = 1000

"The vector orthogonal to the other columns of `A0` (section 4.3 of the paper), not normalised."
function _ms_direction(A0, i)
    X = copy(A0)
    X[:, i] .= 0.0
    n = size(X, 1)
    LU = _rgetrf(Matrix(permutedims(X)))[1]
    j = findfirst(k -> abs(LU[k, k]) < eps(), 1:n)
    j === nothing && _ms_err("fn_gibbsrvar: the other columns of A0 leave no direction")
    w = zeros(n)
    w[j] = 1.0
    if j > 1
        w[1:j-1] = omldivide(-Matrix(UpperTriangular(LU[1:j-1, 1:j-1])), LU[1:j-1, j])
    end
    w
end

"`[A0, W] = fn_gibbsrvar(...)`: new draws of the columns from `k` on, in place; returns `W` of column `k`."
function _ms_sweep!(A0::Matrix{Float64}, UT, fss::Int, k::Int, rng)
    sd = sqrt(1 / fss)
    keep = zeros(0, 0)
    r = Vector{Float64}(undef, fss + 1)
    u1 = Vector{Float64}(undef, 1)
    for i in k:length(UT)
        w0 = vec(_ms_mul(UT[i], reshape(_ms_direction(A0, i), :, 1); ta=true))
        q = length(w0)
        s = 0.0
        for t in w0
            s += q == 1 ? _gpow(t, 2.0) : t * t
        end
        W = oqr_q(reshape(w0 ./ sqrt(s), :, 1))
        beta = zeros(q)
        if q > 1
            z = Random.randn!(rng, Vector{Float64}(undef, q - 1))
            beta[2:end] = sd .* z
        end
        Random.randn!(rng, r)
        ss = 0.0
        for v in r
            x = sd * v
            ss += x * x
        end
        Random.rand!(rng, u1)
        beta[1] = u1[1] < 0.5 ? sqrt(ss) : -sqrt(ss)
        A0[:, i] = _ms_mv(UT[i], _ms_mv(W, beta))
        i == k && (keep = W)
    end
    keep
end

# The default mode's sampler: the same steps with the same random numbers, written out on small arrays that are kept (the sums in another order)
struct _MsGibbs
    X::Matrix{Float64}
    w::Vector{Float64}
    v::Vector{Float64}
    beta::Vector{Float64}
    r::Vector{Float64}
    u1::Vector{Float64}
    z::Vector{Vector{Float64}}                       # by length: the normals of the directions
end
_MsGibbs(n::Int, fss::Int) = _MsGibbs(zeros(n, n), zeros(n), zeros(n), zeros(n), zeros(fss + 1), zeros(1), [zeros(q) for q in 0:n])

"`_ms_direction` into `g.w`: the null vector of `A0'` without its row `i`, from Gaussian elimination with row exchanges."
function _ms_direction!(g::_MsGibbs, A0::Matrix{Float64}, i::Int)
    X, w = g.X, g.w
    n = size(X, 1)
    @inbounds for c in 1:n, r in 1:n; X[r, c] = r == i ? 0.0 : A0[c, r]; end
    at = 0
    @inbounds for k in 1:n
        p = k
        for r in k+1:n; abs(X[r, k]) > abs(X[p, k]) && (p = r); end
        if p != k
            for c in 1:n; X[k, c], X[p, c] = X[p, c], X[k, c]; end
        end
        d = X[k, k]
        abs(d) < eps() && (at = k; break)                       # the first pivot that vanishes
        for r in k+1:n
            f = X[r, k] /= d
            f == 0.0 && continue
            for c in k+1:n; X[r, c] -= f * X[k, c]; end
        end
    end
    at == 0 && _ms_err("fn_gibbsrvar: the other columns of A0 leave no direction")
    fill!(w, 0.0)
    w[at] = 1.0
    @inbounds for r in at-1:-1:1
        t = -X[r, at]
        for c in r+1:at-1; t -= X[r, c] * w[c]; end
        w[r] = t / X[r, r]
    end
    w
end

function _ms_sweep!(g::_MsGibbs, A0::Matrix{Float64}, UT, fss::Int, k::Int, rng)
    sd = sqrt(1 / fss)
    keep = zeros(0, 0)
    n, v, beta, r = size(A0, 1), g.v, g.beta, g.r
    @inbounds for i in k:length(UT)
        U = UT[i]::Matrix{Float64}
        w = _ms_direction!(g, A0, i)
        q = size(U, 2)
        s = 0.0
        for a in 1:q
            t = 0.0
            for b in 1:n; t += U[b, a] * w[b]; end
            v[a] = t; s += t * t
        end
        s = sqrt(s)
        for a in 1:q; v[a] /= s; end
        # the orthogonal matrix of the QR decomposition of v: I - tau h h', h = (1, v[2:q] / (v[1] - b))
        x = 0.0
        for a in 2:q; x += v[a] * v[a]; end
        tau = 0.0
        if x > 0
            b = -copysign(sqrt(v[1] * v[1] + x), v[1])
            tau = (b - v[1]) / b
            f = 1 / (v[1] - b)
            for a in 2:q; v[a] *= f; end
        end
        v[1] = 1.0
        if q > 1
            z = Random.randn!(rng, g.z[q])                    # q - 1 numbers
            for a in 2:q; beta[a] = sd * z[a-1]; end
        end
        Random.randn!(rng, r)
        ss = 0.0
        for y in r
            y1 = sd * y
            ss += y1 * y1
        end
        Random.rand!(rng, g.u1)
        beta[1] = g.u1[1] < 0.5 ? sqrt(ss) : -sqrt(ss)
        i == k && (keep = Float64[(a == b ? 1.0 : 0.0) - tau * v[a] * v[b] for a in 1:q, b in 1:q])
        t = 0.0
        for a in 1:q; t += v[a] * beta[a]; end
        t *= tau
        for b in 1:n; A0[b, i] = 0.0; end
        for a in 1:q
            c = beta[a] - t * v[a]
            for b in 1:n; A0[b, i] += U[b, a] * c; end
        end
    end
    keep
end

"`_ms_density` with LAPACK's factorisations; `T` the factorisation of `Tinv`."
function _ms_density_fast(W::Matrix{Float64}, T, b::Vector{Float64}, fss, constant, lg, l2pi)
    V = ldiv!(T, W)
    F = lu(V; check=false)
    issuccess(F) || return nothing
    beta = F \ b
    det_ = 1.0
    for i in axes(V, 1); det_ *= F.factors[i, i]; end
    R = UpperTriangular(qr!(permutedims(V)).R)
    x = ldiv!(R, ldiv!(R', copy(b)))
    lo(v) = _mlog(abs(v))
    constant - lo(det_) - 0.5 * (length(b) - 1) * l2pi - 0.5 * (fss + 1) * lo(2.0) - lg + fss * lo(beta[1]) - 0.5 * fss * dot(b, x)
end

"The log of `p(a_k | Y, a_others)` at the free parameters `b` (p. 71 of Zha's note \"Forecast (II)\")."
function _ms_density(W, Tinv, b, fss, constant, lg, l2pi)
    V = omldivide(Tinv, W)
    beta = omldivide(V, b)
    R = _ms_qr_r(Matrix(permutedims(V)))
    det_ = octave_inv_det_rcond(V, false)[2]
    x = omldivide(R, vec(omldivide_upper_trans(R, reshape(b, :, 1))))
    lo(v) = _mlog(abs(v))
    constant - lo(det_) - 0.5 * (length(b) - 1) * l2pi - 0.5 * (fss + 1) * lo(2.0) - lg + fss * lo(beta[1]) - _ms_dot((0.5 * fss) .* b, x)
end

"Column `k` of `ms_mardd.m`: `burn` draws thrown away, then the density at `b` after each of `draws` more."
function _ms_densities(A0, UT, Tinv, b, k, fss, burn, draws, rng, constant, lg, l2pi, say)
    A = copy(A0)
    out = zeros(draws)
    g = octave_exact() ? nothing : _MsGibbs(size(A0, 1), fss)
    T = g === nothing ? nothing : lu(Matrix{Float64}(Tinv); check=false)
    for i in 1:burn+draws
        W = g === nothing ? _ms_sweep!(A, UT, fss, k, rng) : _ms_sweep!(g, A, UT, fss, k, rng)
        if i > burn
            d = g === nothing || !issuccess(T) ? nothing : _ms_density_fast(copy(W), T, b, fss, constant, lg, l2pi)
            out[i-burn] = d === nothing ? _ms_density(W, Tinv, b, fss, constant, lg, l2pi) : d
        end
        if burn > 0
            j, what = i < burn ? (i, "1st tossed-away") : (i - burn, "usable")
            j % _MS_BUFFER == 0 && say("\nThe $(k)th column or equation in A0 with $j $what draws in Gibbs")
        end
    end
    out
end

# ------------------------------------------------------------------------------------------------ the marginal data density
"The five pieces of Chib's identity and the marginal data density, with the names of `ms_mardd.m`."
struct MsDensity
    vlog_a0p::Float64
    vlog_Y_a::Float64
    logMarLHres::Float64
    vlog_a0_Yao::Vector{Float64}
    vlog_ap_Ya0::Float64
    vlogY::Float64
end

function _ms_log_abs_det(A)
    d = octave_inv_det_rcond(A, false)[2]
    isfinite(d) && d != 0 ? _mlog(abs(d)) : logabsdet(A)[1]
end

"""
`ms_mardd.m`: the log of the marginal data density at the posterior mode. Random numbers: for every draw and every equation from `k` on,
`randn(n0-1)`, `randn(fss+1)` and `rand(1)`.
"""
function _ms_log_mdd(est::MsEstimate, rng, say; ndraws1=1000, ndraws2=10000)
    d, p, A0, Ap = est.data, est.post, est.A0, est.Aplus
    n, fss = size(d.y, 2), _ms_fss(d)
    isempty(p.Pt) && _ms_err("'H0invtld' undefined (sbvar(no_bayesian_prior): the marginal data density needs the prior)")
    l2pi = _mlog(2 * pi)
    quad(a, M, b) = _ms_mul(_ms_mul(reshape(a, :, 1), M; ta=true), reshape(b, :, 1))[1]
    prior = fit = apost = 0.0
    for k in 1:n
        a, f = A0[:, k], Ap[:, k]
        b = vec(_ms_mul(est.U[k], reshape(a, :, 1); ta=true))
        g = vec(_ms_mul(est.V[k], reshape(f, :, 1); ta=true))
        gbar = _ms_mv(p.Pt[k], b)
        fit -= 0.5 * (quad(a, d.yty, a) - quad(2 .* f, d.xty, a) + quad(f, d.xtx, f))
        prior = prior - 0.5 * (length(b) + length(g)) * l2pi + 0.5 * _ms_log_abs_det(p.H0invt[k]) + 0.5 * _ms_log_abs_det(p.Hpinvt[k]) -
                0.5 * (quad(b, p.H0invt[k], b) + quad(g .- gbar, p.Hpinvt[k], g .- gbar))
        t = g .- _ms_mv(p.P[k], b)
        apost -= _ms_dot(0.5 .* t, _ms_mv(p.Hpinv[k], t))
    end
    say("vlog_a0p = " * _ms_fmt("%.5g", prior))
    like = -0.5 * n * fss * l2pi + fss * _ms_log_abs_det(A0) + fit
    ada = _ssum(map(_mlog, _ms_lu_absdiag(A0)))
    e = _ms_mul(d.y, A0) .- _ms_mul(d.phi, Ap)
    check = 0.0
    for t in 1:fss
        et = e[t, :]
        check = check - (0.5 * n) * l2pi + ada - _ms_dot(0.5 .* et, et)
    end
    say("vlog_Y_a = " * _ms_fmt("%.5g", like) * "\nlogMarLHres = " * _ms_fmt("%.5g", check))
    dets = 0.0
    for k in 1:n
        dets += 0.5 * _ms_log_abs_det(p.Hpinv[k])
    end
    aplus = -0.5 * sum(v -> size(v, 2), est.V) * l2pi + dets + apost

    Tinv = [_ms_chol(H ./ fss) for H in p.H0inv]
    UT = [omrdivide(u, T) for (u, T) in zip(est.U, Tinv)]
    modes = [vec(_ms_mul(est.U[k], A0[:, k:k]; ta=true)) for k in 1:n]
    at = zeros(n)
    lg = _glgamma(0.5 * (fss + 1))
    for k in 1:n
        constant = 0.5 * (fss + length(modes[k])) * _mlog(Float64(fss))
        k == n && say("\nThe last(6th) column or equation in A0 with no Gibbs draws")
        n1, n2 = k < n ? (ndraws1, ndraws2) : (0, 1)
        v = _ms_densities(A0, UT, Tinv[k], modes[k], k, fss, n1, n2, rng, constant, lg, l2pi, say)
        if k < n
            top = maximum(v)
            at[k] = top - _mlog(Float64(ndraws2)) + _mlog(_ssum(map(x -> _mexp(x - top), v)))
        else
            at[k] = v[1]
        end
    end
    MsDensity(prior, like, check, at, aplus, prior + like - _ssum(at) - aplus)
end
