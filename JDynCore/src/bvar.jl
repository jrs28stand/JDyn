# Bayesian VARs a la Sims: `bvar_density`, `bvar_forecast`, `bvar_irf`, and `bvar.density/forecast/irf/toolbox` in MATLAB lines.
#
# Ported from pydyn (pydyn/bvar.py, pydyn/results_bvar.py), which follows matlab/+bvar/{density,forecast,irf,graph_init,toolbox}.m and
# matlab/distributions/{rand_inverse_wishart,rand_matrix_normal}.m of Dynare 7.2 (Copyright (C) 2003-2007 Christopher Sims,
# Copyright (C) 2007-2026 Dynare Team, GPL-3.0-or-later), modified in 2026. See docs/BVAR.md.
#
# In Octave mode every product, factorisation and sum is Octave's; otherwise Julia's. The random numbers are drawn from the run's stream
# in Dynare's order in both modes.

_bv_err(msg) = throw(ModelError(msg, :dynare))

# ------------------------------------------------------------------------------------------------- arithmetic
_bv_mul(A, B; ta=false, tb=false, same=false) = octave_exact() ? omtimes(A, B; ta=ta, tb=tb, same=same) :
    Matrix{Float64}((ta ? A' : A) * (tb ? B' : B))
_bv_pow(x, y) = octave_exact() ? _gpow(Float64(x), Float64(y)) : Float64(x)^Float64(y)
_bv_log(x) = octave_exact() ? _mlog(Float64(x)) : log(Float64(x))

"`sum(A)` down the columns, from the first element on."
function _bv_colsum(A::AbstractMatrix{Float64})
    s = zeros(size(A, 2))
    @inbounds for j in axes(A, 2)
        t = 0.0
        for i in axes(A, 1)
            t += A[i, j]
        end
        s[j] = t
    end
    s
end
_bv_colmean(A) = _bv_colsum(A) ./ size(A, 1)

"`chol(A)`: the upper factor."
function _bv_chol(A::AbstractMatrix{Float64})
    try
        octave_exact() ? ochol(A) : Matrix{Float64}(cholesky(Symmetric(A)).U)
    catch e
        e isa LinearAlgebra.PosDefException || rethrow()
        _bv_err("chol: input matrix must be positive definite")
    end
end

"`[R, p] = chol(A)`: the factor, or its leading part where `A` is not positive definite."
function _bv_partial_chol(A::Matrix{Float64})
    for n in size(A, 1):-1:1
        B = A[1:n, 1:n]
        F = if octave_exact()
            R, info = _rpotrf(Matrix(UpperTriangular(B)), 'U')
            info == 0 ? Matrix(UpperTriangular(R)) : nothing
        else
            C = cholesky(Symmetric(B); check=false)
            issuccess(C) ? Matrix{Float64}(C.U) : nothing
        end
        F === nothing || return F
    end
    zeros(0, 0)
end

"`[U, S, V] = svd(X, 0)` of a matrix with at least as many rows as columns (Octave: `dgesvd` with jobu = jobvt = 'S')."
function _bv_svd(X::Matrix{Float64})
    all(isfinite, X) || _bv_err("svd: cannot take SVD of matrix containing Inf or NaN values")
    if !octave_exact()
        F = svd(X)
        return F.U, F.S, Matrix{Float64}(F.V)
    end
    a = copy(X)
    m, n = size(a)
    k = min(m, n)
    s = zeros(max(1, k)); u = zeros(m, k); vt = zeros(k, n)
    info = Ref{Int32}(0)
    wq = zeros(1)
    call(work, lwork) = ccall(_rsym(:dgesvd_), Cvoid, (Ref{UInt8}, Ref{UInt8}, _BI, _BI, Ptr{Float64}, _BI, Ptr{Float64}, Ptr{Float64}, _BI, Ptr{Float64}, _BI,
                                                       Ptr{Float64}, _BI, Ptr{Int32}, Csize_t, Csize_t),
                              UInt8('S'), UInt8('S'), m, n, a, max(1, m), s, u, max(1, m), vt, max(1, k), work, lwork, info, 1, 1)
    call(wq, -1)
    lwork = max(1, Int(wq[1]))
    call(zeros(lwork), lwork)
    info[] == 0 || _bv_err("svd: the decomposition failed")
    u, s[1:k], Matrix{Float64}(permutedims(vt))
end

_bv_csqrt(z::ComplexF64) = ccall(:csqrt, ComplexF64, (ComplexF64,), z)

"`sqrtm_utri_inplace` of Octave's sqrtm.cc: the square root of an upper triangular matrix, in place."
function _bv_sqrtm_utri!(T::Matrix{ComplexF64})
    @inbounds for j in axes(T, 1)
        T[j, j] != 0 && (T[j, j] = _bv_csqrt(T[j, j]))
        for i in j-1:-1:1
            if T[i, j] != 0
                d = T[i, i] + T[j, j]
                q = real(d) * real(d) + imag(d) * imag(d)
                z = T[i, j]
                T[i, j] = complex((real(z) * real(d) + imag(z) * imag(d)) / q, (imag(z) * real(d) - real(z) * imag(d)) / q)
            end
            for k in 1:i-1
                a, b = T[k, i], T[i, j]
                T[k, j] -= complex(real(a) * real(b) - imag(a) * imag(b), real(a) * imag(b) + imag(a) * real(b))
            end
        end
    end
    T
end

"""
Octave's `sqrtm(A)` of a real square matrix (sqrtm.cc): in real arithmetic for a triangular matrix with a non-negative diagonal, else by
the complex Schur form (`zgeesx`), the imaginary part dropped where it is rounding. Outside Octave mode: the symmetric square root
(`A` is a covariance matrix here).
"""
function _bv_sqrtm(A::Matrix{Float64})
    n = size(A, 1)
    if !octave_exact()
        F = eigen(Symmetric(A))
        return F.vectors * Diagonal(sqrt.(max.(F.values, 0.0))) * F.vectors'
    end
    up = all(A[i, j] == 0 for j in 1:n for i in j+1:n)
    lo = all(A[i, j] == 0 for j in 1:n for i in 1:j-1)
    if (up || lo) && !any(A[i, i] < 0 for i in 1:n)
        T = Matrix{ComplexF64}(up ? A : permutedims(A))
        _bv_sqrtm_utri!(T)
        return real.(up ? T : permutedims(T))
    end
    T = Matrix{ComplexF64}(A)
    U = zeros(ComplexF64, n, n); w = zeros(ComplexF64, n); work = zeros(ComplexF64, max(1, 8n))
    rwork = zeros(max(1, n)); bwork = zeros(Int32, max(1, n))
    sdim = Ref{Int32}(0); info = Ref{Int32}(0); rce = Ref(0.0); rcv = Ref(0.0)
    ccall(_rsym(:zgeesx_), Cvoid, (Ref{UInt8}, Ref{UInt8}, Ptr{Cvoid}, Ref{UInt8}, _BI, Ptr{ComplexF64}, _BI, Ptr{Int32}, Ptr{ComplexF64},
                                   Ptr{ComplexF64}, _BI, Ptr{Float64}, Ptr{Float64}, Ptr{ComplexF64}, _BI, Ptr{Float64}, Ptr{Int32}, Ptr{Int32},
                                   Csize_t, Csize_t, Csize_t),
          UInt8('V'), UInt8('N'), C_NULL, UInt8('N'), n, T, max(1, n), sdim, w, U, max(1, n), rce, rcv, work, length(work), rwork, bwork, info, 1, 1, 1)
    info[] == 0 || _bv_err("sqrtm: zgeesx failed (info $(info[]))")
    _bv_sqrtm_utri!(T)
    X = _bv_zgemm(_bv_zgemm(U, T), Matrix{ComplexF64}(U'))
    cutoff = 10 * n * eps() * maximum(sum(abs, A; dims=1))
    maximum(sum(abs ∘ imag, X; dims=1)) <= cutoff ? real.(X) : _bv_err("bvar_irf: the square root of the covariance matrix is not real")
end

"The complex product as the reference `zgemm` adds it up, on real and imaginary parts."
function _bv_zgemm(A::Matrix{ComplexF64}, B::Matrix{ComplexF64})
    C = zeros(ComplexF64, size(A, 1), size(B, 2))
    @inbounds for j in axes(B, 2), l in axes(B, 1)
        br, bi = real(B[l, j]), imag(B[l, j])
        (br == 0 && bi == 0) && continue
        for i in axes(A, 1)
            ar, ai = real(A[i, l]), imag(A[i, l])
            C[i, j] += complex(br * ar - bi * ai, br * ai + bi * ar)
        end
    end
    C
end

# ------------------------------------------------------------------------------------------------- toolbox.m
"`options_.bvar_prior_*`."
struct BvarPrior
    tau::Float64
    decay::Float64
    lambda::Float64
    mu::Float64
    omega::Int
    flat::Float64
    train::Int
end

"`posterior` and `prior` of toolbox.m: degrees of freedom and scale of the inverse Wishart, `inv(X'X)`, coefficients."
struct BvarDist
    df::Float64
    S::Matrix{Float64}
    XXi::Matrix{Float64}
    PhiHat::Matrix{Float64}
end

"""
`[ydum, xdum, breaks] = varprior(...)`: blocks of `nlags + 1` rows, one per variable and lag (the Minnesota prior), then `omega` times
one per variable (the prior on the variances).
"""
function _bv_dummies(ny, nx, nlags, p::BvarPrior, sig)
    n = nlags + 1
    nblocks = ny * nlags + (p.omega > 0 ? p.omega * ny : 0)
    ydum = zeros(n * nblocks, ny)
    at = 0
    for iv in 1:ny                                   # reshape([lags+1, nv, lags*nv]): the lag runs fastest
        for il in 1:nlags
            block = zeros(n, ny)
            block[il+1, iv] = _bv_pow(il, p.decay) * sig[iv]
            il == 1 && (block[1, iv] = sig[iv])
            ydum[at+1:at+n, :] = p.tau .* block[n:-1:1, :]
            at += n
        end
    end
    for _ in 1:max(p.omega, 0), j in 1:ny
        ydum[at+n, j] = sig[j]
        at += n
    end
    ydum, zeros(n * nblocks, nx), collect(n .* (1:nblocks-1))
end

"""
`var = rfvar3(...)`: `(B, u, inv(X'X))` of the regression on `nlags` lags and `xdata`; `breaks`: the numbers of rows after which a new
sample starts (its first `nlags` rows are initial conditions only).
"""
function _bv_regression(ydata::Matrix{Float64}, nlags::Int, xdata::Matrix{Float64}, breaks, lambda, mu)
    T, ny = size(ydata)
    nx = size(xdata, 2)
    ends = [0; breaks; T]
    smpl = Int[]
    for i in 1:length(ends)-1
        append!(smpl, ends[i]+nlags+1:ends[i+1])
    end
    X = zeros(length(smpl), ny * nlags + nx)
    for j in 1:nlags
        X[:, (j-1)*ny+1:j*ny] = ydata[smpl .- j, :]
    end
    X[:, ny*nlags+1:end] = xdata[smpl, :]
    y = ydata[smpl, :]
    if lambda != 0 || mu > 0
        ybar, xbar = _bv_colmean(ydata[1:nlags, :]), _bv_colmean(xdata[1:nlags, :])
        if lambda != 0
            lam = abs(lambda)
            row = [repeat(ybar, nlags); lambda > 0 ? xbar : zeros(nx)]
            X = vcat(X, permutedims(lam .* row))
            y = vcat(y, permutedims(lam .* ybar))
        end
        if mu > 0
            D = Matrix{Float64}(Diagonal(ybar))
            X = vcat(X, hcat(repeat(D, 1, nlags), zeros(ny, nx)) .* mu)
            y = vcat(y, mu .* D)
        end
    end
    size(X, 1) >= size(X, 2) ||
        _bv_err("product: nonconformant arguments (op1 is $(size(X, 2))x$(size(X, 2)), op2 is $(size(X, 2))x$(size(X, 1)))")
    U, d, V = _bv_svd(X)
    W = V .* permutedims(1.0 ./ d)
    B = _bv_mul(_bv_mul(W, U; tb=true), y)
    B, y .- _bv_mul(X, B), _bv_mul(W, W; tb=true, same=true)
end

"""
toolbox.m from the data matrix (periods x variables, logs taken) on: `(posterior, prior, initial values, data)`; `data` is the matrix
after the prefilter.
"""
function _bv_posterior(data0::Matrix{Float64}, first::Int, nobs::Int, nlags::Int, p::BvarPrior, presample::Int, constant::Bool, prefilter::Bool)
    data = copy(data0)
    train = p.train
    first + presample > nlags || _bv_err("first_obs+presample should be > nlags (for initializing the VAR)")
    first + presample - train > nlags || _bv_err("first_obs+presample-train should be > nlags (for initializating the VAR)")
    idx = first+presample-train-nlags:first+nobs-1
    if prefilter
        data[idx, :] = data[idx, :] .- permutedims(_bv_colmean(data[idx, :]))
    end
    s = data[first+presample-nlags:first+presample, :]
    c = s .- permutedims(_bv_colmean(s))
    sig = sqrt.(_bv_colsum(c .* c) ./ (size(s, 1) - 1))
    ny = size(data, 2)
    nx = constant && !prefilter ? 1 : 0
    ydum, xdum, breaks = _bv_dummies(ny, nx, nlags, p, sig)
    ydata = data[idx, :]
    function fit(rows)
        B, u, XXi = _bv_regression(vcat(ydata[1:rows, :], ydum), nlags, vcat(ones(rows, nx), xdum), [rows; rows .+ breaks], p.lambda, p.mu)
        df = size(u, 1) - ny * nlags - nx - p.flat * (ny + 1)
        BvarDist(df, _bv_mul(u, u; ta=true, same=true), XXi, B)
    end
    train + nlags <= size(ydata, 1) || _bv_err("$(nx > 0 ? "xdata" : "ydata")($(train + nlags),_): out of bound $(size(ydata, 1))")
    post, pri = fit(size(ydata, 1)), fit(train + nlags)
    pri.df >= ny || _bv_err("Too few degrees of freedom in the inverse-Wishart part of prior distribution. You should increase training sample size.")
    post, pri, ydata[end-nlags+1:end, :], data
end

# ------------------------------------------------------------------------------------------------- density.m
"`matrictint`: the log of the integral of the kernel of a normal-inverse-Wishart distribution."
function _bv_matrix_integral(p::BvarDist)
    k, ny = size(p.XXi, 1), size(p.S, 1)
    cx, cs = _bv_partial_chol(p.XXi), _bv_partial_chol(p.S)
    any(diag(cx) .< 100 * eps()) && _bv_err("singular XXi")
    any(diag(cs) .< 100 * eps()) && _bv_err("singular S")
    w1 = 0.5 * k * ny * _bv_log(2 * pi) + ny * _ssum(map(_bv_log, diag(cx)))
    p.df > ny - 1 || _bv_err("too few df in ggammaln")
    arg = [0.5 * (p.df - i) for i in 0:ny-1]
    lg = octave_exact() ? map(_glgamma, arg) : map(SpecialFunctions.loggamma, arg)
    w2 = -p.df * _ssum(map(_bv_log, diag(cs))) + 0.5 * p.df * ny * _bv_log(2.0) + ny * (ny - 1) * 0.25 * _bv_log(pi) + _ssum(lg)
    w1 + w2
end

"The log marginal data density of the BVAR."
_bv_log_density(post::BvarDist, prior::BvarDist) =
    _bv_matrix_integral(post) - _bv_matrix_integral(prior) - 0.5 * size(post.S, 1) * (post.df - prior.df) * _bv_log(2 * pi)

# ------------------------------------------------------------------------------------------------- random matrices
_bv_randn(rng, n, m) = Random.randn!(rng, Matrix{Float64}(undef, n, m))

"rand_inverse_wishart.m: a draw of an `m x m` inverse Wishart matrix with `v` degrees of freedom."
function _bv_rand_inverse_wishart(rng, m, v, H)
    X = _bv_mul(_bv_randn(rng, v, m), H)
    _, s, V = _bv_svd(X)
    _bv_mul(V .* permutedims(1.0 ./ (s .* s)), V; tb=true)
end

"What the loops of forecast.m and irf.m share: one posterior draw of `(Sigma, Phi)`."
struct BvarSampler{R}
    post::BvarDist
    ny::Int
    nlags::Int
    v::Int
    H::Matrix{Float64}
    Lx::Matrix{Float64}
    rng::R
end
function BvarSampler(post::BvarDist, ny, nlags, rng)
    isinteger(post.df) || _bv_err("randn: dimensions must be integers")
    H = _bv_chol(octave_exact() ? oinv(post.S) : inv(post.S))
    BvarSampler(post, ny, nlags, Int(post.df), H, Matrix{Float64}(permutedims(_bv_chol(post.XXi))), rng)
end

"`(Sigma, its lower factor, Phi, explosive)`."
function _bv_draw(d::BvarSampler)
    k, ny = size(d.post.PhiHat, 1), d.ny
    S = _bv_rand_inverse_wishart(d.rng, ny, d.v, d.H)
    L = Matrix{Float64}(permutedims(_bv_chol(S)))
    b = _bv_mul(kron(L, d.Lx), _bv_randn(d.rng, k * ny, 1))            # rand_matrix_normal.m
    Phi = reshape(b, k, ny) .+ d.post.PhiHat
    p = d.nlags * ny
    C = zeros(p, p)
    C[1:ny, :] = permutedims(Phi[1:p, :])
    for i in 1:p-ny
        C[ny+i, i] = 1.0
    end
    S, L, Phi, any(>(1.0000000000001), abs.(eigvals(C)))
end

# ------------------------------------------------------------------------------------------------- forecast.m
"`(sims_no_shock, sims_with_shocks, explosive draws)`: arrays (horizon, variables, draws), as Dynare stores them."
function _bv_forecast_draws(post::BvarDist, initval::Matrix{Float64}, horizon::Int, n::Int, rng, constant::Bool)
    nlags, ny = size(initval)
    d = BvarSampler(post, ny, nlags, rng)
    plain, shocked = Array{Float64,3}(undef, horizon, ny, n), Array{Float64,3}(undef, horizon, ny, n)
    explosive = 0
    start = vec(permutedims(initval[end:-1:1, :]))                      # y(t-1), y(t-2), ...
    for i in 1:n
        _, L, Phi, ex = _bv_draw(d)
        explosive += ex
        _bv_path!(view(plain, :, :, i), start, Phi, nothing, rng, constant)
        _bv_path!(view(shocked, :, :, i), start, Phi, L, rng, constant)
    end
    plain, shocked, explosive
end

"One forecast path; with `L` (the lower factor of Sigma) shocks are drawn."
function _bv_path!(out, start, Phi, L, rng, constant)
    ny = size(out, 2)
    lags = copy(start)
    x = ones(1, length(start) + (constant ? 1 : 0))
    for t in axes(out, 1)
        x[1, 1:length(lags)] = lags
        e = L === nothing ? nothing : _bv_mul(L, _bv_randn(rng, ny, 1))
        y = vec(_bv_mul(x, Phi))
        e === nothing || (y .+= vec(e))
        lags = [y; lags[1:end-ny]]
        out[t, :] = y
    end
    nothing
end

"The root mean squared errors of the dynamic forecast at the posterior mean over the observations after the sample."
function _bv_rmse(PhiHat, initval, realized, constant::Bool)
    lags = vec(permutedims(initval[end:-1:1, :]))
    total = zeros(size(realized, 2))
    for t in axes(realized, 1)
        x = permutedims(constant ? [lags; 1.0] : lags)
        y = vec(_bv_mul(Matrix{Float64}(x), PhiHat))
        lags = [y; lags[1:end-length(y)]]
        e = y .- realized[t, :]
        total .+= e .* e
    end
    sqrt.(total ./ size(realized, 1))
end

# ------------------------------------------------------------------------------------------------- irf.m
"""
`(sampled_irfs, explosive draws)`: an array (ny, ny, horizon, draws). The recursion of irf.m carries on the ROWS of the first response, so
a row has to be the impact response of all the variables to one shock: a column of the lower Cholesky factor. Dynare 7.2 starts from the
factor itself (`by_shock=false`); `by_shock=true` transposes it.
"""
function _bv_irf_draws(post::BvarDist, ny, nlags, horizon, n, rng, identification::AbstractString, by_shock::Bool)
    kind = lowercase(identification)
    kind in ("cholesky", "squareroot") || _bv_err("Unknown identification option. Valid choices are 'Cholesky' and 'SquareRoot'.")
    p = ny * nlags
    d = BvarSampler(post, ny, nlags, rng)
    out = Array{Float64,4}(undef, ny, ny, horizon, n)
    explosive = 0
    for i in 1:n
        S, L, Phi, ex = _bv_draw(d)
        explosive += ex
        A = kind == "cholesky" ? L : _bv_sqrtm(S)
        by_shock && (A = permutedims(A))
        lags = zeros(ny, p)
        lags[:, 1:ny] = A
        out[:, :, 1, i] = A
        Phi1 = Phi[1:p, :]
        for t in 2:horizon
            y = _bv_mul(lags, Phi1)
            lags = hcat(y, lags[:, 1:p-ny])
            out[:, :, t, i] = y
        end
    end
    out, explosive
end

# ------------------------------------------------------------------------------------------------- summaries
_bv_round(x) = Int(round(x, RoundNearestTiesAway))

"""
Mean, median (Octave's `median` and the ordered draw Dynare takes for it), variance and the bounds of the confidence band over the last
dimension. `replic`: `options_.bvar_replic`, by which Dynare picks the ordered draws; `name`: the m-file's name of the sorted array.
"""
function _bv_moments(sims::Array{Float64,N}, conf, replic, ddof::Int, name::String) where {N}
    n = size(sims, N)
    lo, hi, mid = (_bv_round((0.5 + v / 2) * replic) for v in (-conf, conf, 0.0))
    for k in (lo, hi, mid)
        k >= 1 || _bv_err(replace(name, "%d" => string(k)) * ": subscripts must be either integers 1 to (2^63)-1 or logicals")
        k <= n || _bv_err(replace(name, "%d" => string(k)) * ": out of bound $n")
    end
    sz = size(sims)[1:N-1]
    r = (mean=zeros(sz), median=zeros(sz), variance=zeros(sz), down=zeros(sz), up=zeros(sz), middle=zeros(sz))
    flat = reshape(sims, :, n)
    x = zeros(n)
    for j in axes(flat, 1)
        s = 0.0
        @inbounds for i in 1:n
            x[i] = flat[j, i]
            s += x[i]
        end
        m = s / n
        v = 0.0
        @inbounds for i in 1:n
            c = x[i] - m
            v += c * c
        end
        sort!(x)
        r.mean[j] = m
        r.variance[j] = n > 1 ? v / (n - ddof) : 0.0
        r.median[j] = iseven(n) ? (x[n÷2] + x[n÷2+1]) / 2 : x[(n+1)÷2]
        r.down[j], r.up[j], r.middle[j] = x[lo], x[hi], x[mid]
    end
    r
end

# ------------------------------------------------------------------------------------------------- options_, data
"A scalar option of the BVAR commands."
function _bv_num(ws, name, default)
    v = _getpath(ws.options_, name, default)
    v isa AbstractArray && isempty(v) && return Float64(default)
    v isa AbstractArray && length(v) != 1 && throw(ModelError("bvar: options_.$name must be a scalar (a BVAR has one sample)"))
    Float64(v isa AbstractArray ? first(v) : v)
end
_bv_flag(ws, name) = _bv_num(ws, name, 0.0) != 0
_bv_names(ws) = isempty(ws.model.varobs) ? _bv_err("bvar: the observed variables are missing (varobs)") : String.(ws.model.varobs)

"`read_variables(options_.datafile, options_.varobs, [], options_.xls_sheet, options_.xls_range)`."
function _bv_data(ws)
    name = _getpath(ws.options_, "datafile", "")
    (name isa AbstractString && !isempty(name)) || _bv_err("bvar: the datafile option is missing (fileparts: FILENAME must be a single string)")
    names = _bv_names(ws)
    path = isabspath(name) ? String(name) : joinpath(ws.model.mod_dir, name)
    if isempty(splitext(path)[2])
        k = findfirst(e -> isfile(path * e), (".m", ".mat", ".xls", ".xlsx", ".csv"))
        k === nothing && _bv_err("Can't find datafile: $(basename(path)).{m,mat,xls,xlsx,csv}")
        path *= (".m", ".mat", ".xls", ".xlsx", ".csv")[k]
    end
    isfile(path) || _bv_err("Can't find datafile: $(basename(path))")
    lowercase(splitext(path)[2]) in (".m", ".mat", ".xls", ".xlsx", ".csv") || _bv_err("Unsupported extension for datafile: $(splitext(path)[2])")
    sheet = _getpath(ws.options_, "xls_sheet", nothing)
    range = _getpath(ws.options_, "xls_range", nothing)
    range isa AbstractString && isempty(range) && (range = nothing)
    sheet isa AbstractString && isempty(sheet) && (sheet = nothing)
    data = load_data(path, names; xls_sheet=sheet, xls_range=range)
    println("Loading $(size(data, 1)) observations from $(basename(path))")
    data
end

"toolbox.m: `(ny, nx, posterior, prior, initval, realized, mean)`; `mean` is what `prefilter` took off the data after the sample."
function _bv_toolbox(ws, nlags::Int)
    m = ws.model
    nlags >= 1 || _bv_err("bvar: the number of lags must be positive")
    data = _bv_data(ws)
    firstv = _bv_num(ws, "first_obs", NaN)
    if isnan(firstv)
        dynare_bug("bvar-first-obs-needed", _model_replicate_bugs(m)) &&
            _bv_err("dataset(nan,_): subscripts must be either integers 1 to (2^63)-1 or logicals")
        firstv = 1.0
    end
    first = Int(firstv)
    nobs = _bv_num(ws, "nobs", NaN)
    if isnan(nobs)
        nobs = Float64(size(data, 1) - first + 1)
        _setpath!(ws.options_, "nobs", nobs)                       # set_default_option leaves it in options_
        m.session === nothing || leave_option!(m.session.host.options, "nobs", nobs)
    end
    nobs = Int(nobs)
    if first + nobs - 1 > size(data, 1)
        @printf("Incorrect or missing specification of the number of observations. nobs can be at most %4d\n", size(data, 1) - first + 1)
        _bv_err("Inconsistent number of observations.")
    end
    if _bv_flag(ws, "loglinear") && !_bv_flag(ws, "logdata")
        any(<(0), data) && throw(ModelError("bvar: options_.loglinear takes the logarithm of the data, and some are negative (Octave goes on " *
                                            "with complex numbers; JDyn stops)"))
        data = map(_bv_log, data)
    end
    p = BvarPrior(_bv_num(ws, "bvar_prior_tau", 3), _bv_num(ws, "bvar_prior_decay", 0.5), _bv_num(ws, "bvar_prior_lambda", 5),
                  _bv_num(ws, "bvar_prior_mu", 2), Int(_bv_num(ws, "bvar_prior_omega", 1)), _bv_num(ws, "bvar_prior_flat", 0),
                  Int(_bv_num(ws, "bvar_prior_train", 0)))
    size(data, 2) == nlags == 1 && p.omega <= 0 && dynare_bug("bvar-one-dummy-block", _model_replicate_bugs(m)) &&
        _bv_err("dimy(3): out of bound 2 (dimensions are 1x2)")
    prefilter = _bv_flag(ws, "prefilter")
    constant = !_bv_flag(ws, "noconstant")
    presample = Int(_bv_num(ws, "presample", 0))
    post, pri, initval, after = _bv_posterior(data, first, nobs, nlags, p, presample, constant, prefilter)
    realized = first + nobs <= size(data, 1) ? after[first+nobs:end, :] : nothing
    mean = nothing
    if realized !== nothing && prefilter
        start = first + presample - p.train - nlags
        mean = _bv_colmean(data[start:first+nobs-1, :])
    end
    (ny=size(data, 2), nx=constant && !prefilter ? 1 : 0, post=post, prior=pri, initval=initval, realized=realized, mean=mean)
end

"The data after the sample as the forecasts see them: demeaned with `prefilter` (toolbox.m leaves them in levels)."
function _bv_realized(ws, t)
    (t.mean === nothing || dynare_bug("bvar-prefilter-realized-values", _model_replicate_bugs(ws.model))) && return t.realized
    t.realized .- permutedims(t.mean)
end

_bv_struct(p::BvarDist) = MStruct(["df" => p.df, "S" => ret(copy(p.S)), "XXi" => ret(copy(p.XXi)), "PhiHat" => ret(copy(p.PhiHat))])

# ------------------------------------------------------------------------------------------------- the commands
function _bvar_density!(ws, maxnlags::Int)
    dens = fill(NaN, maxnlags)
    _setpath!(ws.oo_, "bvar.log_marginal_data_density", _col(dens))
    for nlags in 1:maxnlags
        t = _bv_toolbox(ws, nlags)
        for (field, p) in (("posterior", t.post), ("prior", t.prior))
            old = _getpath(ws.oo_, "bvar." * field, nothing)
            items = old isa Cell ? Vector{Any}(vec(old.items)) : Any[]
            while length(items) < nlags
                push!(items, zeros(0, 0))
            end
            items[nlags] = _bv_struct(p)
            _setpath!(ws.oo_, "bvar." * field, Cell(items, (1, length(items))))
        end
        dens[nlags] = _bv_log_density(t.post, t.prior)
        _setpath!(ws.oo_, "bvar.log_marginal_data_density", _col(copy(dens)))
        @printf("\nThe marginal log density of the BVAR(%d) model is equal to %10.4f\n\n", nlags, dens[nlags])
    end
    nothing
end

"`num2str` of a positive scalar."
function _bv_num2str(x)
    isinteger(x) && return string(Int(x))
    prec = max(floor(Int, log10(abs(x))) + 5, 5)
    Printf.format(Printf.Format("%.$(prec)g"), x)
end

function _bvar_forecast!(ws, nlags::Int, rng)
    m = ws.model
    h = Int(_bv_num(ws, "forecast", 0))
    h == 0 && _bv_err("bvar.forecast: you must specify \"forecast\" option")
    t = _bv_toolbox(ws, nlags)
    replic, conf = Int(_bv_num(ws, "bvar_replic", 2000)), _bv_num(ws, "bvar.conf_sig", 0.6)
    n = replic + Int(dynare_bug("bvar-one-draw-too-many", _model_replicate_bugs(m)))
    plain, shocked, explosive = _bv_forecast_draws(t.post, t.initval, h, n, rng, t.nx > 0)
    if explosive > 0
        share = explosive / replic
        dynare_bug("bvar-explosive-share-percent", _model_replicate_bugs(m)) || (share *= 100)
        println("\nSome of the VAR models sampled from the posterior distribution")
        println("were found to be explosive ($(_bv_num2str(share)) percent).\n")
    end
    a = _bv_moments(plain, conf, replic, 1, "sims_no_shock_sort(_,_,%d)")
    b = _bv_moments(shocked, conf, replic, 1, "sims_with_shocks_sort(_,_,%d)")
    names = _bv_names(ws)
    _bvar_forecast_figure(ws, nlags, names, a, b)
    errors = nothing
    if t.realized !== nothing
        errors = _bv_rmse(t.post.PhiHat, t.initval, _bv_realized(ws, t), t.nx > 0)
        println("RMSE of BVAR($nlags):")
        for (v, e) in zip(names, errors)
            @printf("%s: %10.4f\n", v, e)
        end
    end
    dir = output_folder(m, "bvar_forecast")
    mkpath(dir)
    mat_write(joinpath(dir, "simulations.mat"), Dict{String,Any}("sims_no_shock" => plain, "sims_with_shocks" => shocked))
    flat = h == 1 && dynare_bug("bvar-one-period-forecast", _model_replicate_bugs(m))
    for (i, v) in enumerate(names)
        for (kind, r, sims) in (("with_shocks", b, shocked), ("no_shock", a, plain))
            # squeeze(sims(:,i,:)) is a column for one period, so mean, median and var along the second dimension leave the draws
            draws = sims[1, i, :]
            shocks = kind == "with_shocks"
            stats = ("Mean" => flat && shocks ? draws : r.mean[:, i],
                     "Median" => flat && shocks ? draws : shocks ? r.median[:, i] : r.middle[:, i],
                     "Var" => flat ? Float64[isfinite(x) ? 0.0 : NaN for x in draws] : r.variance[:, i],
                     "HPDsup" => r.up[:, i], "HPDinf" => r.down[:, i])
            for (k, x) in stats
                _setpath!(ws.oo_, "bvar.forecast.$kind.$k.$v", _col(x))
            end
        end
        errors === nothing || _setpath!(ws.oo_, "bvar.forecast.rmse.$v", errors[i])
    end
    nothing
end

"The figure of forecast.m (graph_init.m, plot_graph): median without shocks, the band without shocks (green) and with shocks (red)."
function _bvar_forecast_figure(ws, nlags, names, a, b)
    _figs_on(ws) || return nothing
    ny = length(names)
    if ny <= 8
        nr, nc = ((1, 1), (2, 1), (3, 1), (2, 2), (2, 3), (2, 3), (2, 4), (2, 4))[ny]
    else
        nc = min(ny, Int(_bv_num(ws, "graphics.ncols", 3)))
        nr = min(cld(ny, nc), Int(_bv_num(ws, "graphics.nrows", 3)))
    end
    x = collect(1.0:size(a.mean, 1))
    panels = [Panel(v, [Curve(x, a.middle[:, i]; color="#0000ff"), Curve(x, a.up[:, i]; color="#008000"), Curve(x, a.down[:, i]; color="#008000"),
                        Curve(x, b.up[:, i]; color="#ff0000"), Curve(x, b.down[:, i]; color="#ff0000")]) for (i, v) in enumerate(names)]
    stem = "$(ws.model.name)_BVAR_forecast_$nlags"
    title = "BVAR forecasts (nlags = $nlags)"
    figs = [Figure(f == 1 ? stem : "$(stem)_$f", title, nr, nc, panels[(f-1)*nr*nc+1:min(f * nr * nc, ny)]) for f in 1:cld(ny, nr * nc)]
    _emit_figures!(ws, figs[1:1])                                  # forecast.m saves the first figure only
    _bv_show(ws, figs[2:end])
    nothing
end

"Figures that Dynare draws and does not save: shown when figures are displayed."
function _bv_show(ws, figs)
    isempty(figs) && return nothing
    (_display_on(ws) && !_optb(ws, "nograph", false) && !_optb(ws, "nodisplay", false)) || return nothing
    show_figures(figs; backend=get(ws.state, :plots_backend, :auto) == :svg ? :svg : :auto)
    nothing
end

function _bvar_irf!(ws, nlags::Int, identification::AbstractString, rng)
    m = ws.model
    t = _bv_toolbox(ws, nlags)
    ny = t.ny
    replic, conf, h = Int(_bv_num(ws, "bvar_replic", 2000)), _bv_num(ws, "bvar.conf_sig", 0.6), Int(_bv_num(ws, "irf", 40))
    h >= 1 || _bv_err("bvar.irf: options_.irf must be positive")
    # the matrix of SquareRoot is symmetric; with one variable there is nothing to transpose
    by_shock = lowercase(identification) == "cholesky" && ny > 1 && !dynare_bug("bvar-irf-impact-not-transposed", _model_replicate_bugs(m))
    sims, explosive = _bv_irf_draws(t.post, ny, nlags, h, replic, rng, identification, by_shock)
    if explosive > 0
        println("\nSome of the VAR models sampled from the posterior distribution")
        println("were found to be explosive ($explosive samples).\n")
    end
    r = _bv_moments(sims, conf, replic, 0, "sorted_irfs(_,_,_,%d)")
    if _display_on(ws)
        x = collect(1.0:h)
        nc = isqrt(ny)
        nr = cld(ny, nc)
        figs = [Figure("BVAR_IRF_$shock", "Posterior BVAR Impulse Responses (shock in equation $shock).", nr, nc,
                       [Panel("", [Curve(x, r.down[shock, var, :]; kind=:band, y2=r.up[shock, var, :], color="#e6e6e6"),
                                   Curve(x, r.middle[shock, var, :]; color="#000000")]) for var in 1:ny]) for shock in 1:ny]
        _bv_show(ws, figs)
    end
    dir = output_folder(m, "bvar_irf")
    mkpath(dir)
    mat_write(joinpath(dir, "simulations.mat"), Dict{String,Any}("sampled_irfs" => sims))
    names = _bv_names(ws)
    swapped = ny > 1 && dynare_bug("bvar-irf-fields-swapped", _model_replicate_bugs(m))
    for (i, shock) in enumerate(names), (j, var) in enumerate(names)
        a, b = swapped ? (j, i) : (i, j)
        for (k, q) in (("Mean", r.mean), ("Median", r.middle), ("Var", r.variance), ("Upper_bound", r.up), ("Lower_bound", r.down))
            v = h > 1 ? reshape(q[a, b, :], 1, 1, h) : q[a, b, 1]
            _setpath!(ws.oo_, "bvar.irf.$k.$var.$shock", v)
        end
    end
    nothing
end

"The `bvar_density`, `bvar_forecast` and `bvar_irf` statements (the number of lags comes from the .mod file's text, `_bvar_sidecar`)."
function _bvar_statement!(ws, kind, st, rng)
    nlags = get(st, "nlags", nothing)
    nlags === nothing && throw(ModelError("$kind: the number of lags could not be read from the .mod file (the preprocessor's JSON does not have it)"))
    r = rng === nothing ? dynare_rng(ws) : rng
    kind == "bvar_density" ? _bvar_density!(ws, Int(nlags)) :
    kind == "bvar_forecast" ? _bvar_forecast!(ws, Int(nlags), r) :
    _bvar_irf!(ws, Int(nlags), String(get(st, "identification", "Cholesky")), r)
    nothing
end

# ------------------------------------------------------------------------------------------------- MATLAB lines
function _bv_lags(v)
    x = Float64(scalar(v, "nlags"))
    isinteger(x) || _bv_err("bvar: the number of lags must be an integer")
    Int(x)
end

"The workspace of a call from MATLAB lines, with their `options_` assignments applied."
_bv_ws(I) = (ws = _pfo_ws(I); _apply_matlab_options!(ws); ws)

function _register_bvar_functions!()
    PKG_FUNCS["bvar.density"] = function (I, a, nout)
        (length(a) == 1 && nout <= 0) || merr("Invalid call to density")
        _bvar_density!(_bv_ws(I), _bv_lags(a[1]))
        Any[]
    end
    PKG_FUNCS["bvar.forecast"] = function (I, a, nout)
        (length(a) == 1 && nout <= 0) || merr("Invalid call to forecast")
        ws = _bv_ws(I)
        _bvar_forecast!(ws, _bv_lags(a[1]), dynare_rng(ws))
        Any[]
    end
    PKG_FUNCS["bvar.irf"] = function (I, a, nout)
        (1 <= length(a) <= 2 && nout <= 0) || merr("Invalid call to irf")
        ws = _bv_ws(I)
        _bvar_irf!(ws, _bv_lags(a[1]), length(a) == 2 ? string(a[2]) : "Cholesky", dynare_rng(ws))
        Any[]
    end
    PKG_FUNCS["bvar.toolbox"] = function (I, a, nout)
        (length(a) == 1 && nout <= 5) || merr("Invalid call to toolbox")
        ws = _bv_ws(I)
        t = _bv_toolbox(ws, _bv_lags(a[1]))
        out = Any[Float64(t.ny), Float64(t.nx), _bv_struct(t.post), _bv_struct(t.prior)]
        if nout == 5
            d = MStruct(["xdata" => ret(ones(Int(_bv_num(ws, "forecast", 0)), t.nx)), "initval" => ret(copy(t.initval))])
            real = t.realized === nothing ? nothing : _bv_realized(ws, t)
            d["realized_val"] = real === nothing ? zeros(0, 0) : ret(copy(real))
            real === nothing || (d["realized_xdata"] = ret(ones(size(real, 1), t.nx)))
            push!(out, d)
        end
        out[1:max(nout, 1)]
    end
    nothing
end
_register_bvar_functions!()

# ------------------------------------------------------------------------------------------------- the .mod file's text
"Comments and quoted strings replaced by blanks, character for character."
function _blank_comments_strings(text::AbstractString)
    out = collect(text)
    n = length(out)
    i = 1
    blank!(a, b) = for k in a:b
        out[k] == '\n' || (out[k] = ' ')
    end
    while i <= n
        c = out[i]
        if c == '%' || (c == '/' && i < n && out[i+1] == '/')
            j = i
            while j <= n && out[j] != '\n'
                j += 1
            end
            blank!(i, j - 1); i = j
        elseif c == '/' && i < n && out[i+1] == '*'
            j = i + 2
            while j < n && !(out[j] == '*' && out[j+1] == '/')
                j += 1
            end
            blank!(i, min(j + 1, n)); i = j + 2
        elseif (c == '\'' && !(i > 1 && (isletter(out[i-1]) || isdigit(out[i-1]) || out[i-1] in (')', ']', '\'', '_', '.')))) || c == '"'
            j = i + 1
            while j <= n && out[j] != c && out[j] != '\n'
                j += 1
            end
            blank!(i + 1, j - 1); i = j + 1
        else
            i += 1
        end
    end
    String(out)
end

"""
The number after each `bvar_density` / `bvar_forecast` statement and the arguments of each `bvar_irf(nlags, 'identification')` of the
macro-expanded source, in file order: `(kind, nlags, identification)`. Dynare 7.2's JSON has the statements without them.
"""
function bvar_arguments(expanded::AbstractString)
    src = collect(expanded)
    txt = _blank_comments_strings(expanded)
    out = Tuple{String,Int,String}[]
    for mt in eachmatch(r"(?<![\w.])(bvar_density|bvar_forecast)\b\s*(?:\((?:[^()]|\([^()]*\))*\))?\s*(\d+)\s*;|(?<![\w.])bvar_irf\b\s*\(\s*(\d+)\s*,([^)]*)\)\s*;", txt)
        if mt.captures[1] !== nothing
            push!(out, (String(mt.captures[1]), parse(Int, mt.captures[2]), ""))
        else                                          # the string is blanked in txt, which has the source's characters one for one
            a = length(txt, 1, mt.offsets[4])
            raw = String(src[a:a+length(mt.captures[4])-1])
            q = match(r"'([^']*)'|\"([^\"]*)\"", raw)
            push!(out, ("bvar_irf", parse(Int, mt.captures[3]), q === nothing ? "" : String(something(q.captures[1], q.captures[2]))))
        end
    end
    out
end
