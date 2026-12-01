# Transcription of Dynare 7.2's matlab/optimization/cmaes.m (N. Hansen's CMA-ES, version 3.61.beta, Copyright (C) 2001-2012
# Nikolaus Hansen, GPL-3.0-or-later; Dynare's copy is distributed under the GPL) as `dynare_minimize_objective.m` (mode_compute=9,
# osr opt_algo=9) calls it: sequential evaluation (EvalParallel off), full covariance matrix (DiagonalOnly 0), no noise handling,
# no active CMA, bounds by projection with an adaptive quadratic penalty (bnd.*), StopOnWarnings on, Dynare's TolFun and TolX 1e-7.
# Modified in 2026 for Julia: the draws, the order of operations and the stopping rules of the original are kept, so that with
# Octave's random stream (`OctaveRNG`, Dynare's seeding) the run replays Dynare's under Octave.

# glibc's exp, log and pow (what Octave calls); Julia's own versions can differ in the last bit
const _LIBM = Ref{Any}(nothing)
function _libm()
    if _LIBM[] === nothing
        _LIBM[] = try
            h = Libdl.dlopen("libm.so.6")
            (Libdl.dlsym(h, :exp), Libdl.dlsym(h, :log), Libdl.dlsym(h, :pow))
        catch
            false
        end
    end
    _LIBM[]
end
_gexp(x::Float64) = (l = _libm(); l === false ? exp(x) : ccall(l[1], Float64, (Float64,), x))
_glog(x::Float64) = (l = _libm(); l === false ? log(x) : ccall(l[2], Float64, (Float64,), x))
_gpow(x::Float64, y::Float64) = (l = _libm(); l === false ? x^y : ccall(l[3], Float64, (Float64, Float64), x, y))

# Octave's sum of a vector (sequential), and the reference-BLAS dgemv / dgemm loops Octave's `*` calls on this system
_ssum(x) = (a = 0.0; for v in x; a += v; end; a)
function _gemv(A::AbstractMatrix{Float64}, x::AbstractVector{Float64})
    m, n = size(A); y = zeros(m)
    for j in 1:n
        t = x[j]
        for i in 1:m
            y[i] += t * A[i, j]
        end
    end
    y
end
function _gemm(A::AbstractMatrix{Float64}, B::AbstractMatrix{Float64})
    m, k = size(A); n = size(B, 2); C = zeros(m, n)
    for j in 1:n, l in 1:k
        t = B[l, j]
        for i in 1:m
            C[i, j] += t * A[i, l]
        end
    end
    C
end

# Octave's mod(x, y) for a non-integer y (lo-mappers.h): zero when x / y is within eps of an integer
function _octave_mod(x::Float64, y::Float64)
    y == 0 && return x
    q = x / y
    if y != round(y) && abs((q - round(q)) / round(q)) < eps(Float64)
        r = 0.0
    else
        n = floor(q)
        r = x - y * n
    end
    (x != y && y != 0 && r != 0) ? copysign(r, y) : r
end

# cmaes.m's myprctile on a vector
function _cma_prctile(inar::AbstractVector, perc)
    N = length(inar)
    sar = sort(inar)
    res = Float64[]
    for p in perc
        if p <= 100 * (0.5 / N)
            push!(res, sar[1])
        elseif p >= 100 * ((N - 0.5) / N)
            push!(res, sar[N])
        else
            avail = [100 * ((k - 0.5) / N) for k in 1:N]
            i = findlast(a -> p > a, avail)
            push!(res, sar[i] + (sar[i+1] - sar[i]) * (p - avail[i]) / (avail[i+1] - avail[i]))
        end
    end
    res
end

# Octave's median of a vector
function _omedian(x::AbstractVector)
    isempty(x) && return NaN
    any(isnan, x) && return NaN
    s = sort(x); n = length(s)
    isodd(n) ? s[(n+1)÷2] : (s[n÷2] == s[n÷2+1] ? s[n÷2] : (s[n÷2] + s[n÷2+1]) / 2)
end

_cma_range(x) = (v = filter(!isnan, x); isempty(v) ? NaN : maximum(v) - minimum(v))

function _cma_into_bounds(x::AbstractVector, lb, ub)
    y = copy(x); ti = zeros(length(x))
    for i in eachindex(x)
        if x[i] < lb[i]
            y[i] = lb[i]; ti[i] -= 1
        end
        if x[i] > ub[i]
            y[i] = ub[i]; ti[i] += 1
        end
    end
    y, ti
end

"""
    cmaes(fcn, x0, lb, ub; sigma0=nothing, rng, maxiter=nothing, maxfunevals=nothing, tolfun=1e-7, tolx=1e-7, tolhistfun=1e-11)
        -> (xbest, fbest, iterations, funcCount, message, success)

Dynare's `cmaes.m` as mode_compute=9 calls it (see the header of this file). `sigma0` is the initial step-size vector (default: 0.2 x
the width of the bounds, 0.01 where a bound is infinite, as `dynare_minimize_objective.m` sets it). The stream `rng` is
consumed as `randn(N, 1)` once per candidate: with `OctaveRNG` seeded as Dynare's, the candidates, the selections and the stopping
iteration are Dynare's under Octave. `message` joins the stop flags (`tolfun`, `tolx`, `warnconditioncov`, ...), `funcCount` is
Dynare's `optimization_info.funcCount` (`output.evals + 1`); `xbest`/`fbest` are `BESTEVER`.
"""
function cmaes(fcn, x0::AbstractVector, lb::AbstractVector, ub::AbstractVector; sigma0=nothing, rng=Random.default_rng(), maxiter=nothing,
               maxfunevals=nothing, tolfun=1e-7, tolx=1e-7, tolhistfun=1e-11)
    LA = LinearAlgebra
    N = length(x0)
    insigma = if sigma0 === nothing
        H0 = (ub .- lb) .* 0.2
        H0[.!isfinite.(H0)] .= 0.01
        while maximum(H0) / minimum(H0) > 1e6
            H0[H0 .== maximum(H0)] .*= 0.9
        end
        H0
    else
        Float64.(sigma0)
    end
    lb = Float64.(lb); ub = Float64.(ub)
    xmean = Float64.(x0)
    popsize = floor(Int, 4 + floor(3 * log(N)))
    lambda = popsize
    stopMaxFunEvals = maxfunevals === nothing ? Inf : Float64(maxfunevals)
    stopMaxIter = maxiter === nothing ? 1e3 * (N + 5)^2 / sqrt(popsize) : Float64(maxiter)
    stopTolX = Float64(tolx)
    stopTolUpX = 1e3 * maximum(insigma)
    stopTolFun = Float64(tolfun)
    stopTolHistFun = Float64(tolhistfun)
    maxdx = fill(Inf, N); mindx = zeros(N)
    sigma = maximum(insigma)
    pc = zeros(N); ps = zeros(N)
    diagD = insigma ./ maximum(insigma)
    diagC = diagD .^ 2
    B = Matrix{Float64}(LA.I, N, N)
    BD = B .* diagD'
    C = Matrix{Float64}(LA.diagm(diagC))
    histlen = 10 + ceil(Int, 3 * 10 * N / lambda)
    fhist = fill(NaN, histlen)
    histbest = Float64[]; histmedian = Float64[]
    bnd_active = any(lb .> -Inf) || any(ub .< Inf)
    bweights = zeros(N); bscale = ones(N); isbounded = (lb .> -Inf) .| (ub .< Inf)
    dfithist = [1.0]; validfitval = false; iniphase = true
    if bnd_active
        xmean, _ = _cma_into_bounds(xmean, lb, ub)
        maxdx = min.(maxdx, (ub .- lb) ./ 2)
        if any(sigma .* sqrt.(diagC) .> maxdx)
            sigma = minimum(maxdx ./ sqrt.(diagC))
        end
    end
    counteval = 0
    f0 = Float64(fcn(copy(xmean)))
    fhist[1] = f0
    counteval += 1
    bestx = copy(xmean); bestf = Inf
    f0 < bestf && (bestf = f0; bestx = copy(xmean))
    chiN = _gpow(Float64(N), 0.5) * (1 - 1 / (4 * N) + 1 / (21 * N^2))
    countiter = 0
    out_evals = counteval
    stopflag = String[]
    # strategy parameters (cmaes.m, countiter == 0)
    mu = floor(Int, popsize / 2)
    weights = _glog(mu + 0.5) .- [_glog(Float64(k)) for k in 1:mu]
    mueff = _ssum(weights)^2 / _ssum(weights .* weights)
    weights = weights ./ _ssum(weights)
    cc = (4 + mueff / N) / (N + 4 + 2 * mueff / N)
    cs = (mueff + 2) / (N + mueff + 3)
    ccov1 = 2 / ((N + 1.3)^2 + mueff)
    ccovmu = min(1 - ccov1, 2 * (mueff - 2 + 1 / mueff) / ((N + 2)^2 + mueff))
    damps = 1 + 2 * max(0, sqrt((mueff - 1) / (N + 1)) - 1) + cs
    stopOnEqual = 2 + N / 3
    arrEqual = zeros(10 + N)
    arz = zeros(N, lambda); arx = zeros(N, lambda); arxvalid = zeros(N, lambda)
    xold = copy(xmean)
    idxraw = collect(1:lambda); fraw_sorted = zeros(lambda); fsel_sorted = zeros(lambda)
    while isempty(stopflag)
        countiter += 1
        raw = fill(NaN, lambda)
        for k in 1:lambda
            while isnan(raw[k])
                for i in 1:N
                    arz[i, k] = randn(rng)
                end
                arx[:, k] = xmean .+ sigma .* _gemv(BD, arz[:, k])
                arxvalid[:, k] = bnd_active ? first(_cma_into_bounds(arx[:, k], lb, ub)) : arx[:, k]
                raw[k] = Float64(fcn(arxvalid[:, k]))
            end
            counteval += 1
        end
        sel = copy(raw)
        if bnd_active
            val = _cma_prctile(raw, (25, 75))
            v = (val[2] - val[1]) / N / (_ssum(diagC) / N) / (sigma * sigma)
            vv = Float64[v]
            if !isfinite(v)
                vv = [maximum(dfithist)]
            elseif v == 0
                pos = filter(>(0), dfithist)
                vv = isempty(pos) ? Float64[] : [minimum(pos)]
            elseif !validfitval
                dfithist = Float64[]
                validfitval = true
            end
            if length(dfithist) < 20 + (3 * N) / lambda
                dfithist = vcat(dfithist, vv)
            else
                dfithist = vcat(dfithist[2:end], vv)
            end
            tx, ti = _cma_into_bounds(xmean, lb, ub)
            if iniphase && any(!=(0), ti)
                bweights[isbounded] .= 2.0002 * _omedian(dfithist)
                dd = diagC[isbounded] ./ (_ssum(diagC) / N)
                bweights[isbounded] .= bweights[isbounded] ./ dd
                validfitval && countiter > 2 && (iniphase = false)
            end
            if any(!=(0), ti)
                d = xmean .- tx
                idx = (ti .!= 0) .& (abs.(d) .> 3 * max(1, sqrt(N) / mueff) * sigma .* sqrt.(diagC))
                idx = idx .& (sign.(d) .== sign.(xmean .- xold))
                bweights[idx] .= _gpow(1.2, min(1, mueff / 10 / N)) .* bweights[idx]
            end
            pen = zeros(lambda)
            for k in 1:lambda
                a = 0.0
                for i in 1:N
                    a += (bweights[i] / bscale[i]) * (arxvalid[i, k] - arx[i, k])^2
                end
                pen[k] = a
            end
            sel = raw .+ pen
        end
        idx = _stable_sortperm(raw); fraw_sorted = raw[idx]; idxraw = idx
        idxsel = _stable_sortperm(sel); fsel_sorted = sel[idxsel]
        fhist[2:end] = fhist[1:end-1]
        fhist[1] = fraw_sorted[1]
        if length(histbest) < 120 + ceil(30 * N / lambda) || (mod(countiter, 5) == 0 && length(histbest) < 2e4)
            pushfirst!(histbest, fraw_sorted[1]); pushfirst!(histmedian, _omedian(fraw_sorted))
        else
            histbest[2:end] = histbest[1:end-1]; histmedian[2:end] = histmedian[1:end-1]
            histbest[1] = fraw_sorted[1]; histmedian[1] = _omedian(fraw_sorted)
        end
        xold = copy(xmean)
        sidx = idxsel[1:mu]
        xmean = _gemv(arx[:, sidx], weights)
        zmean = _gemv(arz[:, sidx], weights)
        ps = (1 - cs) .* ps .+ sqrt(cs * (2 - cs) * mueff) .* _gemv(B, zmean)
        hsig = _onorm(ps) / sqrt(1 - _gpow(1 - cs, Float64(2 * countiter))) / chiN < 1.4 + 2 / (N + 1) ? 1.0 : 0.0
        pc = (1 - cc) .* pc .+ (hsig * (sqrt(cc * (2 - cc) * mueff) / sigma)) .* (xmean .- xold)
        arpos = (arx[:, sidx] .- xold) ./ sigma
        C = (1 - ccov1 - ccovmu + (1 - hsig) * ccov1 * cc * (2 - cc)) .* C .+ _gemm(reshape(ccov1 .* pc, :, 1), reshape(pc, 1, :)) .+
            _gemm(ccovmu .* arpos, weights .* arpos')
        diagC = LA.diag(C)
        sigma = sigma * _gexp(min(1, (sqrt(_ssum(ps .* ps)) / chiN - 1) * cs / damps))
        if (ccov1 + ccovmu) > 0 && _octave_mod(Float64(countiter), 1 / (ccov1 + ccovmu) / N / 10) < 1
            C = LA.triu(C) + LA.triu(C, 1)'
            ev = syev_reference(C)
            diagD, B = ev === nothing ? LA.LAPACK.syev!('V', 'U', copy(C)) : ev
            if any(!isfinite, diagD) || any(!isfinite, B)
                throw(ErrorException("function eig returned non-finite eigenvalues or eigenvectors"))
            end
            if minimum(diagD) <= 0
                push!(stopflag, "warnconditioncov")
                diagD = max.(diagD, 0.0)
            end
            if maximum(diagD) > 1e14 * minimum(diagD)
                push!(stopflag, "warnconditioncov")
            end
            diagC = LA.diag(C)
            diagD = sqrt.(diagD)
            BD = B .* diagD'
        end
        if sigma > 1e10 * maximum(diagD)
            fac = sigma / maximum(diagD)
            sigma = sigma / fac
            pc = fac .* pc
            diagD = fac .* diagD
            C = fac^2 .* C
            BD = B .* diagD'
            diagC = fac^2 .* diagC
        end
        if any(sigma .* sqrt.(diagC) .> maxdx)
            sigma = minimum(maxdx ./ sqrt.(diagC))
        end
        if any(sigma .* sqrt.(diagC) .< mindx)
            sigma = maximum(mindx ./ sqrt.(diagC)) * _gexp(0.05 + cs / damps)
        end
        if any(xmean .== xmean .+ 0.2 .* sigma .* sqrt.(diagC))
            push!(stopflag, "warnnoeffectcoord")
        end
        tmp = (0.1 * sigma) .* BD[:, 1+floor(Int, mod(countiter, N))]
        if all(xmean .== xmean .+ tmp)
            push!(stopflag, "warnnoeffectaxis")
        end
        if fsel_sorted[1] == fsel_sorted[1+ceil(Int, 0.1 + lambda / 4)]
            arrEqual = vcat(Float64(countiter), arrEqual[1:end-1])
            arrEqual[end] > countiter - 3 * length(arrEqual) && push!(stopflag, "equalfunvals")
        end
        if countiter > 2 && _cma_range(vcat(fhist, fsel_sorted[1])) == 0
            push!(stopflag, "warnequalfunvalhist")
        end
        out_evals = counteval
        if fhist[1] < bestf
            bestf = fhist[1]; bestx = copy(arxvalid[:, idxraw[1]])
        end
        fraw_sorted[1] <= -Inf && push!(stopflag, "fitness")
        counteval >= stopMaxFunEvals && push!(stopflag, "maxfunevals")
        countiter >= stopMaxIter && push!(stopflag, "maxiter")
        all(sigma .* max.(abs.(pc), sqrt.(diagC)) .< stopTolX) && push!(stopflag, "tolx")
        any(sigma .* sqrt.(diagC) .> stopTolUpX) && push!(stopflag, "tolupx")
        sigma * maximum(diagD) == 0 && push!(stopflag, "bug")
        countiter > 2 && _cma_range(vcat(fsel_sorted, fhist)) <= stopTolFun && push!(stopflag, "tolfun")
        countiter >= length(fhist) && _cma_range(fhist) <= stopTolHistFun && push!(stopflag, "tolhistfun")
        l = floor(Int, length(histbest) / 3)
        if countiter > N * (5 + 100 / lambda) && length(histbest) > 100 &&
           _omedian(histmedian[1:l]) >= _omedian(histmedian[end-l:end]) && _omedian(histbest[1:l]) >= _omedian(histbest[end-l:end])
            push!(stopflag, "stagnation")
        end
    end
    # final stop: evaluate the mean (cmaes.m, after the generation loop)
    xm, _ = _cma_into_bounds(xmean, lb, ub)
    fm = Float64(fcn(copy(xm)))
    counteval += 1
    fm < bestf && (bestf = fm; bestx = xm)
    message = join(stopflag, " ")
    bestx, bestf, countiter, out_evals + 1, message, ("tolfun" in stopflag || "tolx" in stopflag)
end
