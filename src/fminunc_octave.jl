# Port of Octave 8.4's fminunc.m (scripts/optimization/fminunc.m, Copyright (C) 2008-2023 The Octave Project Developers,
# GPL-3.0-or-later; author Jaroslav Hajek) with its private helpers __fdjac__.m and __doglegm__ (same file), and of the rank-one
# Cholesky updates of Octave's built-in `cholupdate` (libqrupdate's dch1up / dch1dn, Givens rotations). Modified in 2026 for
# Julia: the algorithm, the trust-region updates, the stopping rules and the function counts of the original are kept.
#
# Dynare's mode_compute=3, osr's opt_algo=3 and pac.estimate.nls(..., 'fminunc') call this routine under Octave
# (matlab/optimization/dynare_minimize_objective.m, case 3, with optimset('MaxFunEvals',100000,'TolFun',1e-8,'TolX',1e-6)).

# LAPACK 3.10+ dlartg (la_lartg.f90): c >= 0, r carries the sign of f
function _dlartg(f::Float64, g::Float64)
    if g == 0
        return 1.0, 0.0, f
    elseif f == 0
        return 0.0, sign(g), abs(g)
    end
    safmin = floatmin(Float64); safmax = 1 / safmin
    rtmin = sqrt(safmin); rtmax = sqrt(safmax / 2)
    f1, g1 = abs(f), abs(g)
    if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax
        d = sqrt(f * f + g * g)
        c = f1 / d
        r = copysign(d, f)
        s = g / r
    else
        u = min(safmax, max(safmin, f1, g1))
        fs, gs = f / u, g / u
        d = sqrt(fs * fs + gs * gs)
        c = abs(fs) / d
        r = copysign(d, f)
        s = gs / r
        r *= u
    end
    c, s, r
end

"R (upper triangular) with R'R + u u' = R1'R1 (libqrupdate dch1up)."
function _cholupdate_up!(R::Matrix{Float64}, u::Vector{Float64})
    n = size(R, 1)
    u = copy(u)
    w = zeros(n); sn = zeros(n)
    for i in 1:n
        ui = u[i]
        for j in 1:i-1
            t = R[j, i]
            R[j, i] = w[j] * t + sn[j] * ui
            ui = w[j] * ui - sn[j] * t
        end
        c, s, r = _dlartg(R[i, i], ui)
        w[i] = c; sn[i] = s
        R[i, i] = r
    end
    R
end

"R'R - u u' (libqrupdate dch1dn); returns info (0 ok, 1 not positive definite, 2 singular R). R is left unchanged when info != 0."
function _cholupdate_dn!(R::Matrix{Float64}, u::Vector{Float64})
    n = size(R, 1)
    for i in 1:n
        R[i, i] == 0 && return 2
    end
    x = copy(u)
    # R' x = u (forward substitution as dtrsv 'U','T','N')
    for j in 1:n
        t = x[j]
        for i in 1:j-1
            t -= R[i, j] * x[i]
        end
        x[j] = t / R[j, j]
    end
    rho = _dnrm2_ref(x)
    rho >= 1 && return 1
    rho = sqrt(1 - rho * rho)          # as libqrupdate's dch1dn compiles (not (1-rho)(1+rho))
    w = zeros(n); sn = zeros(n)
    for i in n:-1:1
        c, s, r = _dlartg(rho, x[i])
        w[i] = c; sn[i] = s
        rho = r
    end
    for i in 1:n
        ui = 0.0
        for j in i:-1:1
            t = w[j] * ui + sn[j] * R[j, i]
            R[j, i] = w[j] * R[j, i] - sn[j] * ui
            ui = t
        end
        if R[i, i] < 0                      # dch1dn keeps a positive diagonal
            for j in 1:i
                R[j, i] = -R[j, i]
            end
        end
    end
    0
end

# reference-BLAS ddot / dgemv('T') on this system's liblapack/libblas (sequential accumulation), as Octave's `a' * b` calls them
_odot(a, b) = (t = 0.0; @inbounds for i in eachindex(a); t += a[i] * b[i]; end; t)
function _gemv_t(A::AbstractMatrix{Float64}, x::AbstractVector{Float64})        # A' * x
    n = size(A, 2); y = zeros(n)
    for j in 1:n
        t = 0.0
        for i in 1:size(A, 1)
            t += A[i, j] * x[i]
        end
        y[j] = t
    end
    y
end
_osumsq(x) = (t = 0.0; for v in x; t += v * v; end; t)

# Octave's 2-norm of a vector (liboctave norm_accumulator_2: running scale and sum of squares)
function _onorm(x::AbstractVector)
    scl = 0.0; sm = 1.0
    for v in x
        t = abs(v)
        if scl == t
            sm += 1
        elseif scl < t
            sm *= (scl / t)^2
            sm += 1
            scl = t
        elseif t != 0
            sm += (t / scl)^2
        end
    end
    scl * sqrt(sm)
end

# forward-difference (or central) Jacobian of the scalar function: scripts/optimization/private/__fdjac__.m with err = 0
function _fdjac_octave(fcn, x::Vector{Float64}, fvec::Float64, typicalx::Vector{Float64}, cdif::Bool)
    n = length(x)
    g = zeros(n)
    if cdif
        err = eps(Float64)^(1 / 3)
        h = err .* max.(abs.(x), typicalx)
        for i in 1:n
            x1 = copy(x); x2 = copy(x)
            x1[i] += h[i]; x2[i] -= h[i]
            g[i] = (Float64(fcn(x1)) - Float64(fcn(x2))) / (x1[i] - x2[i])
        end
    else
        err = sqrt(eps(Float64))
        signp = [xi == 0 ? 1.0 : sign(xi) for xi in x]
        h = err .* signp .* max.(abs.(x), typicalx)
        for i in 1:n
            x1 = copy(x)
            x1[i] += h[i]
            g[i] = (Float64(fcn(x1)) - fvec) / (x1[i] - x[i])
        end
    end
    g
end

# fminunc.m's __doglegm__: double-dogleg trust-region step for 1/2 |r x|^2 subject to |d .* x| <= delta
function _doglegm(r::Matrix{Float64}, g::Vector{Float64}, d::Vector{Float64}, delta::Float64)
    n = length(g)
    b = copy(g)                       # r' \ g: dtrtrs('U','T'): forward substitution with dot-product ordering
    for i in 1:n
        t = b[i]
        for k in 1:i-1
            t -= r[k, i] * b[k]
        end
        b[i] = t / r[i, i]
    end
    x = copy(b)                       # r \ b: dtrtrs('U','N'): backward substitution, column oriented
    for k in n:-1:1
        if x[k] != 0
            x[k] /= r[k, k]
            for i in 1:k-1
                x[i] -= x[k] * r[i, k]
            end
        end
    end
    xn = _onorm(d .* x)
    if xn > delta
        s = g ./ d
        sn = _onorm(s)
        if sn > 0
            s = (s ./ sn) ./ d
            tn = _onorm(_gemv(r, s))
            snm = (sn / tn) / tn
            if snm < delta
                bn = _onorm(b)
                dxn = delta / xn; snmd = snm / delta
                t = (bn / sn) * (bn / xn) * snmd
                t -= dxn * snmd^2 - sqrt((t - dxn)^2 + (1 - dxn^2) * (1 - snmd^2))
                alpha = dxn * (1 - snmd^2) / t
            else
                alpha = 0.0
            end
        else
            alpha = delta / xn
            snm = 0.0
        end
        x = alpha .* x .+ ((1 - alpha) * min(snm, delta)) .* s
    end
    x
end

"""
    fminunc_octave(fcn, x0; maxiter=400, maxfev=nothing, tolx=1e-6, tolf=1e-6, central=false, autoscale=false, typicalx=nothing,
                   gradfcn=nothing, outfcn=nothing) -> (x, fval, info, (iterations, successful, funcCount))

Octave 8.4's `fminunc`: trust region with the double-dogleg step, damped BFGS on the Cholesky factor of the Hessian
approximation, forward (or central) finite-difference gradients, identity as the first Hessian. `fcn(x) -> fval`;
`gradfcn(x) -> (fval, grad)` plays the role of `GradObj = on`. Octave's defaults are `MaxIter` 400, `MaxFunEvals` 100 n (Dynare
sets 100000), `TolX` and `TolFun` 1e-6 (Dynare: 1e-6 and 1e-8). `info`: 1 gradient small, 2 step small, 3 function change small,
0 iteration or evaluation limit, -1 stopped by `outfcn(x, iter, funccount, fval, s) -> Bool`, -3 trust region collapsed.
"""
function fminunc_octave(fcn, x0::AbstractVector; maxiter::Real=400, maxfev=nothing, tolx::Real=1e-6, tolf::Real=1e-6, central::Bool=false,
                        autoscale::Bool=false, typicalx=nothing, gradfcn=nothing, outfcn=nothing)
    LA = LinearAlgebra
    x = Float64.(vec(collect(x0)))
    n = length(x)
    maxfev === nothing && (maxfev = 100 * n)
    tx = typicalx === nothing ? ones(n) : Float64.(vec(collect(typicalx)))
    dg = 1 ./ tx
    factor = 0.1
    niter = 1; nfev = 0
    info = 0
    fval = Float64(fcn(copy(x)))
    macheps = eps(Float64)
    nsuciter = 0; lastratio = 0.0
    if outfcn !== nothing && outfcn(x, niter, nfev, fval, zeros(n))
        return x, fval, -1, (niter, nsuciter, nfev)
    end
    grad = Float64[]
    hesr = Matrix{Float64}(LA.I, n, n)
    xn = 0.0; delta = 0.0
    s = zeros(n); w = zeros(n)
    while niter < maxiter && nfev < maxfev && info == 0
        grad0 = grad
        if gradfcn !== nothing
            fval, grad = gradfcn(copy(x)); fval = Float64(fval); grad = Float64.(vec(grad))
            nfev += 1
        else
            grad = _fdjac_octave(fcn, x, fval, tx, central)
            nfev += (1 + central) * n
        end
        if niter == 1
            hesr = Matrix{Float64}(LA.I, n, n)
        else
            y = grad .- grad0
            sBs = _osumsq(w)
            Bs = _gemv_t(hesr, w)
            sy = _odot(y, s)
            theta = 0.8 / max(1 - sy / sBs, 0.8)
            r = theta .* y .+ (1 - theta) .* Bs
            _cholupdate_up!(hesr, r ./ sqrt(_odot(s, r)))
            inf_ = _cholupdate_dn!(hesr, Bs ./ sqrt(sBs))
            inf_ != 0 && (hesr = Matrix{Float64}(LA.I, n, n))
        end
        if autoscale
            d2f = [_onorm(view(hesr, :, j)) for j in 1:n]
            dg = niter == 1 ? d2f : max.(0.1 .* dg, d2f)
        end
        if niter == 1
            xn = _onorm(dg .* x)
            delta = factor * max(xn, 1.0)
        end
        if _onorm(grad) <= tolf * n * xn
            info = 1
            break
        end
        suc = false
        decfac = 0.5
        while !suc && niter <= maxiter && nfev < maxfev && info == 0
            s = -_doglegm(hesr, grad, dg, delta)
            sn = _onorm(dg .* s)
            niter == 1 && (delta = min(delta, sn))
            fval1 = Float64(fcn(x .+ s))
            nfev += 1
            actred = fval1 < fval ? (fval - fval1) / (abs(fval1) + abs(fval)) : -1.0
            w = _gemv(hesr, s)
            t = 0.5 * _osumsq(w) + _odot(grad, s)
            if t < 0
                prered = -t / (abs(fval) + abs(fval + t))
                ratio = actred / prered
            else
                prered = 0.0
                ratio = 0.0
            end
            if ratio < min(max(0.1, 0.8 * lastratio), 0.9)
                delta *= decfac
                decfac = _gpow(decfac, 1.4142)
                if delta <= 10 * macheps * xn
                    info = -3
                    break
                end
            else
                lastratio = ratio
                decfac = 0.5
                if abs(1 - ratio) <= 0.1
                    delta = 1.4142 * sn
                elseif ratio >= 0.5
                    delta = max(delta, 1.4142 * sn)
                end
            end
            if ratio >= 1e-4
                x = x .+ s
                xn = _onorm(dg .* x)
                fval = fval1
                nsuciter += 1
                suc = true
            end
            niter += 1
            if outfcn !== nothing && outfcn(x, niter, nfev, fval, s)
                info = -1
                break
            end
            if ratio >= 1e-4
                if sn <= tolx * xn
                    info = 2
                elseif actred < tolf
                    info = 3
                end
            end
        end
    end
    x, fval, info, (niter, nsuciter, nfev)
end
