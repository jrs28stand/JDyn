# Transcription of Dynare 7.2's matlab/optimization/solvopt.m and apprgrdn.m (mode_compute=101): SolvOpt, Kuntsevich and Kappel's
# modified Shor r-algorithm (Copyright 1997-2008 Alexei Kuntsevich and Franz Kappel, 2008-2015 Giovanni Lombardo, 2015-2025 Dynare Team;
# GPL-3.0-or-later), for the unconstrained problem with difference-approximated gradients, which is how
# `dynare_minimize_objective.m` calls it (Dynare's `options_.solveopt`, minimizer_indicator = -1). The dot products, norms and matrix
# products are Octave's (sequential sums, norm_accumulator_2), so that the iterates replay Dynare's under Octave up to the rounding of the
# likelihood, and with exact gradients (`gradfcn`, grad = 1: Dynare's analytic_derivation). SolvOpt draws no random numbers.
# Constrained problems are not ported.

_sv_dot(a, b) = (s = 0.0; for i in eachindex(a); s += a[i] * b[i]; end; s)

"`apprgrdn.m`: forward-difference gradient with SolvOpt's step rules. Returns (g, fcount)."
function _apprgrdn(x::Vector{Float64}, f::Float64, fun, deltax::Vector{Float64}, obj::Bool)
    fcount = 0
    n = length(x)
    di = abs.(x)
    for i in 1:n
        di[i] < 5e-15 && (di[i] = 5e-15)
    end
    di = deltax .* di
    idx = Int[]
    if obj
        idx = [i for i in 1:n if abs(di[i]) < 2e-10]
        for i in idx
            di[i] = 2e-10 * sign(di[i])
        end
    else
        idx = [i for i in 1:n if abs(di[i]) < 5e-15]
        for i in idx
            di[i] = 5e-15 * sign(di[i])
        end
    end
    y = copy(x)
    g = fill(NaN, n)
    for i in 1:n
        y[i] = x[i] + di[i]
        fi = Float64(fun(y))
        fcount += 1
        if obj
            if fi == f
                for _ in 1:3
                    di[i] = di[i] * 10
                    y[i] = x[i] + di[i]
                    fi = Float64(fun(y))
                    fcount += 1
                    fi != f && break
                end
            end
        end
        g[i] = (fi - f) / di[i]
        if obj
            if i in idx
                y[i] = x[i] - di[i]
                fi = Float64(fun(y))
                fcount += 1
                g[i] = 0.5 * (g[i] + (f - fi) / di[i])
            end
        end
        y[i] = x[i]
    end
    g, fcount
end

const _SV_ENDWARN = ["Premature stop is possible. Try to re-run the routine from the obtained point.",
    "Result may not provide the optimum. The function apparently has many extremum points.",
    "Result may be inaccurate in the coordinates. The function is flat at the optimum.",
    "Result may be inaccurate in a function value. The function is extremely steep at the optimum."]

"""
    solvopt(fun, x0; minimizer_indicator=-1, TolX=1e-6, TolFun=1e-6, MaxIter=15000, SpaceDilation=2.5, LBGradientStep=1e-11, verbosity=1)
        -> (x, f, exitflag, n_f_evals, n_grad_evals, k, message)

`exitflag` is the number of iterations if positive, or the code of an abnormal stop.
"""
function solvopt(fun, x0::AbstractVector; minimizer_indicator=-1.0, TolX=1e-6, TolFun=1e-6, MaxIter=15000, SpaceDilation=2.5,
                 LBGradientStep=1e-11, verbosity=1, gradfcn=nothing)
    # gradfcn(x) -> (f, g): exact gradients (solvopt(x, fun, grad=1, ...), Dynare's analytic_gradient_wrapper); app = 0 in solvopt.m
    app = gradfcn === nothing
    errmes = "SolvOpt error:"; wrnmes = "SolvOpt warning:"
    error31 = "Function value does not exist (NaN is returned)."
    error32 = "Function equals infinity at the point."
    error41 = "Gradient does not exist (NaN is returned by <grad>)."
    error42 = "Gradient equals infinity at the starting point."
    error43 = "Gradient equals zero at the starting point."
    error5 = "Function is unbounded."
    error6 = "Choose another starting point."
    termwarn0 = "SolvOpt: Normal termination."
    termwarn1 = "SolvOpt: Termination warning:"
    appwarn = "The above warning may be reasoned by inaccurate gradient approximation."
    tolx = max(Float64(TolX), 1e-12)
    tolfun = max(Float64(TolFun), 1e-12)
    tolx = max(LBGradientStep * 1e2, tolx)
    tolx = min(tolx, 1.0)
    tolfun = min(tolfun, 1.0)
    spacedil = max(Float64(SpaceDilation), 1.5)
    lbgs = max(Float64(LBGradientStep), 1e-11)
    maxiter = MaxIter
    x = Float64.(x0)
    n = length(x)
    n <= 1 && return x, NaN, -2, 0, 0, 0, errmes * " Argument X has to be a row or column vector of dimension > 1."
    n_f = 0; n_g = 0
    epsnorm = 1e-15; epsnorm2 = 1e-30
    h1 = sign(Float64(minimizer_indicator))
    k = 0
    wdef = 1 / spacedil - 1
    ajb = 1 + 0.1 / n^2
    ajp = 20.0; ajpp = ajp
    ajs = 1.15
    knorms = 0; gnorms = zeros(10)
    dispwarn = verbosity != -1
    dq = 5.1
    du20 = 2.0; du10 = 1.5; du03 = 1.05
    kstore = 3; nsteps = zeros(kstore)
    des = app ? 6.3 : 3.3
    mxtc = 3
    termx = 0; limxterm = 50
    ddx = max(1e-11, lbgs)
    low_bound = -1 + 1e-4
    ZeroGrad = n * 1e-16
    nzero = 0
    lowxbound = max(tolx, 1e-3)
    lowfbound = tolfun^2
    krerun = 0
    detfr = tolfun * 100
    detxr = tolx * 10
    warnno = 0
    kflat = 0
    stepvanish = 0
    stopf = false
    if app
        f = Float64(fun(x))
    else
        f, g = gradfcn(x); f = Float64(f); g = Vector{Float64}(vec(g))
        n_g += 1
    end
    n_f += 1
    if isnan(f)
        return x, f, -3, n_f, n_g, k, errmes * " " * error31 * " " * error6
    elseif abs(f) == Inf
        return x, f, -3, n_f, n_g, k, errmes * " " * error32 * " " * error6
    end
    xrec = copy(x); frec = f
    deltax = h1 * ddx * ones(n)
    if app
        g, fc_ = _apprgrdn(x, f, fun, deltax, true)
        n_f += fc_
    end
    ng = _onorm(g)
    if isnan(ng)
        return x, f, -4, n_f, n_g, k, errmes * " " * error41 * " " * error6
    elseif ng == Inf
        return x, f, -4, n_f, n_g, k, errmes * " " * error42 * " " * error6
    elseif ng < ZeroGrad
        return x, f, -4, n_f, n_g, k, errmes * " " * error43 * " " * error6
    end
    grec = copy(g); nng = ng
    h = h1 * sqrt(tolx) * maximum(abs.(x))
    if abs(minimizer_indicator) != 1
        h = h1 * max(abs(minimizer_indicator), abs(h))
    else
        h = h1 * max(1 / log(ng + 1.1), abs(h))
    end
    B = Matrix{Float64}(I, n, n)
    xx = copy(x); kd = 0; kj = 0; kcheck = 0; kg = 0
    dx = 0.0; laststep = 0.0; fst = f; g1 = copy(g)
    xopt = copy(x); fopt = f; kc = 0; knan = 0; k1 = 0; k2 = 0; ksm = 0; hp = h
    message = ""
    while true                                # restart
        kcheck = 0
        kg = 0
        kj = 0
        B = Matrix{Float64}(I, n, n)
        fst = f; g1 = copy(g); dx = 0.0
        while true                            # iterations
            k += 1; kcheck += 1
            laststep = dx
            gamma = 1 + max(_gpow(ajb, (ajp - kcheck) * n), 2 * tolfun)
            gamma = min(gamma, _gpow(ajs, max(1.0, _glog10(nng + 1))))
            gt = zeros(n)                      # gt = g*B
            for j in 1:n
                t = 0.0
                for i in 1:n
                    t += B[i, j] * g[i]
                end
                gt[j] = t
            end
            w = wdef
            ngt = _onorm(gt); ng1 = _onorm(g1)
            if _sv_dot(gt ./ ngt, g1 ./ ng1) < low_bound
                kj == 2 && (xx = copy(x))
                kj == 0 && (kd = 4)
                kj += 1; w = -0.9; h = h * 2
                if kj > 2 * kd
                    kd += 1
                    warnno = 1
                    # flat bottom detected: only a message
                end
            else
                kj = 0
            end
            z = gt .- g1
            nrmz = _onorm(z)
            if nrmz > epsnorm * _onorm(gt)
                z = z ./ nrmz
                s_ = w * _sv_dot(z, gt)
                g1 = gt .+ s_ .* z
                Bz = zeros(n)                  # B*z' : dgemv 'N'
                for j in 1:n
                    tj = z[j]
                    for i in 1:n
                        Bz[i] += tj * B[i, j]
                    end
                end
                a_ = w .* Bz
                for j in 1:n, i in 1:n
                    B[i, j] = B[i, j] + a_[i] * z[j]
                end
            else
                z = zeros(n)
                nrmz = 0.0
                g1 = copy(gt)
            end
            d1 = _onorm(g1)
            gn = g1 ./ d1
            g0 = zeros(n)                       # (g1/d1)*B'
            for j in 1:n
                t = 0.0
                for i in 1:n
                    t += gn[i] * B[j, i]
                end
                g0[j] = t
            end
            if kcheck > 1
                idx = [i for i in 1:n if abs(g[i]) > ZeroGrad]
                numelem = length(idx)
                if numelem > 0
                    grbnd = epsnorm * numelem^2
                    if all(abs(g1[i]) <= abs(g[i]) * grbnd for i in idx) || nrmz == 0
                        dispwarn && @debug "SolvOpt: Normal re-setting of a transformation matrix."
                        if abs(fst - f) < abs(f) * 0.01
                            ajp = ajp - 10 * n
                        else
                            ajp = ajpp
                        end
                        h = h1 * dx / 3
                        k -= 1
                        break
                    end
                end
            end
            xopt = copy(x); fopt = f; k1 = 0; k2 = 0; ksm = 0; kc = 0; knan = 0; hp = h
            while true                          # one-dimensional search
                x1 = copy(x); f1 = f
                x = x .+ hp .* g0
                f = Float64(fun(x))
                n_f += 1
                if h1 * f == Inf
                    return x, f, -7, n_f, n_g, k, errmes * " " * error5
                end
                if abs(f) == Inf || isnan(f)
                    message = wrnmes * " " * (isnan(f) ? error31 : error32)
                    if ksm != 0 || kc >= mxtc
                        return x1, f1, -3, n_f, n_g, k, message
                    else
                        k2 += 1
                        k1 = 0
                        hp = hp / dq
                        x = copy(x1)
                        f = f1
                        knan = 1
                    end
                elseif all(abs(x[i] - x1[i]) < abs(x[i]) * epsnorm for i in 1:n)
                    stepvanish += 1
                    if stepvanish >= 5
                        return x, f, -14, n_f, n_g, k, termwarn1 * " " * _SV_ENDWARN[4]
                    else
                        x = copy(x1)
                        f = f1
                        hp = hp * 10
                        ksm = 1
                    end
                elseif h1 * f < h1 * _gpow(gamma, sign(f1)) * f1
                    ksm != 0 && break
                    k2 += 1; k1 = 0; hp = hp / dq; x = copy(x1); f = f1
                    kc >= mxtc && break
                else
                    h1 * f <= h1 * f1 && break
                    k1 += 1
                    k2 > 0 && (kc += 1)
                    k2 = 0
                    if k1 >= 20
                        hp = du20 * hp
                    elseif k1 >= 10
                        hp = du10 * hp
                    elseif k1 >= 3
                        hp = du03 * hp
                    end
                end
            end
            dx = _onorm(xopt .- x)
            kg < kstore && (kg += 1)
            kg >= 2 && (nsteps[2:kg] = nsteps[1:kg-1])
            nsteps[1] = dx / (abs(h) * _onorm(g0))
            num = 0.0
            for i in 1:kg
                num += nsteps[i] * (kg - i + 1)
            end
            den = 0.0
            for i in kg:-1:1
                den += i
            end
            kk = num / den
            if kk > des
                kg == 1 ? (h = h * (kk - des + 1)) : (h = h * sqrt(kk - des + 1))
            elseif kk < des
                h = h * sqrt(kk / des)
            end
            stepvanish += ksm
            if app
                deltax = [(s_ = sign(g0[i])) == 0 ? 1.0 : s_ for i in 1:n]
                deltax = h1 * ddx .* deltax
                g, fcnt = _apprgrdn(x, f, fun, deltax, true)
                n_f += fcnt
            else
                g = Vector{Float64}(vec(gradfcn(x)[2])); n_g += 1
            end
            ng = _onorm(g)
            if isnan(ng)
                return x, f, -4, n_f, n_g, k, errmes * " " * error41
            elseif ng == Inf
                return x, f, -4, n_f, n_g, k, errmes * " " * error42
            elseif ng < ZeroGrad
                ng = ZeroGrad
            end
            if h1 * f > h1 * frec
                frec = f; xrec = copy(x); grec = copy(g)
            end
            if ng > ZeroGrad
                knorms < 10 && (knorms += 1)
                knorms >= 2 && (gnorms[2:knorms] = gnorms[1:knorms-1])
                gnorms[1] = ng
                pr = 1.0
                for i in 1:knorms
                    pr *= gnorms[i]
                end
                nng = _gpow(pr, 1 / knorms)
            end
            termflag = true
            kcheck <= 5 && (termflag = false)
            knan != 0 && (termflag = false)
            kc >= mxtc && (termflag = false)
            if termflag
                idx = [i for i in 1:n if abs(x[i]) >= lowxbound]
                if isempty(idx) || all(abs(xopt[i] - x[i]) <= tolx * abs(x[i]) for i in idx)
                    termx += 1
                    if abs(f - frec) > detfr * abs(f) && abs(f - fopt) <= tolfun * abs(f) && krerun <= 3
                        if any(abs(xrec[i] - x[i]) > detxr * abs(x[i]) for i in idx)
                            x = copy(xrec); f = frec; g = copy(grec); ng = _onorm(g)
                            krerun += 1
                            h = h1 * max(dx, detxr * _onorm(x)) / krerun
                            warnno = 2
                            break
                        else
                            h = h * 10
                        end
                    elseif abs(f - fopt) <= tolfun * abs(f) || abs(f) <= lowfbound || (abs(f - fopt) <= tolfun && termx >= limxterm)
                        if stopf
                            if dx <= laststep
                                if warnno == 1 && ng < sqrt(tolfun)
                                    warnno = 0
                                end
                                if !app && any(abs.(g) .<= epsnorm2)
                                    warnno = 3
                                end
                                if warnno != 0
                                    message = termwarn1 * " " * _SV_ENDWARN[warnno] * (app ? " " * appwarn : "")
                                    return x, f, -warnno - 10, n_f, n_g, k, message
                                else
                                    return x, f, k, n_f, n_g, k, termwarn0
                                end
                            end
                        else
                            stopf = true
                        end
                    elseif dx < 1e-12 * max(_onorm(x), 1.0) && termx >= limxterm
                        return xrec, frec, -14, n_f, n_g, k, termwarn1 * " " * _SV_ENDWARN[4] * (app ? " " * appwarn : "")
                    else
                        stopf = false
                    end
                end
            end
            if k == maxiter
                return x, f, -9, n_f, n_g, k, wrnmes * " Iterations limit exceeded."
            end
            if ng <= ZeroGrad
                nzero += 1
                if nzero >= 3
                    return x, f, -8, n_f, n_g, k, wrnmes * " Gradient is zero at the point, but stopping criteria are not fulfilled."
                end
                g0 = -h .* g0 ./ 2
                for _ in 1:10
                    x = x .+ g0
                    f = Float64(fun(x))
                    n_f += 1
                    if abs(f) == Inf
                        return x, f, -3, n_f, n_g, k, errmes * " " * error32
                    elseif isnan(f)
                        return x, f, -3, n_f, n_g, k, errmes * " " * error31
                    end
                    if app
                        deltax = [(s_ = sign(g0[i])) == 0 ? 1.0 : s_ for i in 1:n]
                        deltax = h1 * ddx .* deltax
                        g, fcnt = _apprgrdn(x, f, fun, deltax, true)
                        n_f += fcnt
                    else
                        g = Vector{Float64}(vec(gradfcn(x)[2])); n_g += 1
                    end
                    ng = _onorm(g)
                    if ng == Inf
                        return x, f, -4, n_f, n_g, k, errmes * " " * error42
                    elseif isnan(ng)
                        return x, f, -4, n_f, n_g, k, errmes * " " * error41
                    end
                    ng > ZeroGrad && break
                end
                if ng <= ZeroGrad
                    return x, f, -8, n_f, n_g, k, termwarn1 * " Gradient is zero at the point, but stopping criteria are not fulfilled."
                end
                h = h1 * dx
                break
            end
            if abs(f - fopt) < abs(fopt) * tolfun && kcheck > 5 && ng < 1
                idx = [i for i in 1:n if abs(g[i]) <= epsnorm2]
                ni = length(idx)
                if ni >= 1 && ni <= n / 2 && kflat <= 3
                    kflat += 1
                    warnno = 1
                    x1 = copy(x); fm = f
                    for j in idx
                        y = x[j]; f2 = fm
                        if y == 0
                            x1[j] = 1
                        elseif abs(y) < 1
                            x1[j] = sign(y)
                        else
                            x1[j] = y
                        end
                        for _ in 1:20
                            x1[j] = x1[j] / 1.15
                            f1 = Float64(fun(x1))
                            n_f += 1
                            if abs(f1) != Inf && !isnan(f1)
                                if h1 * f1 > h1 * fm
                                    y = x1[j]
                                    fm = f1
                                elseif h1 * f2 > h1 * f1
                                    break
                                elseif f2 == f1
                                    x1[j] = x1[j] / 1.5
                                end
                                f2 = f1
                            end
                        end
                        x1[j] = y
                    end
                    if h1 * fm > h1 * f
                        if app
                            deltax = h1 * ddx * ones(length(deltax))
                            gt, fcnt = _apprgrdn(x1, fm, fun, deltax, true)
                            n_f += fcnt
                        else
                            gt = Vector{Float64}(vec(gradfcn(x1)[2])); n_g += 1
                        end
                        ngt = _onorm(gt)
                        if !isnan(ngt) && ngt > epsnorm2
                            tolfun = tolfun / 5
                            x = copy(x1); g = gt; ng = ngt; f = fm
                            h = h1 * dx / 3
                            break
                        end
                    end
                end
            end
        end                                   # iterations
    end                                       # restart
end
