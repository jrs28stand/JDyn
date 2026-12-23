# Prior distributions with Dynare's parameterisations (port of pydyn/priors.py, which follows
# Dynare 7.2's matlab/estimation/{set_prior, priordens, prior_bounds}.m and matlab/distributions/*.m).
#
# Shape codes are those of the preprocessor and `bayestopt_.pshape`:
# 1 beta, 2 gamma, 3 normal, 4 inverse gamma type 1, 5 uniform, 6 inverse gamma type 2, 8 Weibull;
# 0 means "no prior" (maximum likelihood).

struct PriorError <: Exception
    msg::String
end
Base.showerror(io::IO, e::PriorError) = print(io, "PriorError: ", e.msg)

const SHAPE_NAMES = Dict(0 => "none", 1 => "beta", 2 => "gamma", 3 => "normal", 4 => "inv_gamma1",
                         5 => "uniform", 6 => "inv_gamma2", 8 => "weibull")
const SHAPE_CODES = Dict("none" => 0, "beta" => 1, "gamma" => 2, "normal" => 3, "inv_gamma1" => 4, "uniform" => 5,
    "inv_gamma2" => 6, "weibull" => 8, "inv_gamma" => 4, "invgamma" => 4, "invgamma1" => 4, "invgamma2" => 6,
    "beta_pdf" => 1, "gamma_pdf" => 2, "normal_pdf" => 3, "inv_gamma_pdf" => 4, "inv_gamma1_pdf" => 4,
    "uniform_pdf" => 5, "inv_gamma2_pdf" => 6, "weibull_pdf" => 8)

# ---------------------------------------------------------------------- (mean, variance) -> hyper-parameters
"Shape parameters (a, b) of a beta distribution on [lb, ub] (beta_specification.m)."
function beta_specification(mu, sigma2, lb=0.0, ub=1.0)
    (mu < lb || mu > ub) && throw(PriorError("beta prior: mean $mu outside [$lb, $ub]"))
    len = ub - lb
    mu = (mu - lb) / len
    sigma2 = sigma2 / (len * len)
    sigma2 > (1 - mu) * mu && throw(PriorError("beta prior: the std has to be smaller than $(sqrt((1 - mu) * mu) * len)"))
    a = (1 - mu) * mu * mu / sigma2 - mu
    b = a * (1 / mu - 1)
    a, b
end

"Shape a and scale b of a gamma distribution shifted by lb (gamma_specification.m)."
function gamma_specification(mu, sigma2, lb=0.0)
    mu < lb && throw(PriorError("gamma prior: mean $mu below the lower bound $lb"))
    isinf(sigma2) && throw(PriorError("gamma prior: the variance has to be finite"))
    mu = mu - lb
    b = sigma2 / mu
    mu / b, b
end

function _ig1fun(nu, mu2, sigma2)
    if octave_exact()           # Octave's log and gammaln are glibc's: the bisection of inverse_gamma_specification takes the same branches
        return _glog(2 * mu2) - _glog((sigma2 + mu2) * (nu - 2)) + 2 * (_glgamma(nu / 2) - _glgamma((nu - 1) / 2))
    end
    log(2 * mu2) - log((sigma2 + mu2) * (nu - 2)) + 2 * (SpecialFunctions.loggamma(nu / 2) - SpecialFunctions.loggamma((nu - 1) / 2))
end

"(s, nu) of an inverse gamma distribution of type 1 or 2, shifted by lb (inverse_gamma_specification.m; its bug `inv-gamma2-shifted` with `replicate_dynare_bugs`)."
function inverse_gamma_specification(mu, sigma2, lb=0.0, type=1; replicate_dynare_bugs::Bool=false)
    sigma2 <= 0 && throw(PriorError("inverse gamma prior: the variance must be positive"))
    mu <= lb && throw(PriorError("inverse gamma prior: mean $mu must be above the lower bound $lb"))
    sigma = sqrt(sigma2)
    mu2 = (mu - lb) * (mu - lb)
    if type == 2
        nu = 2 * (2 + mu2 / sigma2)
        s = 2 * (lb != 0 && !dynare_bug("inv-gamma2-shifted", replicate_dynare_bugs) ? mu - lb : mu) * (1 + mu2 / sigma2)     # Dynare: mu
        return s, nu
    end
    type == 1 || throw(PriorError("inverse gamma prior: type must be 1 or 2"))
    isfinite(sigma2) || return 2 * mu2 / pi, 2.0
    nu = sqrt(2 * (2 + mu2 / sigma2))
    nu2, nu1 = 2 * nu, 2.0
    err, err2 = _ig1fun(nu, mu2, sigma2), _ig1fun(nu2, mu2, sigma2)
    if err2 > 0
        while nu2 < 1e12
            nu1, nu2 = nu2, nu2 * 2
            err2 = _ig1fun(nu2, mu2, sigma2)
            err2 < 0 && break
        end
        err2 > 0 && throw(PriorError("inverse gamma prior: no interval with a sign change; the prior variance is probably too small compared with the prior mean"))
    end
    while abs(nu2 / nu1 - 1) > 1e-14
        if err > 0
            nu1 = nu
            if nu < nu2
                nu = nu2
            else
                nu = 2 * nu
                nu2 = nu
            end
        else
            nu2 = nu
        end
        nu = (nu1 + nu2) / 2
        err = _ig1fun(nu, mu2, sigma2)
    end
    s = (sigma2 + mu2) * (nu - 2)
    if abs(log(mu - lb) - log(sqrt(s / 2)) - SpecialFunctions.loggamma((nu - 1) / 2) + SpecialFunctions.loggamma(nu / 2)) > 1e-7 ||
       abs(sigma - sqrt(s / (nu - 2) - (mu - lb) * (mu - lb))) > 1e-7
        throw(PriorError("inverse gamma prior: failed in solving for the hyper-parameters"))
    end
    s, nu
end

_osign(v::Float64) = v == 0 ? 0.0 : (isnan(v) ? v : copysign(1.0, v))

"""
Octave 8.4's fminbnd.m with its default options (golden section and parabolic interpolation, TolX 1e-4, 500 iterations and
evaluations), statement for statement: (x, fval, info). GPL-3.0-or-later, Copyright (C) 2008-2023 The Octave Project Developers.
"""
function _octave_fminbnd(fcn, a::Float64, b::Float64; tolx=1e-4, maxiter=500, maxfev=500)
    info = 0; niter = 0; nfev = 0
    c = 0.5 * (3 - sqrt(5.0))
    v = a + c * (b - a)
    w = x = v
    e = 0.0; d = 0.0
    fv = fw = fval = fcn(x)
    nfev += 1
    sqrteps = eps(Float64)
    while niter < maxiter && nfev < maxfev
        xm = 0.5 * (a + b)
        tol = 2 * sqrteps * abs(x) + tolx / 3
        if abs(x - xm) <= (2 * tol - 0.5 * (b - a))
            info = 1
            break
        end
        dogs = false
        if abs(e) > tol
            r = (x - w) * (fval - fv)
            q = (x - v) * (fval - fw)
            p = (x - v) * q - (x - w) * r
            q = 2 * (q - r)
            p *= -_osign(q)
            q = abs(q)
            r = e
            e = d
            if abs(p) < abs(0.5 * q * r) && p > q * (a - x) && p < q * (b - x)
                d = p / q
                u = x + d
                if min(u - a, b - u) < 2 * tol
                    d = tol * (_osign(xm - x) + (xm == x))
                end
            else
                dogs = true
            end
        else
            dogs = true
        end
        if dogs
            e = x >= xm ? a - x : b - x
            d = c * e
        end
        u = x + max(abs(d), tol) * (_osign(d) + (d == 0))
        fu = fcn(u)
        niter += 1; nfev += 1
        if fu < fval
            u < x ? (b = x) : (a = x)
            v = w; fv = fw
            w = x; fw = fval
            x = u; fval = fu
        else
            u < x ? (a = u) : (b = u)
            if fu <= fw || w == x
                v = w; fv = fw
                w = u; fw = fu
            elseif fu <= fv || v == x || v == w
                v = u; fv = fu
            end
        end
    end
    x, fval, info
end

# Octave's max/min of two values ignore a NaN operand (Julia's propagate it)
_onanmax(a::Float64, b::Float64) = isnan(a) ? b : (isnan(b) ? a : max(a, b))
_onanmin(a::Float64, b::Float64) = isnan(a) ? b : (isnan(b) ? a : min(a, b))
"length (unique (v)) of Octave: every NaN is a distinct value."
_ounique_len(v) = (nn = count(isnan, v); nn + length(unique(filter(!isnan, v))))

"""
Octave 8.4's fzero.m (Alefeld, Potra and Shi's algorithm 748 as modified there), statement for statement, with its options: `x0` is one
starting point (the bracket search of fzero.m) or a bracket [a b]; `tolx` TolX, `maxiter` MaxIter, `maxfev` MaxFunEvals, `funvalcheck`
FunValCheck = "on" (a NaN value is an error), `outfcn(x, optv, state)` OutputFcn (true stops: info = -1), `err(msg)` raises the errors
(`fzero: not a valid initial bracketing`, `fzero: zero point is not bracketed`, `fzero: NaN value encountered`). Returns
(x, fval, info, output) with output = (iterations, funcCount, algorithm, bracketx, brackety). GPL-3.0-or-later, Copyright (C) 2008-2023
The Octave Project Developers.
"""
function _octave_fzero_full(fcn0, x0::AbstractVector{Float64}; tolx=eps(Float64), maxiter=Inf, maxfev=Inf, funvalcheck=false, outfcn=nothing,
                            err=msg -> throw(PriorError(msg)))
    fcn = funvalcheck ? (x -> (fx = Float64(fcn0(x)); isnan(fx) && err("fzero: NaN value encountered"); fx)) : (x -> Float64(fcn0(x)))
    mu = 0.5
    info = 0; niter = 0; nfev = 0
    x = fval = NaN
    a = x0[1]; fa = fcn(a); nfev = 1
    if length(x0) > 1
        b = x0[2]; fb = fcn(b); nfev += 1
    else
        aa = abs(a) < 0.001 ? (a == 0 ? 0.1 : _osign(a) * 0.1) : a
        b = fb = NaN
        for srch in (-0.01, +0.025, -0.05, +0.10, -0.25, +0.50, -1.0, +2.5, -5.0, +10.0, -50.0, +100.0, -500.0, +1000.0)
            b = aa + aa * srch
            fb = fcn(b); nfev += 1
            _osign(fa) * _osign(fb) <= 0 && break
        end
    end
    if b < a
        a, b, fa, fb = b, a, fb, fa
    end
    _osign(fa) * _osign(fb) <= 0 || err("fzero: not a valid initial bracketing")
    slope0 = (fb - fa) / (b - a)
    if fa == 0
        b = a; fb = fa
    elseif fb == 0
        a = b; fa = fb
    end
    itype = 1
    u, fu = abs(fa) < abs(fb) ? (a, fa) : (b, fb)
    macheps = eps(Float64)
    d = e = u
    fd = fe = fu
    mba = mu * (b - a)
    c = NaN
    while niter < maxiter && nfev < maxfev
        if itype == 1
            if b - a <= 2 * (2 * abs(u) * macheps + tolx)
                x = u; fval = fu; info = 1
                break
            end
            c = (abs(fa) <= 1e3 * abs(fb) && abs(fb) <= 1e3 * abs(fa)) ? u - (a - b) / (fa - fb) * fu : 0.5 * (a + b)
            d = u; fd = fu
            itype = 5
        elseif itype == 2 || itype == 3
            l = _ounique_len([fa, fb, fd, fe])
            if l == 4
                q11 = (d - e) * fd / (fe - fd)
                q21 = (b - d) * fb / (fd - fb)
                q31 = (a - b) * fa / (fb - fa)
                d21 = (b - d) * fd / (fd - fb)
                d31 = (a - b) * fb / (fb - fa)
                q22 = (d21 - q11) * fb / (fe - fb)
                q32 = (d31 - q21) * fa / (fd - fa)
                d32 = (d31 - q21) * fd / (fd - fa)
                q33 = (d32 - q22) * fa / (fe - fa)
                c = a + q31 + q32 + q33
            end
            if l < 4 || _osign(c - a) * _osign(c - b) > 0
                a0 = fa
                a1 = (fb - fa) / (b - a)
                a2 = ((fd - fb) / (d - b) - a1) / (d - a)
                c = a - a0 / a1
                if a2 != 0
                    c = a - a0 / a1
                    for _ in 1:itype
                        pc = a0 + (a1 + a2 * (c - b)) * (c - a)
                        pdc = a1 + a2 * (2 * c - a - b)
                        if pdc == 0
                            c = a - a0 / a1
                            break
                        end
                        c -= pc / pdc
                    end
                end
            end
            itype += 1
        elseif itype == 4
            c = u - 2 * (b - a) / (fb - fa) * fu
            abs(c - u) > 0.5 * (b - a) && (c = 0.5 * (b + a))
            itype = 5
        elseif itype == 5
            c = 0.5 * (b + a)
            itype = 2
        end
        delta = 2 * 0.7 * (2 * abs(u) * macheps + tolx)
        c = (b - a) <= 2 * delta ? (a + b) / 2 : _onanmax(a + delta, _onanmin(b - delta, c))
        x = c
        fval = fc = fcn(c)
        niter += 1; nfev += 1
        if _osign(fc - fa) * _osign(fc - fb) >= 0
            fe = fc
        else
            e = d; fe = fd
        end
        if _osign(fa) * _osign(fc) < 0
            d = b; fd = fb
            b = c; fb = fc
        elseif _osign(fb) * _osign(fc) < 0
            d = a; fd = fa
            a = c; fa = fc
        elseif fc == 0
            a = b = c; fa = fb = fc
            info = 1
            break
        else
            err("fzero: zero point is not bracketed")
        end
        if outfcn !== nothing && outfcn(x, (funccount=nfev, fval=fval, iteration=niter), "iter")
            info = -1
            break
        end
        u, fu = abs(fa) < abs(fb) ? (a, fa) : (b, fb)
        if b - a <= 2 * (2 * abs(u) * macheps + tolx)
            info = 1
            break
        end
        (itype == 5 && (b - a) <= mba) && (itype = 2)
        itype == 2 && (mba = mu * (b - a))
    end
    if info == 1 && (b - a) != 0 && abs((fb - fa) / (b - a) / slope0) > max(1e6, 0.5 / (macheps + tolx))
        info = -5
    end
    x, fval, info, (iterations=niter, funcCount=nfev, algorithm="bisection, interpolation", bracketx=[a, b], brackety=[fa, fb])
end
"fzero.m from one starting point with its default options: (x, fval, info)."
function _octave_fzero(fcn, x0::Float64; tolx=eps(Float64), maxiter=Inf, maxfev=Inf)
    r = _octave_fzero_full(fcn, [x0]; tolx=tolx, maxiter=maxiter, maxfev=maxfev)
    r[1], r[2], r[3]
end

const _LIBM_TGAMMA = Ref{Ptr{Cvoid}}(C_NULL)
"Octave's gamma(x) of a real scalar: the C library's tgamma (Julia's gamma where libm cannot be loaded)."
function _otgamma(x::Float64)
    if _LIBM_TGAMMA[] == C_NULL
        try
            _LIBM_TGAMMA[] = Libc.Libdl.dlsym(Libc.Libdl.dlopen("libm.so.6"), :tgamma)
        catch
            return SpecialFunctions.gamma(x)
        end
    end
    ccall(_LIBM_TGAMMA[], Float64, (Float64,), x)
end

"""
(shape, scale) of a Weibull distribution shifted by lb: weibull_specification.m (Octave's fminbnd of the squared moment equation on
[1e-9, 100], then Octave's fzero from there; gammaln = the C library's lgamma, gamma = tgamma), so the hyper-parameters are Dynare's
to the last bit.
"""
function weibull_specification(mu, sigma2, lb=0.0)
    mu < lb && throw(PriorError("Weibull prior: mean $mu below the lower bound $lb"))
    isinf(sigma2) && throw(PriorError("Weibull prior: the variance has to be finite"))
    mu = Float64(mu - lb)
    mu2 = mu * mu
    eqn(k) = _lgamma(1 + 2 / k) - 2 * _lgamma(1 + 1 / k) - _mlog(1 + sigma2 / mu2)
    eqn2(k) = (v = eqn(k); v * v)
    kstar = _octave_fminbnd(eqn2, 1e-9, 100.0)[1]
    shape, _, exitflag = _octave_fzero(eqn, kstar)
    exitflag < 1 && return NaN, NaN
    shape, mu / _otgamma(1 + 1 / shape)
end

"(mean, std, lower, upper) of a uniform prior (uniform_specification.m)."
function uniform_specification(m, s, p3, p4)
    if !(isnan(p3) || isnan(p4))
        (isnan(m) && isnan(s)) || throw(PriorError("uniform prior: with lower and upper bounds given, leave mean and std empty"))
        return (p3 + p4) / 2, (p4 - p3) / sqrt(12), p3, p4
    end
    (isfinite(m) && isfinite(s)) || throw(PriorError("uniform prior: mean or standard deviation is not finite"))
    m, s, m - s * sqrt(3), m + s * sqrt(3)
end

# ---------------------------------------------------------------------- log densities (lpdf*.m)
# Octave's lgamma / betaln are the C library's lgamma (glibc here); Julia's loggamma differs from it by an ulp in about a quarter of the cases.
# The densities below use the system's libm lgamma when it can be loaded (Linux), Julia's loggamma otherwise.
const _LIBM_LGAMMA = Ref{Ptr{Cvoid}}(C_NULL)
function _init_libm_lgamma()
    try
        h = Libc.Libdl.dlopen("libm.so.6")
        _LIBM_LGAMMA[] = Libc.Libdl.dlsym(h, :lgamma)
    catch
        _LIBM_LGAMMA[] = C_NULL
    end
end
function _lgamma(x::Float64)
    p = _LIBM_LGAMMA[]
    p == C_NULL ? SpecialFunctions.loggamma(x) : ccall(p, Float64, (Float64,), x)
end
_lgamma(x::Real) = _lgamma(Float64(x))

lpdf_beta(x, a, b, aa=0.0, bb=1.0) = !(x - aa > 0 && x - bb < 0) ? -Inf :
    -(_lgamma(a) + _lgamma(b) - _lgamma(a + b)) + (a - 1) * _mlog(x - aa) + (b - 1) * _mlog(bb - x) - (a + b - 1) * _mlog(bb - aa)
lpdf_gamma(x, a, b) = !(x > 0) ? -Inf : -_lgamma(a) - a * _mlog(b) + (a - 1) * _mlog(x) - x / b
lpdf_normal(x, a, b) = -_mlog(b) - 0.5 * _mlog(2 * pi) - 0.5 * ((x - a) / b) * ((x - a) / b)
lpdf_ig1(x, s, nu) = !(x > 0) ? -Inf : _mlog(2) - _lgamma(0.5 * nu) - 0.5 * nu * (_mlog(2) - _mlog(s)) -
                                       (nu + 1) * _mlog(x) - 0.5 * s / (x * x)
lpdf_ig2(x, s, nu) = !(x > 0) ? -Inf : -_lgamma(0.5 * nu) - (0.5 * nu) * (_mlog(2) - _mlog(s)) -
                                       0.5 * (nu + 2) * _mlog(x) - 0.5 * s / x

# log, ^: Octave's (glibc; src/octave_arith.jl)
"Weibull log density (shape a, scale b, location c); reproduces lpdfgweibull.m, including its value 1.0 at x == c when the shape is one."
function lpdf_weibull(x, a, b, c=0.0)
    !(x - c >= 0) && return -Inf
    (abs(a - 1) < 1e-12 && x - c < 1e-12) && return 1.0
    x0 = x - c
    _mlog(a) - a * _mlog(b) + (a - 1) * _mlog(x0) - _mpow(x0 / b, a)
end

# ---------------------------------------------------------------------- a set of independent priors
"""
    Prior(shape, p1, p2, p3=nothing, p4=nothing; names=nothing)

Independent priors for a parameter vector, as Dynare's `bayestopt_`: `shape` integer codes (or names),
`p1`/`p2` prior mean and standard deviation, `p3`/`p4` bounds of the generalised distributions (NaN for the
defaults). After construction `p6`/`p7` hold the hyper-parameters as `set_prior.m` computes them: beta (a, b),
gamma (shape, scale), normal (mean, std), inverse gamma 1 and 2 (s, nu), uniform (lower, upper), Weibull (shape, scale).
"""
struct Prior
    shape::Vector{Int}
    p1::Vector{Float64}
    p2::Vector{Float64}
    p3::Vector{Float64}
    p4::Vector{Float64}
    p6::Vector{Float64}
    p7::Vector{Float64}
    names::Vector{String}
end

function Prior(shape, p1, p2, p3=nothing, p4=nothing; names=nothing, replicate_dynare_bugs::Bool=false)
    n = length(shape)
    sh = Int[s isa AbstractString ? SHAPE_CODES[s] : Int(s) for s in shape]
    p1 = Float64.(collect(p1)); p2 = Float64.(collect(p2))
    p3 = p3 === nothing ? fill(NaN, n) : Float64.(collect(p3))
    p4 = p4 === nothing ? fill(NaN, n) : Float64.(collect(p4))
    p6 = fill(NaN, n); p7 = fill(NaN, n)
    nm = names === nothing ? ["p$i" for i in 1:n] : String.(collect(names))
    any((sh .!= 0) .& (p2 .== 0)) && throw(PriorError("a prior standard deviation of zero is not allowed"))
    for i in 1:n
        try
            _specify!(sh[i], p1, p2, p3, p4, p6, p7, i, replicate_dynare_bugs)
        catch e
            e isa PriorError && throw(PriorError("$(nm[i]): $(e.msg)"))
            rethrow()
        end
    end
    Prior(sh, p1, p2, p3, p4, p6, p7, nm)
end

function _specify!(sh, p1, p2, p3, p4, p6, p7, i, replicate_dynare_bugs)
    sh == 0 && return
    a1, a2, a3, a4 = p1[i], p2[i], p3[i], p4[i]
    if sh == 1
        a3 = isnan(a3) ? 0.0 : a3
        a4 = isnan(a4) ? 1.0 : a4
        p6[i], p7[i] = beta_specification(a1, _opow2(a2), a3, a4)
    elseif sh == 2
        a3 = isnan(a3) ? 0.0 : a3
        a4 = isnan(a4) ? Inf : a4
        p6[i], p7[i] = gamma_specification(a1, _opow2(a2), a3)
    elseif sh == 3
        a3 = isnan(a3) ? -Inf : a3
        a4 = isnan(a4) ? Inf : a4
        p6[i], p7[i] = a1, a2
    elseif sh == 4 || sh == 6
        a3 = isnan(a3) ? 0.0 : a3
        a4 = isnan(a4) ? Inf : a4
        p6[i], p7[i] = inverse_gamma_specification(a1, _opow2(a2), a3, sh == 4 ? 1 : 2; replicate_dynare_bugs)
    elseif sh == 5
        p1[i], p2[i], p6[i], p7[i] = uniform_specification(a1, a2, a3, a4)
        a3, a4 = p6[i], p7[i]
    elseif sh == 8
        a3 = isnan(a3) ? 0.0 : a3
        a4 = isnan(a4) ? Inf : a4
        p6[i], p7[i] = weibull_specification(a1, _opow2(a2), a3)
    else
        throw(PriorError("unknown prior shape $sh"))
    end
    p3[i], p4[i] = a3, a4
end

Base.length(p::Prior) = length(p.shape)
is_bayesian(p::Prior) = any(>(0), p.shape)

"Log density of every element (`-Inf` outside the support)."
function logpdf_each(p::Prior, x::AbstractVector)
    out = zeros(length(p))
    for i in eachindex(p.shape)
        sh, xi, p3, p4, p6, p7 = p.shape[i], x[i], p.p3[i], p.p4[i], p.p6[i], p.p7[i]
        out[i] = sh == 1 ? lpdf_beta(xi, p6, p7, p3, p4) :
                 sh == 2 ? lpdf_gamma(xi - p3, p6, p7) :
                 sh == 3 ? lpdf_normal(xi, p6, p7) :
                 sh == 4 ? lpdf_ig1(xi - p3, p6, p7) :
                 sh == 5 ? ((xi - p3 < 0 || xi - p4 > 0) ? -Inf : log(1.0 / (p4 - p3))) :
                 sh == 6 ? lpdf_ig2(xi - p3, p6, p7) :
                 sh == 8 ? lpdf_weibull(xi, p6, p7, p3) : 0.0
    end
    out
end

"""
Joint log prior density as `priordens.m` (0 for a model without priors): the elements are summed sequentially within each prior shape
(beta, gamma, normal, inverse gamma 1, uniform, inverse gamma 2, Weibull, in that order) and the group sums are added to the running
total in that order; priordens.m returns at once when the total is infinite after any group but the normal one.
"""
function logpdf(p::Prior, x::AbstractVector)
    out = logpdf_each(p, x)
    tot = 0.0
    for sh in (1, 2, 3, 4, 5, 6, 8)
        found = false
        g = 0.0
        for i in eachindex(p.shape)
            if p.shape[i] == sh
                found = true
                g += out[i]
            end
        end
        found || continue
        tot = tot + g
        sh != 3 && isinf(tot) && return tot
    end
    tot
end

"""
Joint log prior density as dprior's `density` method (@dprior/density.m; Dynare's `Prior.density`, used by the SMC samplers'
tempered_likelihood.m): uniform priors first as `-sum(log(p4-p3))`, then the normal, gamma, beta, inverse gamma 1, inverse gamma 2
and Weibull groups, each summed sequentially and added to the total, returning at once when the total is infinite after any group
but the normal one. Differs from `logpdf` (priordens.m) in the order of the groups and the uniform term.
"""
function dprior_logpdf(p::Prior, x::AbstractVector)
    lpd = 0.0
    iu = findall(==(5), p.shape)
    if !isempty(iu)
        any(i -> x[i] - p.p3[i] < 0 || x[i] - p.p4[i] > 0, iu) && return -Inf
        s = 0.0
        for i in iu
            s += _glog(p.p4[i] - p.p3[i])
        end
        lpd = lpd - s
    end
    out = nothing
    for sh in (3, 2, 1, 4, 6, 8)
        idx = findall(==(sh), p.shape)
        isempty(idx) && continue
        out === nothing && (out = logpdf_each(p, x))
        g = 0.0
        for i in idx
            g += out[i]
        end
        lpd = lpd + g
        sh != 3 && isinf(lpd) && return lpd
    end
    lpd
end

# Octave's (statistics 1.6.3 / Octave 8.4) quantiles, ported in src/octave_specfun.jl: prior_bounds.m's truncated bounds
_norminv(q, mu, sigma) = _o_norminv(Float64(q), Float64(mu), Float64(sigma))
_gaminv(q, a, scale) = _o_gaminv(Float64(q), Float64(a), Float64(scale))
_betainv(q, a, b) = _o_betainv(Float64(q), Float64(a), Float64(b))
_wblinv(q, scale, shape) = _o_wblinv(Float64(q), Float64(scale), Float64(shape))
"""
    prior_bounds(p, trunc=0.0) -> (lb, ub)

Support of each prior (`prior_bounds.m`); with `trunc` > 0 the quantiles `trunc` and `1 - trunc`.
"""
function prior_bounds(p::Prior, trunc::Real=0.0)
    n = length(p)
    lb, ub = fill(-Inf, n), fill(Inf, n)
    q = trunc
    for i in 1:n
        sh, p3, p4, p6, p7 = p.shape[i], p.p3[i], p.p4[i], p.p6[i], p.p7[i]
        if sh == 1
            lb[i], ub[i] = q == 0 ? (p3, p4) : (_betainv(q, p6, p7) * (p4 - p3) + p3, _betainv(1 - q, p6, p7) * (p4 - p3) + p3)
        elseif sh == 2
            lb[i], ub[i] = q == 0 ? (p3, Inf) : (_gaminv(q, p6, p7) + p3, _gaminv(1 - q, p6, p7) + p3)
        elseif sh == 3
            lb[i], ub[i] = q == 0 ? (p3, p4) : (max(_norminv(q, p6, p7), p3), min(_norminv(1 - q, p6, p7), p4))
        elseif sh == 4
            lb[i], ub[i] = q == 0 ? (p3, Inf) : (1 / sqrt(_gaminv(1 - q, p7 / 2, 2 / p6)) + p3, 1 / sqrt(_gaminv(q, p7 / 2, 2 / p6)) + p3)
        elseif sh == 5
            lb[i], ub[i] = q == 0 ? (p6, p7) : (p6 + (p7 - p6) * q, p7 - (p7 - p6) * q)
        elseif sh == 6
            lb[i], ub[i] = q == 0 ? (p3, Inf) : (1 / _gaminv(1 - q, p7 / 2, 2 / p6) + p3, 1 / _gaminv(q, p7 / 2, 2 / p6) + p3)
        elseif sh == 8
            lb[i], ub[i] = q == 0 ? (p3, Inf) : (p3 + _wblinv(q, p7, p6), p3 + _wblinv(1 - q, p7, p6))
        end
    end
    lb, ub
end
