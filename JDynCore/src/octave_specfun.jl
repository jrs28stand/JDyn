# The quantile functions Dynare's prior_bounds.m calls under Octave 8.4 (with the statistics package 1.6.3 that Dynare requires),
# for scalar arguments, statement for statement:
#   statistics 1.6.3 dist_fun: betainv.m (Newton on betacdf/betapdf), betacdf.m, betapdf.m, gaminv.m (gammaincinv), norminv.m
#   (erfcinv), wblinv.m;
#   Octave 8.4 scripts/specfun: gammaincinv.m, gammainc.m, betainc.m; libinterp __gammainc__.cc and __betainc__.cc (the continued
#   fractions); liboctave lo-specfun.cc erfcinv (Acklam's approximation and one Halley step).
# Scalar Octave arithmetic: `x^y` and `x.^y` of scalars are glibc's pow (also for integer y), exp/log/log1p/expm1/erf/tgamma/lgamma
# are glibc's. Julia's SpecialFunctions quantiles use other algorithms (pydyn: betainv(1e-10, 2.5, 3.5) differs by 2.3e-8 relative).
# Used for the truncated prior bounds (prior_trunc > 0: the slice sampler's default 1e-10) in both modes: free, and a logic match
# (the values are Octave's, not more accurate ones).

# _glog1p, _gexpm1, _gerf: src/glibc_math.jl
_opow(x::Float64, y::Real) = _gpow(x, Float64(y))
_ogamma(x::Float64) = x == 0 ? (signbit(x) ? -Inf : Inf) : ((x < 0 && round(x) == x) || isinf(x)) ? Inf : isnan(x) ? NaN : _otgamma(x)

# ---------------------------------------------------------------------------------------------- erfcinv (lo-specfun.cc)
function _o_erfcinv(x::Float64)
    a = (-2.806989788730439e+01, 1.562324844726888e+02, -1.951109208597547e+02, 9.783370457507161e+01, -2.168328665628878e+01, 1.772453852905383e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01)
    c = (-5.504751339936943e-03, -2.279687217114118e-01, -1.697592457770869e+00, -1.802933168781950e+00, 3.093354679843505e+00, 2.077595676404383e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    spi2 = 8.862269254527579e-01
    pbreak_lo = 0.04850; pbreak_hi = 1.95150
    if x >= pbreak_lo && x <= pbreak_hi
        q = 0.5 * (1 - x); r = q * q
        yn = (((((a[1] * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * r + a[6]) * q
        yd = ((((b[1] * r + b[2]) * r + b[3]) * r + b[4]) * r + b[5]) * r + 1.0
        y = yn / yd
    elseif x > 0.0 && x < 2.0
        q = x < 1 ? sqrt(-2 * _glog(0.5 * x)) : sqrt(-2 * _glog(0.5 * (2 - x)))
        yn = ((((c[1] * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) * q + c[6]
        yd = (((d[1] * q + d[2]) * q + d[3]) * q + d[4]) * q + 1.0
        y = yn / yd
        x < pbreak_lo && (y = -y)
    elseif x == 0.0
        return Inf
    elseif x == 2.0
        return -Inf
    else
        return NaN
    end
    u = (_gerf(y) - (1 - x)) * spi2 * _gexp(y * y)
    y -= u / (1 + y * u)
    y
end

# ---------------------------------------------------------------------------------------------- gammainc (gammainc.m, scalar)
function _o_gammainc_D(x::Float64, a::Float64, arr::Bool=false)
    athresh = 10
    x == 0 && return 0.0
    if x > 0 && a > athresh
        lnGa = _glog(2 * pi * a) / 2 + 1 / (12 * a) - 1 / (360 * _ocube(a, arr)) + 1 / (1260 * _opow(a, 5)) - 1 / (1680 * _opow(a, 7)) +
               1 / (1188 * _opow(a, 9)) - 691 / (87360 * _opow(a, 11)) + 1 / (156 * _opow(a, 13)) - 3617 / (122400 * _opow(a, 15)) +
               43867 / (244188 * _opow(a, 17)) - 174611 / (125400 * _opow(a, 19))
        lns = a >= x ? _glog1p((a - x) / x) : -_glog1p((x - a) / a)
        return _gexp((a - x) - a * lns - lnGa)
    end
    _gexp(a * _glog(x) - x - _glgamma(a + 1))
end

function _o_gammainc(x::Float64, a::Float64, tail::Symbol=:lower, arr::Bool=false)
    (x == Inf && a == Inf) && return NaN
    (x == 0 && a == 0) && return tail === :upper ? 0.0 : 1.0
    x == 0 && return tail === :lower ? 0.0 : 1.0
    x == Inf && return tail === :lower ? 1.0 : 0.0
    a == Inf && return tail === :lower ? 0.0 : 1.0
    a == 0 && return tail === :lower ? 1.0 : 0.0
    if a == 1
        tail === :lower && return abs(x) < 1 / 2 ? -_gexpm1(-x) : 1 - _gexp(-x)
        return _gexp(-x)
    end
    if a == trunc(a) && a > 1 && a <= 18 && x <= 36 && abs(x) >= 0.1
        y = t = 1.0
        i = 1
        while a > i
            t *= (x / i)
            y += t
            i += 1
        end
        return tail === :lower ? 1 - _gexp(-x) * y : y * _gexp(-x)
    end
    flag_a_small = abs(a) > 0 && abs(a) < 2 && x < 0
    flag_a_small && (a += 2)
    if (((x + 0.25 < a) || (x < 0)) && (x > -20)) || abs(x) < 1
        y = _o_gammainc_D(x, a, arr)
        term = y * x / (a + 1)
        n = 1
        while abs(term) > abs(y) * eps(1.0)
            n += 1
            y += term
            term *= x / (a + n)
        end
        tail === :upper && (y = 1 - y)
    else
        # __gammainc__: Lentz's continued fraction
        tiny = exp2(-100.0); ep = eps(1.0)
        y = tiny; Cj = y; Dj = 0.0; bj = x - a + 1; aj = a; Deltaj = 0.0; j = 1
        while abs((Deltaj - 1) / y) > ep && j < 200
            Cj = bj + aj / Cj
            Dj = 1 / (bj + aj * Dj)
            Deltaj = Cj * Dj
            y *= Deltaj
            bj += 2
            aj = j * (a - j)
            j += 1
        end
        y = tail === :lower ? 1 - y * _o_gammainc_D(x, a, arr) : y * _o_gammainc_D(x, a, arr)
    end
    if flag_a_small
        dd = _o_gammainc_D(x, a - 1) + _o_gammainc_D(x, a - 2)
        y = tail === :lower ? y + dd : y - dd
    end
    y
end

# ---------------------------------------------------------------------------------------------- gammaincinv (gammaincinv.m, scalar)
# `x.^2`, `x.^3` of an Octave array are products (xpow.cc), of a scalar the C library's pow (`arr`: inside a vector call)
_osq(x, arr::Bool) = arr ? x * x : _opow(x, 2)
_ocube(x, arr::Bool) = arr ? x * x * x : _opow(x, 3)

function _o_gammaincinv(y::Float64, a::Float64, tail::Symbol=:lower, arr::Bool=false)
    maxit = 20; tol = eps(1.0)
    if tail === :lower
        y == 0 && return 0.0
        y == 1 && return Inf
        a == 1 && return -_glog1p(-y)
        p = y; q = 1 - p
    else
        y == 0 && return Inf
        y == 1 && return 0.0
        a == 1 && return -_glog(y)
        q = y; p = 1 - q
    end
    function newton(F, JF, yy, x0)
        res = -F(yy, x0) / JF(x0)
        todo = abs(res) >= tol * abs(x0)
        x = x0; it = 0
        while todo && (it < maxit)
            it += 1
            x += res
            res = -F(yy, x) / JF(x)
            todo = abs(res) >= tol * abs(x)
        end
        x + res
    end
    if p < _opow(0.2 * (1 + a), a) / _ogamma(1 + a)
        r = _opow(p * _ogamma(1 + a), 1 / a)
        c2 = 1 / (a + 1)
        c3 = (3 * a + 5) / (2 * _osq(a + 1, arr) * (a + 2))
        c4 = (8 * _osq(a, arr) + 33 * a + 31) / (3 * _ocube(a + 1, arr) * (a + 2) * (a + 3))
        c5 = (125 * _opow(a, 4) + 1179 * _ocube(a, arr) + 3971 * _osq(a, arr) + 5661 * a + 2888) /
             (24 * _opow(1 + a, 4) * _osq(a + 2, arr) * (a + 3) * (a + 4))
        x0 = r + c2 * _osq(r, arr) + c3 * _ocube(r, arr) + c4 * _opow(r, 4) + c5 * _opow(r, 5)
        return newton((pp, x) -> pp - _o_gammainc(x, a, :lower, arr), x -> -_gexp(-_glgamma(a) - x + (a - 1) * _glog(x)), p, x0)
    end
    if (q < _gexp(-0.5 * a) / _ogamma(1 + a)) && a > 0 && a < 10
        x0 = (-_glog(q) - _glgamma(a))
        return newton((qq, x) -> qq - _o_gammainc(x, a, :upper, arr), x -> _gexp(-_glgamma(a) - x) * _opow(x, a - 1), q, x0)
    end
    if a > 0 && a < 1
        x0 = _opow(p * _ogamma(a + 1), 1 / a)
        return newton((pp, x) -> pp - _o_gammainc(x, a, :lower, arr), x -> -_gexp(-_glgamma(a) - x) * _opow(x, a - 1), p, x0)
    end
    d = 1 / (9 * a)
    t = 1 - d + sqrt(2) * _o_erfcinv(2 * q) * sqrt(d)
    x0 = a * _ocube(t, arr)
    newton((qq, x) -> qq - _o_gammainc(x, a, :upper, arr), x -> _gexp(-_glgamma(a) - x + (a - 1) * _glog(x)), q, x0)
end

# ---------------------------------------------------------------------------------------------- betainc (betainc.m, scalar)
function _o_betainc(x::Float64, a::Float64, b::Float64)
    x_trivial = x == 0 || x == 1
    a_one = a == 1; b_one = b == 1
    ((a_one && b_one) || x_trivial) && return x
    a_one && return -_gexpm1(_glog1p(-x) * b)
    b_one && return _opow(x, a)
    fflag = x > a / (a + b)
    if fflag
        x = 1 - x
        a, b = b, a
    end
    # __betainc__: the continued fraction
    tiny = exp2(-100.0); ep = eps(1.0)
    xj = x; y = tiny; Cj = y; Dj = 0.0; aj = a; bj = b; Deltaj = 0.0; alpha_j = 1.0
    beta_j = aj - (aj * (aj + bj)) / (aj + 1) * xj
    x2 = xj * xj
    j = 1
    while abs(Deltaj - 1) > ep && j < 200
        Dj = beta_j + alpha_j * Dj
        Dj == 0 && (Dj = tiny)
        Cj = beta_j + alpha_j / Cj
        Cj == 0 && (Cj = tiny)
        Dj = 1 / Dj
        Deltaj = Cj * Dj
        y *= Deltaj
        alpha_j = ((aj + j - 1) * (aj + bj + j - 1) * (bj - j) * j) / ((aj + 2 * j - 1) * (aj + 2 * j - 1)) * x2
        beta_j = aj + 2 * j + ((j * (bj - j)) / (aj + 2 * j - 1) - ((aj + j) * (aj + bj + j)) / (aj + 2 * j + 1)) * xj
        j += 1
    end
    f = y
    y_nt = a * _glog(x) + b * _glog1p(-x) + (_glgamma(a + b) - _glgamma(a) - _glgamma(b)) + _glog(f)
    y_nt = _gexp(y_nt)
    fflag ? 1 - y_nt : y_nt
end

# ---------------------------------------------------------------------------------------------- statistics 1.6.3
function _o_betapdf(x::Float64, a::Float64, b::Float64)
    (!(a > 0) || !(b > 0) || isnan(x)) && return NaN
    (x > 0 && x < 1 && (a != 1 || b != 1)) &&
        return _gexp((a - 1) * _glog(x) + (b - 1) * _glog(1 - x) + _glgamma(a + b) - _glgamma(a) - _glgamma(b))
    (x == 0 && a == 1 && b > 0 && b != 1) && return _gexp(_glgamma(a + b) - _glgamma(a) - _glgamma(b))
    (x == 1 && b == 1 && a > 0 && a != 1) && return _gexp(_glgamma(a + b) - _glgamma(a) - _glgamma(b))
    (x >= 0 && x <= 1 && a == 1 && b == 1) && return 1.0
    (x == 0 && a < 1) && return Inf
    (x == 1 && b < 1) && return Inf
    0.0
end
function _o_betacdf(x::Float64, a::Float64, b::Float64)
    okp = 0 < a < Inf && 0 < b < Inf
    okp || return NaN
    x < 0 && return 0.0
    x > 1 && return 1.0
    isnan(x) && return NaN
    _o_betainc(x, a, b)
end

"statistics 1.6.3 betainv (scalar)"
function _o_betainv(p::Float64, a::Float64, b::Float64)
    ((p < 0) || (p > 1) || !(a > 0) || !(b > 0) || isnan(p)) && return NaN
    (p == 1) && return 1.0
    (p > 0 && p < 1) || return 0.0
    y = a / (a + b) * 1.0
    myeps = eps(1.0)
    y < myeps && (y = sqrt(myeps) * 1.0)
    y > 1 - myeps && (y = 1 - sqrt(myeps) * 1.0)
    y_new = y
    loopcnt = 0
    while true
        y_old = y_new
        h = (_o_betacdf(y_old, a, b) - p) / _o_betapdf(y_old, a, b)
        y_new = y_old - h
        y_new <= myeps && (y_new = y_old / 10)
        y_new >= 1 - myeps && (y_new = 1 - (1 - y_old) / 10)
        h = y_old - y_new
        loopcnt += 1
        (abs(h) < sqrt(myeps) || loopcnt == 40) && break
    end
    y_new
end

"statistics 1.6.3 gaminv (scalar)"
function _o_gaminv(p::Float64, k::Float64, theta::Float64)
    ((p < 0) || (p > 1) || isnan(p) || !(k > 0) || !(k < Inf) || !(theta > 0) || !(theta < Inf)) && return NaN
    p == 1 && return Inf
    (p > 0 && p < 1) || return 0.0
    q = _o_gammaincinv(p, k)
    q * theta
end

"statistics 1.6.3 norminv (scalar)"
_o_norminv(p::Float64, mu::Float64, sigma::Float64) = (isfinite(mu) && sigma > 0 && sigma < Inf) ? mu + sigma * (-sqrt(2) * _o_erfcinv(2 * p)) : NaN

"statistics 1.6.3 wblinv (scalar): scale .* (- log (1 - p)) .^ (1 ./ shape)"
function _o_wblinv(p::Float64, scale::Float64, shape::Float64)
    (scale > 0 && scale < Inf && shape > 0 && shape < Inf && p >= 0 && p <= 1) || return NaN
    p == 0 && return 0.0
    p == 1 && return Inf
    scale * _opow(-_glog(1 - p), 1 / shape)
end

"""
`gaminv (p, k, theta)` of a vector `p` (scalar `k`, `theta`): gammaincinv.m works on one sub-vector per starting-value branch, whose squares
and cubes are products when it has more than one element.
"""
function _o_gaminv(p::AbstractVector{Float64}, k::Float64, theta::Float64)
    branch = map(p) do v
        (!(0 < v < 1) || k == 1) && return 0
        v < _opow(0.2 * (1 + k), k) / _ogamma(1 + k) && return 1
        (1 - v < _gexp(-0.5 * k) / _ogamma(1 + k)) && 0 < k < 10 && return 2
        0 < k < 1 ? 3 : 4
    end
    Float64[branch[i] > 0 && count(==(branch[i]), branch) > 1 ? _o_gammaincinv(p[i], k, :lower, true) * theta : _o_gaminv(p[i], k, theta)
            for i in eachindex(p)]
end

"`betainv (p, a, b)` of a vector `p`: Newton's iterations go on for every element until all of them have converged."
function _o_betainv(p::AbstractVector{Float64}, a::Float64, b::Float64)
    out = Float64[0 < v < 1 && a > 0 && b > 0 ? NaN : _o_betainv(v, a, b) for v in p]
    todo = [i for i in eachindex(p) if 0 < p[i] < 1 && a > 0 && b > 0]
    isempty(todo) && return out
    myeps = eps(1.0)
    y = a / (a + b) * 1.0
    y < myeps && (y = sqrt(myeps) * 1.0)
    y > 1 - myeps && (y = 1 - sqrt(myeps) * 1.0)
    now = fill(y, length(p))
    for _ in 1:40
        largest = 0.0
        for i in todo
            old = now[i]
            new = old - (_o_betacdf(old, a, b) - p[i]) / _o_betapdf(old, a, b)
            new <= myeps && (new = old / 10)
            new >= 1 - myeps && (new = 1 - (1 - old) / 10)
            now[i] = new
            largest = max(largest, abs(old - new))
        end
        largest < sqrt(myeps) && break
    end
    out[todo] = now[todo]
    out
end
