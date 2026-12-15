# Methods audit probe (no JDyn loaded): Julia's elementary functions against glibc's libm, which Octave calls.
# Run: julia --project=<an environment with SpecialFunctions, e.g. a copy of a JDyn Manifest> tools/methods_audit/probe_libm.jl
# (a few seconds; loads SpecialFunctions only, not JDyn)
# Counts, over a fixed set of arguments, how many results differ from glibc's (and by at most how many ulps).
using SpecialFunctions, Random

using Libdl
const LIBM = "libm.so.6"
const _H = Libdl.dlopen(LIBM)
g1(name) = (p = Libdl.dlsym(_H, name); x -> ccall(p, Float64, (Float64,), x))
const _POW = Libdl.dlsym(_H, :pow)
gpow(x, y) = ccall(_POW, Float64, (Float64, Float64), x, y)

ulps(a, b) = (isnan(a) && isnan(b)) || a == b ? 0 : (isfinite(a) && isfinite(b) ? abs(reinterpret(Int64, a) - reinterpret(Int64, b)) : typemax(Int))

function compare(label, fj, fg, xs)
    nd = 0; mx = 0
    for x in xs
        a, b = fj(x), fg(x)
        u = ulps(a, b)
        u > 0 && (nd += 1; mx = max(mx, u))
    end
    println(rpad(label, 34), lpad(nd, 6), " of ", length(xs), " differ; max ", mx, " ulp")
end

rng = MersenneTwister(20261215)
wide = vcat(randn(rng, 20000) .* 3, rand(rng, 20000) .* 40 .- 20)
unit = rand(rng, 40000) .* 2 .- 1
pos = vcat(rand(rng, 20000) .* 10, exp.(randn(rng, 20000) .* 3))
gam = vcat(rand(rng, 20000) .* 20 .+ 0.01, rand(rng, 20000) .* 170 .+ 0.01)

println("Julia ", VERSION, " vs glibc (", LIBM, ")")
compare("exp", exp, g1(:exp), wide)
compare("log", log, g1(:log), pos)
compare("log10", log10, g1(:log10), pos)
compare("log2", log2, g1(:log2), pos)
compare("sin", sin, g1(:sin), wide)
compare("cos", cos, g1(:cos), wide)
compare("tan", tan, g1(:tan), wide)
compare("asin", asin, g1(:asin), unit)
compare("acos", acos, g1(:acos), unit)
compare("atan", atan, g1(:atan), wide)
compare("sinh", sinh, g1(:sinh), wide)
compare("cosh", cosh, g1(:cosh), wide)
compare("tanh", tanh, g1(:tanh), wide)
compare("asinh", asinh, g1(:asinh), wide)
compare("acosh", acosh, g1(:acosh), pos .+ 1)
compare("atanh", atanh, g1(:atanh), unit .* 0.999)
compare("expm1", expm1, g1(:expm1), wide)
compare("log1p", log1p, g1(:log1p), pos)
compare("cbrt", cbrt, g1(:cbrt), wide)
compare("sqrt", sqrt, g1(:sqrt), pos)
compare("x^y (Julia ^) vs pow", x -> x^0.33, x -> gpow(x, 0.33), pos)
compare("x^2 (x*x) vs pow(x,2)", x -> x * x, x -> gpow(x, 2.0), wide)
compare("x^y, y=-1.5", x -> x^-1.5, x -> gpow(x, -1.5), pos)
compare("SpecialFunctions.erf", erf, g1(:erf), wide)
compare("SpecialFunctions.erfc", erfc, g1(:erfc), wide)
compare("SpecialFunctions.gamma vs tgamma", gamma, g1(:tgamma), gam)
compare("SpecialFunctions.loggamma vs lgamma", loggamma, g1(:lgamma), gam)
compare("normcdf: 0.5*erfc(-x/sqrt2) (both glibc erfc vs SF)", x -> 0.5 * erfc(-x / sqrt(2.0)), x -> 0.5 * g1(:erfc)(-x / sqrt(2.0)), wide)
# Octave's normpdf: exp(-0.5*z.^2) / (sqrt(2*pi)*sigma) with z.^2 = pow(z,2) and glibc exp; JDyn's compiled normpdf: exp(-0.5*x*x)/sqrt(2pi)
compare("normpdf JDyn form vs Octave form", x -> g1(:exp)(-0.5 * x * x) / sqrt(2pi), x -> g1(:exp)(-0.5 * gpow(x, 2.0)) / (sqrt(2pi) * 1.0), wide)
# nthroot: JDyn sign(x)*abs(x)^(1/n) (Julia ^) vs Octave 8.4 nthroot.m (n == 3: cbrt; odd n: pow then one Newton correction
# y = ((n-1)*y + x./(y.^(n-1)))/n)
function oct_nthroot(x, n)
    n == 3 && return g1(:cbrt)(x)
    y = gpow(abs(x), 1 / n) * sign(x)
    y == 0 && return y
    z = ((n - 1) * y + x / gpow(y, n - 1)) / n
    isfinite(z) ? z : x
end
compare("nthroot(x,3): JDyn vs Octave (cbrt)", x -> sign(x) * abs(x)^(1.0 / 3), x -> oct_nthroot(x, 3), wide)
compare("nthroot(x,5): JDyn vs Octave", x -> sign(x) * abs(x)^(1.0 / 5), x -> oct_nthroot(x, 5), wide)
