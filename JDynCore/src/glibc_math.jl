# glibc's elementary functions (what Octave 8.4 calls: std::sin, std::asin, ..., std::erf, std::tgamma, std::lgamma, std::cbrt, ...), looked up once
# in libm.so.6 and called through cached function pointers. Julia's own sin/cos/tan, inverse and hyperbolic functions, expm1, log1p, cbrt, erf
# and erfc, gamma and loggamma differ from glibc in the last bits for some arguments (1-4 ulp for the special functions); a model whose
# residuals or a MATLAB file that calls them would otherwise follow another path from Octave's. Where libm cannot be loaded (not Linux) Julia's
# functions are used and a warning is printed once per run.
# exp, log, log10, log2 and pow are in src/octave_arith.jl (same library).

const _GLIBC_NAMES = (:sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh, :acosh, :atanh, :expm1, :log1p, :cbrt,
                      :erf, :erfc, :tgamma, :lgamma, :atan2, :hypot)
const _GLP = Ref{NTuple{length(_GLIBC_NAMES),Ptr{Cvoid}}}(ntuple(_ -> C_NULL, length(_GLIBC_NAMES)))
const _GLIBC_WARNED = Ref(false)
const _GLIBC_TRIED = Ref(false)

function _init_glibc!()
    _GLIBC_WARNED[] = false
    _GLIBC_TRIED[] = true
    _GLP[] = try
        h = Libdl.dlopen("libm.so.6")
        ntuple(i -> Libdl.dlsym(h, _GLIBC_NAMES[i]), length(_GLIBC_NAMES))
    catch
        ntuple(_ -> C_NULL, length(_GLIBC_NAMES))
    end
    nothing
end

# true when the pointers are there (looked up now if __init__ did not run, as under Revise)
function _glibc_missing()
    if !_GLIBC_TRIED[]
        _init_glibc!()
        _GLP[][1] == C_NULL || return true
    end
    if !_GLIBC_WARNED[]
        _GLIBC_WARNED[] = true
        @warn "JDyn: the C library's libm.so.6 cannot be loaded on this system; the elementary functions (sin, cos, tan, asin, ..., erf, erfc, gamma, gammaln, cbrt, expm1, log1p) are Julia's, which can differ from Octave's (glibc) in the last bits"
    end
    false
end

# one-argument functions: _g<name>(x::Float64) calls glibc, or Julia's function where libm is missing
const _GLIBC_FALLBACK = Dict{Symbol,Function}(:sin => Base.sin, :cos => Base.cos, :tan => Base.tan, :asin => Base.asin, :acos => Base.acos,
    :atan => Base.atan, :sinh => Base.sinh, :cosh => Base.cosh, :tanh => Base.tanh, :asinh => Base.asinh, :acosh => Base.acosh,
    :atanh => Base.atanh, :expm1 => Base.expm1, :log1p => Base.log1p, :cbrt => Base.cbrt, :erf => SpecialFunctions.erf,
    :erfc => SpecialFunctions.erfc, :tgamma => SpecialFunctions.gamma, :lgamma => SpecialFunctions.loggamma)
for (i, nm) in enumerate(_GLIBC_NAMES)
    nm in (:atan2, :hypot) && continue
    fn = Symbol("_g", nm)
    @eval function $fn(x::Float64)
        p = _GLP[][$i]
        if p == C_NULL
            _glibc_missing() || return _GLIBC_FALLBACK[$(QuoteNode(nm))](x)::Float64      # typed: else every caller boxes its numbers
            p = _GLP[][$i]
        end
        ccall(p, Float64, (Float64,), x)
    end
end
function _gatan2(y::Float64, x::Float64)
    p = _GLP[][findfirst(==(:atan2), _GLIBC_NAMES)]
    if p == C_NULL
        _glibc_missing() || return Base.atan(y, x)
        p = _GLP[][findfirst(==(:atan2), _GLIBC_NAMES)]
    end
    ccall(p, Float64, (Float64, Float64), y, x)
end
function _ghypot(x::Float64, y::Float64)
    p = _GLP[][findfirst(==(:hypot), _GLIBC_NAMES)]
    if p == C_NULL
        _glibc_missing() || return Base.hypot(x, y)
        p = _GLP[][findfirst(==(:hypot), _GLIBC_NAMES)]
    end
    ccall(p, Float64, (Float64, Float64), x, y)
end

# The functions as MATLAB code sees them: glibc's value on the real domain; where the result would be complex Julia's DomainError is kept
# (the callers turn it into MATLAB's handling of a complex result); generic arguments (dual numbers, ...) get Julia's function.
# sin/cos/tan of an infinity are NaN, as in C (Julia throws).
_msin(x::Float64) = _gsin(x);   _msin(x) = Base.sin(x)
_mcos(x::Float64) = _gcos(x);   _mcos(x) = Base.cos(x)
_mtan(x::Float64) = _gtan(x);   _mtan(x) = Base.tan(x)
_masin(x::Float64) = abs(x) > 1 ? Base.asin(x) : _gasin(x);   _masin(x) = Base.asin(x)
_macos(x::Float64) = abs(x) > 1 ? Base.acos(x) : _gacos(x);   _macos(x) = Base.acos(x)
_matan(x::Float64) = _gatan(x);   _matan(x) = Base.atan(x)
_msinh(x::Float64) = _gsinh(x);   _msinh(x) = Base.sinh(x)
_mcosh(x::Float64) = _gcosh(x);   _mcosh(x) = Base.cosh(x)
_mtanh(x::Float64) = _gtanh(x);   _mtanh(x) = Base.tanh(x)
_masinh(x::Float64) = _gasinh(x); _masinh(x) = Base.asinh(x)
_macosh(x::Float64) = x < 1 ? Base.acosh(x) : _gacosh(x);     _macosh(x) = Base.acosh(x)
_matanh(x::Float64) = abs(x) > 1 ? Base.atanh(x) : _gatanh(x); _matanh(x) = Base.atanh(x)
_mexpm1(x::Float64) = _gexpm1(x); _mexpm1(x) = Base.expm1(x)
_mlog1p(x::Float64) = x < -1 ? Base.log1p(x) : _glog1p(x);     _mlog1p(x) = Base.log1p(x)
_mcbrt(x::Float64) = _gcbrt(x);   _mcbrt(x) = Base.cbrt(x)
_merf(x::Float64) = _gerf(x);     _merf(x) = SpecialFunctions.erf(x)
_merfc(x::Float64) = _gerfc(x);   _merfc(x) = SpecialFunctions.erfc(x)
