# Octave 8.4's elementary arithmetic on this system, for code whose path depends on the last bits of its iterates (optimisers,
# samplers): Octave links the netlib reference BLAS/LAPACK 3.12 (sequential sums, no fused multiply-add) and calls glibc's libm for
# exp/log/pow (Julia's own versions differ in the last bit for some arguments). Octave's `x^y` of scalars is std::pow, also for
# y = 2 (it differs from x*x in about 1 case in 1000). Octave's norm(v) of a vector is liboctave's norm_accumulator_2 (a running
# scale and sum of squares), not BLAS dnrm2 and not Julia's norm. Every routine here is a plain loop in the reference order, so it
# costs nothing measurable for the small vectors and matrices of an optimiser's own bookkeeping; they are used unconditionally there.
# (Kalman filter pieces: src/octave_la.jl; reference dsyev: src/lapack_reference.jl.)

# glibc's exp, log, pow, log10 and log2 (what Octave calls; Julia's own versions can differ in the last bit), called through typed
# function pointers looked up once (`_init_libm!`, from `__init__`); Julia's functions where libm.so.6 cannot be loaded.
const _LIBM_EXP = Ref{Ptr{Cvoid}}(C_NULL)
const _LIBM_LOG = Ref{Ptr{Cvoid}}(C_NULL)
const _LIBM_POW = Ref{Ptr{Cvoid}}(C_NULL)
const _LIBM_LOG10 = Ref{Ptr{Cvoid}}(C_NULL)
const _LIBM_LOG2 = Ref{Ptr{Cvoid}}(C_NULL)
const _LIBM_TRIED = Ref{Bool}(false)
function _init_libm!()
    _LIBM_TRIED[] = true
    try
        h = Libdl.dlopen("libm.so.6")
        _LIBM_EXP[] = Libdl.dlsym(h, :exp); _LIBM_LOG[] = Libdl.dlsym(h, :log); _LIBM_POW[] = Libdl.dlsym(h, :pow)
        _LIBM_LOG10[] = Libdl.dlsym(h, :log10); _LIBM_LOG2[] = Libdl.dlsym(h, :log2)
    catch
        _LIBM_EXP[] = _LIBM_LOG[] = _LIBM_POW[] = _LIBM_LOG10[] = _LIBM_LOG2[] = C_NULL
    end
    nothing
end
# the pointer, looked up now if __init__ did not run (as under Revise); C_NULL where libm.so.6 cannot be loaded (Julia's function is used then).
# The functions are not inlined: every exp/log/pow of the generated model code calls them, and inlined ccalls made the large derivative
# functions slower to compile (FV2011: +0.2-0.3 s per load) for no measurable gain at run time.
@noinline _libm_ptr(r::Base.RefValue{Ptr{Cvoid}}) = (_LIBM_TRIED[] || _init_libm!(); r[])
@noinline _clibm1_slow(r::Base.RefValue{Ptr{Cvoid}}, f, x::Float64) = (p = _libm_ptr(r); p == C_NULL ? f(x) : ccall(p, Float64, (Float64,), x))
@noinline _cpow_slow(x::Float64, y::Float64) = (p = _libm_ptr(_LIBM_POW); p == C_NULL ? x^y : ccall(p, Float64, (Float64, Float64), x, y))
@noinline _gexp(x::Float64) = (p = _LIBM_EXP[]; p == C_NULL ? _clibm1_slow(_LIBM_EXP, exp, x) : ccall(p, Float64, (Float64,), x))
@noinline _glog(x::Float64) = (p = _LIBM_LOG[]; p == C_NULL ? _clibm1_slow(_LIBM_LOG, log, x) : ccall(p, Float64, (Float64,), x))
@noinline _gpow(x::Float64, y::Float64) = (p = _LIBM_POW[]; p == C_NULL ? _cpow_slow(x, y) : ccall(p, Float64, (Float64, Float64), x, y))
@noinline _glog10(x::Float64) = (p = _LIBM_LOG10[]; p == C_NULL ? _clibm1_slow(_LIBM_LOG10, log10, x) : ccall(p, Float64, (Float64,), x))
@noinline _glog2(x::Float64) = (p = _LIBM_LOG2[]; p == C_NULL ? _clibm1_slow(_LIBM_LOG2, log2, x) : ccall(p, Float64, (Float64,), x))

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
            r = scl / t               # liboctave's pow2(x) is x*x, not pow(x, 2) (oct-norm.cc)
            sm *= r * r
            sm += 1
            scl = t
        elseif t != 0
            r = t / scl
            sm += r * r
        end
    end
    scl * sqrt(sm)
end
# Octave's `norm(x)` for what the Dynare code passes: a vector (liboctave's accumulator, which differs from Julia's norm in the last bit
# for ~40 % of random vectors), a scalar; anything else (a matrix: Octave's SVD norm) is left to LinearAlgebra.
_vnorm(x::AbstractVector{Float64}) = _onorm(x)
_vnorm(x::Number) = abs(x)
_vnorm(x) = norm(x)


# Octave's A * x (reference dgemv 'N'); A' * x is _gemv_t; x' * y is _odot
_ogemv(A::AbstractMatrix{Float64}, x::AbstractVector{Float64}) = _gemv(A, x)

# Octave's scalar x^y, exp(x) and log(x) of a real argument as the model's generated .m files compute them (glibc pow/exp/log; Octave's
# `x^2` is pow too). Where Octave's result would be complex (a negative base with a fractional exponent, the log of a negative number)
# Julia's DomainError is kept: the callers turn it into Dynare's handling of a complex result.
_mpow(x::Float64, y::Float64) = (x < 0 && !isinteger(y)) ? Base.:^(x, y) : _gpow(x, y)
_mexp(x::Float64) = _gexp(x)
_mlog(x::Float64) = x < 0 ? Base.log(x) : _glog(x)
_mlog10(x::Float64) = x < 0 ? Base.log10(x) : _glog10(x)
_mlog2(x::Float64) = x < 0 ? Base.log2(x) : _glog2(x)
_opow2(x::Float64) = _gpow(x, 2.0)          # Octave's x^2 of a scalar
_opow2(x) = x^2
"Octave's statistics-package stdnormal_pdf: (2*pi)^(-1/2) * exp(-z^2/2) in glibc's pow and exp."
_std_normpdf(z::Float64) = _mpow(2 * Float64(pi), -0.5) * _mexp(-(_mpow(z, 2.0)) / 2)
_std_normpdf(z) = (2 * Float64(pi))^(-0.5) * exp(-(z^2) / 2)
# generic fallbacks (dual numbers, integers): Julia's functions
_mpow(x, y) = x^y
_mexp(x) = exp(x)
_mlog(x) = log(x)
_mlog(x::Integer) = _mlog(Float64(x))
_mexp(x::Integer) = _mexp(Float64(x))

"Octave 8's linspace(x1, x2, n) of scalars: built symmetrically from both ends (x1 + i*delta, x2 - i*delta), middle (x1+x2)/2."
function _olinspace(x1::Float64, x2::Float64, n::Int)
    r = zeros(n)
    n == 1 && return [x2]
    r[1] = x1; r[n] = x2
    delta = (x2 - x1) / (n - 1)
    isnan_delta = isinf(delta)
    isnan_delta && (delta = NaN)
    n2 = n ÷ 2
    for i in 1:n2-1
        r[i+1] = x1 + i * delta
        r[n-i] = x2 - i * delta
    end
    if n % 2 == 1
        r[n2+1] = x1 == -x2 ? 0.0 : (!isnan_delta ? (x1 + x2) / 2 : r[n2+1])
    end
    r
end

"Octave's [m, i] = min(v): NaN entries ignored (NaN, 1 when all are NaN)."
function _onanmin(v::AbstractVector)
    m = NaN; im = 1
    for (k, x) in enumerate(v)
        isnan(x) && continue
        if isnan(m) || x < m
            m = x; im = k
        end
    end
    m, im
end
