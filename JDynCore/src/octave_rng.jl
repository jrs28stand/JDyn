# Octave's random number generators (rand, randn) bit for bit, so that JDyn reproduces Dynare's random draws when
# Dynare runs under GNU Octave (set_dynare_seed / rand('state', s); randn('state', s)).
#
# Port of pydyn/octave_rng.py, which reproduces liboctave/numeric/randmtzig.cc and the state handling of oct-rand.cc
# (Copyright (C) 2006-2024 The Octave Project Developers, GPL-3.0-or-later; the Mersenne Twister MT19937 and its
# init_by_array seeding are by Makoto Matsumoto and Takuji Nishimura, 1997-2002, BSD-3-Clause; the ziggurat method is
# that of Marsaglia and Tsang, 2000, as implemented in Octave by David Bateman). Checked against Octave 8.4
# (test/ref_nonlinear/octave_rng.mat, written by r_octave_rng.m).
#
# Octave keeps one Mersenne Twister state per distribution: the uniform and the normal stream are two independent
# MT19937 generators that start from the same state, `init_by_array([seed])`.
#   uniforms: 53 bits, (a 2^26 + b) / 2^53 with a, b the top 27 and 26 bits of two MT outputs (never 0);
#   normals:  256-level ziggurat, 64-bit variant (54 random bits per try; tail and wedge tests draw uniforms from the
#             normal generator itself).
# Matrices are filled in column-major order, as MATLAB's randn(r, c).
#
# Where the generators are used: the particle filters (src/nonlinear_filters.jl), which Dynare reseeds with the
# 'default' seed (0) before every likelihood evaluation. `OctaveRNG` is also an `AbstractRNG` (rand -> the uniform
# stream, randn -> the normal stream) for code that wants Octave's numbers elsewhere.

const _MT_N = 624
const _MT_M = 397

"One MT19937 generator with Octave's conversions (one Octave distribution state)."
mutable struct OctaveMT
    mt::Vector{UInt32}
    pos::Int                 # index of the next word; 625 - pos is Octave's `left`
end

function _init_by_array(key::Vector{UInt32})
    mt = Vector{UInt32}(undef, _MT_N)
    mt[1] = 0x012bd6aa               # 19650218
    @inbounds for i in 2:_MT_N
        p = mt[i-1]
        mt[i] = UInt32((UInt64(1812433253) * (p ⊻ (p >> 30)) + (i - 1)) & 0xffffffff)
    end
    i, j = 2, 1
    klen = length(key)
    @inbounds for _ in 1:max(_MT_N, klen)
        p = mt[i-1]
        mt[i] = UInt32(((UInt64(mt[i]) ⊻ ((UInt64(p ⊻ (p >> 30)) * 1664525) & 0xffffffff)) + key[j] + (j - 1)) & 0xffffffff)
        i += 1; j += 1
        if i > _MT_N
            mt[1] = mt[_MT_N]; i = 2
        end
        j > klen && (j = 1)
    end
    @inbounds for _ in 1:(_MT_N - 1)
        p = mt[i-1]
        mt[i] = UInt32(((UInt64(mt[i]) ⊻ ((UInt64(p ⊻ (p >> 30)) * 1566083941) & 0xffffffff)) - (i - 1)) & 0xffffffff)
        i += 1
        if i > _MT_N
            mt[1] = mt[_MT_N]; i = 2
        end
    end
    mt[1] = 0x80000000
    mt
end

OctaveMT(word::Integer) = OctaveMT(_init_by_array(UInt32[UInt32(word & 0xffffffff)]), _MT_N + 1)

function _mt_twist!(mt::Vector{UInt32})
    @inbounds begin
        for k in 1:(_MT_N - _MT_M)
            y = (mt[k] & 0x80000000) | (mt[k+1] & 0x7fffffff)
            mt[k] = mt[k+_MT_M] ⊻ (y >> 1) ⊻ ((y & 0x1) * 0x9908b0df)
        end
        for k in (_MT_N - _MT_M + 1):(_MT_N - 1)
            y = (mt[k] & 0x80000000) | (mt[k+1] & 0x7fffffff)
            mt[k] = mt[k+_MT_M-_MT_N] ⊻ (y >> 1) ⊻ ((y & 0x1) * 0x9908b0df)
        end
        y = (mt[_MT_N] & 0x80000000) | (mt[1] & 0x7fffffff)
        mt[_MT_N] = mt[_MT_M] ⊻ (y >> 1) ⊻ ((y & 0x1) * 0x9908b0df)
    end
    nothing
end

@inline function _r32(g::OctaveMT)
    if g.pos > _MT_N
        _mt_twist!(g.mt)
        g.pos = 1
    end
    y = @inbounds g.mt[g.pos]
    g.pos += 1
    y ⊻= (y >> 11)
    y ⊻= (y << 7) & 0x9d2c5680
    y ⊻= (y << 15) & 0xefc60000
    y ⊻= (y >> 18)
    y
end

const _NMANTISSA = 9007199254740992.0           # 2^53

@inline function _u53(g::OctaveMT)
    while true
        a = _r32(g) >> 5
        b = _r32(g) >> 6
        (a == 0 && b == 0) || return (Float64(a) * 67108864.0 + Float64(b)) / _NMANTISSA
    end
end

# the C library's log and exp (Octave uses them; Julia's own differ in the last bit now and then)
@inline _clog(x::Float64) = ccall(:log, Float64, (Float64,), x)
@inline _cexp(x::Float64) = ccall(:exp, Float64, (Float64,), x)

# ziggurat tables of randmtzig.cc (normal distribution, 256 levels, 64-bit integers)
const _NOR_R = 3.6541528853610088
const _NOR_INV_R = 0.27366123732975828
const _NOR_AREA = 0.00492867323399

function _ziggurat_tables()
    ki = zeros(Int64, 256); wi = zeros(256); fi = zeros(256)
    x1 = _NOR_R
    wi[256] = x1 / _NMANTISSA
    fi[256] = _cexp(-0.5 * x1 * x1)
    ki[1] = trunc(Int64, x1 * fi[256] / _NOR_AREA * _NMANTISSA)
    wi[1] = _NOR_AREA / fi[256] / _NMANTISSA
    fi[1] = 1.0
    for i in 255:-1:2
        x = sqrt(-2.0 * _clog(_NOR_AREA / x1 + fi[i+1]))
        ki[i+1] = trunc(Int64, x / x1 * _NMANTISSA)
        wi[i] = x / _NMANTISSA
        fi[i] = _cexp(-0.5 * x * x)
        x1 = x
    end
    ki[2] = 0
    ki, wi, fi
end
const _ZKI, _ZWI, _ZFI = _ziggurat_tables()

@inline function _normal(g::OctaveMT)
    @inbounds while true
        lo = UInt64(_r32(g))
        hi = UInt64(_r32(g)) & 0x3fffff
        r = (hi << 32) | lo
        rabs = Int64(r >> 1)
        idx = Int(rabs & 0xff) + 1
        x = ((r & 1) == 1 ? -Float64(rabs) : Float64(rabs)) * _ZWI[idx]
        rabs < _ZKI[idx] && return x
        if idx == 1
            local xx, yy
            while true
                xx = -_NOR_INV_R * _clog(_u53(g))
                yy = -_clog(_u53(g))
                yy + yy > xx * xx && break
            end
            return (rabs & 0x100) != 0 ? -_NOR_R - xx : _NOR_R + xx
        end
        (_ZFI[idx-1] - _ZFI[idx]) * _u53(g) + _ZFI[idx] < _cexp(-0.5 * x * x) && return x
    end
end

"Octave's conversion of a seed value to a 32-bit word (`double2uint32`)."
function _double2uint32(d::Real)
    isfinite(d) || return UInt32(0)
    top = 4294967295.0
    d = rem(Float64(d), top)
    d < 0 && (d += top)
    UInt32(trunc(Int64, d))
end


# ---------------------------------------------------------------------------------------------------- Octave's old generators
# `rand('seed', s)` / `randn('seed', s)` switch Octave to RANLIB (L'Ecuyer's combined multiplicative generator `ignlgi`,
# uniforms `ranf`, normals `snorm` of Ahrens and Dieter, all in single precision) until a 'state' or 'twister' call.
# Tables of snorm as compiled into liboctave 8.4 (single precision).
const _SNORM_A = Float32[0.0f0, 0.03917609f0, 0.07841241f0, 0.1177699f0, 0.1573107f0, 0.1970991f0, 0.2372021f0, 0.2776904f0, 0.3186394f0, 0.3601299f0, 0.4022501f0, 0.4450965f0, 0.4887764f0, 0.5334097f0, 0.5791322f0, 0.626099f0, 0.6744898f0, 0.7245144f0, 0.7764218f0, 0.8305109f0, 0.8871466f0, 0.9467818f0, 1.00999f0, 1.077516f0, 1.150349f0, 1.229859f0, 1.318011f0, 1.417797f0, 1.534121f0, 1.67594f0, 1.862732f0, 2.153875f0]
const _SNORM_D = Float32[0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0.2636843f0, 0.2425085f0, 0.2255674f0, 0.2116342f0, 0.1999243f0, 0.1899108f0, 0.1812252f0, 0.1736014f0, 0.1668419f0, 0.1607967f0, 0.1553497f0, 0.1504094f0, 0.1459026f0, 0.14177f0, 0.1379632f0, 0.1344418f0, 0.1311722f0, 0.128126f0, 0.1252791f0, 0.1226109f0, 0.1201036f0, 0.1177417f0, 0.1155119f0, 0.1134023f0, 0.1114027f0, 0.1095039f0]
const _SNORM_T = Float32[7.673828f-4, 0.00230687f0, 0.003860618f0, 0.005438454f0, 0.007050699f0, 0.008708396f0, 0.01042357f0, 0.01220953f0, 0.01408125f0, 0.01605579f0, 0.0181529f0, 0.02039573f0, 0.02281177f0, 0.02543407f0, 0.02830296f0, 0.03146822f0, 0.03499233f0, 0.03895483f0, 0.04345878f0, 0.04864035f0, 0.05468334f0, 0.06184222f0, 0.07047983f0, 0.08113195f0, 0.09462444f0, 0.1123001f0, 0.136498f0, 0.1716886f0, 0.2276241f0, 0.330498f0, 0.5847031f0]
const _SNORM_H = Float32[0.03920617f0, 0.03932705f0, 0.03950999f0, 0.03975703f0, 0.04007093f0, 0.04045533f0, 0.04091481f0, 0.04145507f0, 0.04208311f0, 0.04280748f0, 0.04363863f0, 0.04458932f0, 0.04567523f0, 0.04691571f0, 0.04833487f0, 0.04996298f0, 0.05183859f0, 0.05401138f0, 0.05654656f0, 0.0595313f0, 0.06308489f0, 0.06737503f0, 0.07264544f0, 0.07926471f0, 0.08781922f0, 0.09930398f0, 0.1155599f0, 0.1404344f0, 0.1836142f0, 0.2790016f0, 0.7010474f0]

"Octave's `rand('seed', s)`: (cg1, cg2) from the two 32-bit words of the double `s` (oct-rand.cc do_seed, little endian)."
function _old_seed(s::Real)
    w = reinterpret(UInt64, Float64(s))
    force(i::Int32, lo, hi) = (i = i > 0 ? i : -i; i < lo ? Int64(lo) : i > hi ? Int64(i % hi) : Int64(i))
    i0 = force(reinterpret(Int32, UInt32(w & 0xffffffff)), 1, 2147483563)
    i1 = force(reinterpret(Int32, UInt32(w >> 32)), 1, 2147483399)
    Int64[i0, i1]
end

"RANLIB `ignlgi`: the next integer of the current generator (state `st` = [cg1, cg2])."
function _old_ignlgi!(st::Vector{Int64})
    s1, s2 = st[1], st[2]
    k = s1 ÷ 53668
    s1 = 40014 * (s1 - k * 53668) - k * 12211
    s1 < 0 && (s1 += 2147483563)
    k = s2 ÷ 52774
    s2 = 40692 * (s2 - k * 52774) - k * 3791
    s2 < 0 && (s2 += 2147483399)
    st[1], st[2] = s1, s2
    z = s1 - s2
    z < 1 && (z += 2147483562)
    z
end
"RANLIB `ranf`: a uniform in (0, 1) in single precision."
_old_ranf!(st::Vector{Int64}) = Float32(_old_ignlgi!(st)) * 4.656613057f-10

"RANLIB `snorm` (Ahrens-Dieter FL algorithm), single precision as in C (double-precision constants in `(w*0.5+aa)*w`)."
function _old_snorm!(st::Vector{Int64})
    a, d, t, h = _SNORM_A, _SNORM_D, _SNORM_T, _SNORM_H
    u = _old_ranf!(st)
    s = 0.0f0
    u > 0.5f0 && (s = 1.0f0)
    u += (u - s)
    u = Float32(32.0 * u)
    i = Int(trunc(u))
    i == 32 && (i = 31)
    local aa::Float32, w::Float32, tt::Float32, ustar::Float32
    if i != 0
        ustar = u - Float32(i)
        aa = a[i]                                  # a(i-1) of the C code, 1-based here: a[i]
        while true
            if ustar <= t[i]
                u = _old_ranf!(st)
                w = u * (a[i+1] - aa)
                tt = Float32((Float64(w) * 0.5 + Float64(aa)) * Float64(w))
                while true
                    if ustar > tt
                        y = aa + w
                        return s == 1.0f0 ? -y : y
                    end
                    u = _old_ranf!(st)
                    if ustar >= u
                        tt = u
                        ustar = _old_ranf!(st)
                        continue
                    end
                    ustar = _old_ranf!(st)
                    break
                end
                continue                            # back to S40 with the new ustar
            end
            w = (ustar - t[i]) * h[i]
            y = aa + w
            return s == 1.0f0 ? -y : y
        end
    end
    # tail
    i = 6
    aa = a[32]
    while true
        u += u
        u < 1.0f0 && (aa += d[i]; i += 1; continue)
        break
    end
    u -= 1.0f0
    while true
        w = u * d[i]
        tt = Float32((Float64(w) * 0.5 + Float64(aa)) * Float64(w))
        while true
            ustar = _old_ranf!(st)
            if ustar > tt
                y = aa + w
                return s == 1.0f0 ? -y : y
            end
            u = _old_ranf!(st)
            ustar >= u || break
            tt = u
        end
        u = _old_ranf!(st)
    end
end

"""
    OctaveRNG(seed=0)

Octave's `rand('state', seed); randn('state', seed)`: two independent Mersenne Twisters (uniform and normal streams).
`rand(r)`/`randn(r)` give one number; `rand(r, dims...)`, `rand!(r, A)`, `randn!(r, A)` fill column-major as MATLAB's
`rand(m, n)`/`randn(m, n)` (note that Julia's `rand(r, 3)` is a vector of 3, not Octave's 3x3). Any finite seed is
reduced to 32 bits as Octave does.
"""
mutable struct OctaveRNG <: AbstractRNG
    u::OctaveMT
    n::OctaveMT
    old::Vector{Int64}                 # RANLIB state [cg1, cg2] after rand('seed', s) / randn('seed', s); empty: the Mersenne Twisters are in use
end
OctaveRNG(u::OctaveMT, n::OctaveMT) = OctaveRNG(u, n, Int64[])
function OctaveRNG(seed::Real=0)
    w = _double2uint32(seed)
    OctaveRNG(OctaveMT(w), OctaveMT(w))
end

"Re-seed as `rand('state', seed); randn('state', seed)`."
function octave_seed!(r::OctaveRNG, seed::Real=0)
    w = _double2uint32(seed)
    r.u = OctaveMT(w); r.n = OctaveMT(w)
    r
end

Base.copy(r::OctaveRNG) = OctaveRNG(OctaveMT(copy(r.u.mt), r.u.pos), OctaveMT(copy(r.n.mt), r.n.pos), copy(r.old))

"The 625-element state vector Octave returns for `rand('state')` (uniform stream) or `randn('state')` (normal stream)."
function octave_state(g::OctaveMT)
    s = Vector{Float64}(undef, _MT_N + 1)
    # `left` is 1 for a generator that has used all its words (pos 625), as after seeding
    @inbounds for i in 1:_MT_N
        s[i] = Float64(g.mt[i])
    end
    s[end] = Float64(_MT_N + 2 - g.pos)
    s
end

"Set a generator to a 625-element Octave state vector. Only states with `left` < 624 are exact for later draws of the twist."
function octave_set_state!(g::OctaveMT, s::AbstractVector)
    length(s) == _MT_N + 1 && 0 < s[end] <= _MT_N || throw(ArgumentError("an Octave generator state has 625 elements, the last in 1..624"))
    g.mt .= UInt32.(s[1:_MT_N])
    g.pos = _MT_N + 2 - Int(s[end])
    g
end

Random.rand(r::OctaveRNG, ::Type{Float64}) = isempty(r.old) ? _u53(r.u) : Float64(_old_ranf!(r.old))
Random.rand(r::OctaveRNG, ::Random.SamplerTrivial{Random.CloseOpen01{Float64}}) = isempty(r.old) ? _u53(r.u) : Float64(_old_ranf!(r.old))
# the exponential numbers Distributions.jl's Weibull and Exponential samplers ask for
Random.randexp(r::OctaveRNG) = -log1p(-rand(r))
Random.randexp(r::OctaveRNG, ::Type{Float64}) = -log1p(-rand(r))
Random.randn(r::OctaveRNG) = isempty(r.old) ? _normal(r.n) : Float64(_old_snorm!(r.old))
Random.randn(r::OctaveRNG, ::Type{Float64}) = isempty(r.old) ? _normal(r.n) : Float64(_old_snorm!(r.old))

function Random.rand!(r::OctaveRNG, A::AbstractArray{Float64}, ::Random.SamplerTrivial{Random.CloseOpen01{Float64}})
    if !isempty(r.old)
        for i in eachindex(A); A[i] = Float64(_old_ranf!(r.old)); end
        return A
    end
    g = r.u
    @inbounds for i in eachindex(A)
        A[i] = _u53(g)
    end
    A
end
Random.rand!(r::OctaveRNG, A::AbstractArray{Float64}) = Random.rand!(r, A, Random.SamplerTrivial(Random.CloseOpen01{Float64}()))
function Random.randn!(r::OctaveRNG, A::AbstractArray{Float64})
    if !isempty(r.old)
        for i in eachindex(A); A[i] = Float64(_old_snorm!(r.old)); end
        return A
    end
    g = r.n
    @inbounds for i in eachindex(A)
        A[i] = _normal(g)
    end
    A
end
Random.rand(r::OctaveRNG, d1::Integer, dims::Integer...) = Random.rand!(r, Array{Float64}(undef, d1, dims...))
Random.randn(r::OctaveRNG, d1::Integer, dims::Integer...) = Random.randn!(r, Array{Float64}(undef, d1, dims...))

"""
    randperm(r::OctaveRNG, n[, m])

Octave's `randperm(n, m)`: `m` uniforms of the uniform stream and a Knuth shuffle (1-based result).
"""
function Random.randperm(r::OctaveRNG, n::Integer, m::Integer=n)
    iv = collect(1:n)
    for i in 1:m
        k = i + floor(Int, _u53(r.u) * (n - i + 1))
        iv[i], iv[k] = iv[k], iv[i]
    end
    iv[1:m]
end

# ---------------------------------------------------------------------------------------------------- streams
# The particle filters ask a stream for column-major matrices of normals and uniforms (MATLAB's randn(r, c)).
abstract type ParticleStream end

"Octave's generators (see `OctaveRNG`); with seed 0 a filter reproduces Dynare run under Octave."
struct OctaveStream <: ParticleStream
    rng::OctaveRNG
end
OctaveStream(seed::Real=0) = OctaveStream(OctaveRNG(seed))

"Julia's generators: one Xoshiro for normals and one for uniforms."
struct JuliaStream <: ParticleStream
    n::Random.Xoshiro
    u::Random.Xoshiro
end
JuliaStream(seed::Integer=0) = JuliaStream(Random.Xoshiro(seed), Random.Xoshiro(seed + 0x5bd1e995))

"Replays recorded normals and uniforms (in order; errors when they run out)."
mutable struct ReplayStream <: ParticleStream
    normals::Vector{Float64}
    uniforms::Vector{Float64}
    i_n::Int
    i_u::Int
end
ReplayStream(; normals=Float64[], uniforms=Float64[]) = ReplayStream(Float64.(vec(normals)), Float64.(vec(uniforms)), 0, 0)

stream_randn!(s::OctaveStream, A::AbstractArray{Float64}) = Random.randn!(s.rng, A)
stream_rand!(s::OctaveStream, A::AbstractArray{Float64}) = Random.rand!(s.rng, A)
stream_randn!(s::JuliaStream, A::AbstractArray{Float64}) = Random.randn!(s.n, A)
stream_rand!(s::JuliaStream, A::AbstractArray{Float64}) = Random.rand!(s.u, A)
function stream_randn!(s::ReplayStream, A::AbstractArray{Float64})
    k = length(A)
    s.i_n + k <= length(s.normals) || throw(ErrorException("ReplayStream: not enough recorded normal numbers"))
    copyto!(A, 1, s.normals, s.i_n + 1, k); s.i_n += k
    A
end
function stream_rand!(s::ReplayStream, A::AbstractArray{Float64})
    k = length(A)
    s.i_u + k <= length(s.uniforms) || throw(ErrorException("ReplayStream: not enough recorded uniform numbers"))
    copyto!(A, 1, s.uniforms, s.i_u + 1, k); s.i_u += k
    A
end
stream_randn(s::ParticleStream, r::Integer, c::Integer=1) = stream_randn!(s, Matrix{Float64}(undef, r, c))
stream_rand(s::ParticleStream, r::Integer, c::Integer=1) = stream_rand!(s, Matrix{Float64}(undef, r, c))
stream_rand1(s::ParticleStream) = stream_rand!(s, Vector{Float64}(undef, 1))[1]

# ---------------------------------------------------------------------------------------------------- per-model kind
const _RNG_KIND = WeakKeyDict{Any,Symbol}()
const RNG_KINDS = (:julia, :octave)

"""
    set_rng_kind!(m::Model, kind)      kind = :julia (default) or :octave
    rng_kind(m::Model)

Which generator the particle filters of `m` draw from (Dynare reseeds them with its 'default' seed, 0, at every likelihood
evaluation, so the likelihood is a deterministic function of the parameters). `:octave` gives Octave's own numbers, so
the likelihood equals Dynare's under Octave (up to rounding); `:julia` uses Xoshiro256++ streams seeded the same way. The
`rng=` keyword of `Estimation`/`estimate` overrides it.
"""
function set_rng_kind!(m, kind::Symbol)
    kind in RNG_KINDS || throw(ArgumentError("unknown random generator kind $kind (use :julia or :octave)"))
    _RNG_KIND[m] = kind
    m
end
rng_kind(m) = get(_RNG_KIND, m, :julia)

"A fresh filter stream of the given kind and seed (Dynare's filters seed with 0)."
function make_stream(kind, seed::Real=0)
    kind isa ParticleStream && return kind
    kind isa Function && return kind()
    kind == :octave && return OctaveStream(seed)
    kind == :julia && return JuliaStream(Int(seed))
    throw(ArgumentError("unknown random stream $(repr(kind)): use :octave, :julia, a ParticleStream or a function returning one"))
end

# Random.seed! of an Octave pair (the interpreter's `_oct_mt`, src/matlab/rng.jl): both states from `seed` (rand('state', seed); randn('state', seed))
function Random.seed!(r::OctaveRNG, seed::Integer)
    r.u = _oct_mt(Float64(seed)); r.n = _oct_mt(Float64(seed))
    r
end
Random.seed!(r::OctaveRNG) = Random.seed!(r, 0)
