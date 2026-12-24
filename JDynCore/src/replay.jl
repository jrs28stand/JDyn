# Record-and-replay of Octave's unseeded generators (randg, rande), for tests and acceptance runs (test mode only).
#
# Dynare's set_dynare_seed seeds Octave's rand and randn but not randg (gamma, and through gamrnd and betarnd the gamma, beta and
# inverse gamma priors) or rande (wblrnd, the Weibull prior): a Dynare run that draws from them cannot be repeated. The way to compare
# JDyn with such a run is to record the numbers Octave's generators returned (tools/replay_octave of pydyn: shadowing randg.m / rande.m
# writing one JSON line per call to $PYDYN_REPLAY_RECORD) and make JDyn use them. The switch is explicit and never on by default:
# `replay_using(f, path)`, `replay_activate(path)` / `replay_deactivate()` or the environment variable JDYN_REPLAY_FILE (read when a
# generator is first called). While a recording is active the calls return the recorded values in call order; a call whose function,
# arguments (values and shapes) or number differs from the recording, or that comes after the last recorded call, throws ReplayError.
using JSON

struct ReplayError <: Exception
    msg::String
end
Base.showerror(io::IO, e::ReplayError) = print(io, "ReplayError: ", e.msg)

mutable struct ReplayRecording
    path::String
    calls::Vector{NamedTuple{(:fn, :args, :out),Tuple{String,Vector{Any},Matrix{Float64}}}}
    pos::Int
end

_rp_num(x) = x isa AbstractString ? (x == "NaN" ? NaN : x == "Inf" ? Inf : x == "-Inf" ? -Inf : parse(Float64, x)) : Float64(x)
function _rp_array(d)
    sh = Tuple(Int.(d["shape"]))
    data = Float64[_rp_num(v) for v in d["data"]]
    isempty(data) ? zeros(sh...) : reshape(data, sh)          # column-major, as Octave
end

function ReplayRecording(path::AbstractString)
    calls = NamedTuple{(:fn, :args, :out),Tuple{String,Vector{Any},Matrix{Float64}}}[]
    for line in eachline(path)
        isempty(strip(line)) && continue
        c = JSON.parse(line)
        push!(calls, (fn=String(c["fn"]), args=Any[a isa AbstractString ? String(a) : _rp_array(a) for a in c["args"]], out=_rp_array(c["out"])))
    end
    ReplayRecording(String(path), calls, 0)
end

function replay_next!(r::ReplayRecording, fn::String, args::Vector{Any})
    loc = "$(basename(r.path)), call $(r.pos + 1) of $(length(r.calls))"
    r.pos >= length(r.calls) && throw(ReplayError("$fn: the recording is exhausted ($loc): JDyn makes more calls than Octave did"))
    c = r.calls[r.pos+1]
    c.fn == fn || throw(ReplayError("$fn: the recording has a call to $(c.fn) here ($loc)"))
    length(args) == length(c.args) || throw(ReplayError("$fn: $(length(args)) arguments, the recording has $(length(c.args)) ($loc)"))
    for (i, (a, b)) in enumerate(zip(args, c.args))
        if a isa AbstractString || b isa AbstractString
            a == b || throw(ReplayError("$fn: argument $i is $(repr(a)), the recording has $(repr(b)) ($loc)"))
            continue
        end
        av = vec(Float64.(a)); bv = vec(b)
        length(av) == length(bv) || throw(ReplayError("$fn: argument $i has $(length(av)) elements, the recording has $(length(bv)) ($loc)"))
        all(k -> (isnan(av[k]) && isnan(bv[k])) || isapprox(av[k], bv[k]; rtol=1e-12, atol=0), eachindex(av)) ||
            throw(ReplayError("$fn: argument $i is $(av[1:min(4, end)])..., the recording has $(bv[1:min(4, end)])... ($loc)"))
    end
    r.pos += 1
    c.out
end
replay_finished(r::ReplayRecording) = r.pos == length(r.calls)

const _REPLAY = Ref{Union{Nothing,ReplayRecording}}(nothing)
const _REPLAY_ENV_CHECKED = Ref(false)
const _REPLAY_RNG = Ref{Random.AbstractRNG}(Random.Xoshiro(0))

replay_activate(path) = (_REPLAY[] = ReplayRecording(path))
replay_deactivate() = (_REPLAY[] = nothing; _REPLAY_ENV_CHECKED[] = true; nothing)
replay_seed!(s::Integer) = (_REPLAY_RNG[] = Random.Xoshiro(s); nothing)
function replay_current()
    if _REPLAY[] === nothing && !_REPLAY_ENV_CHECKED[]
        _REPLAY_ENV_CHECKED[] = true
        p = get(ENV, "JDYN_REPLAY_FILE", "")
        isempty(p) || replay_activate(p)
    end
    _REPLAY[]
end
function replay_using(f::Function, path)
    old, oldenv = _REPLAY[], _REPLAY_ENV_CHECKED[]
    _REPLAY[] = ReplayRecording(path); _REPLAY_ENV_CHECKED[] = true
    try
        f(_REPLAY[])
    finally
        _REPLAY[], _REPLAY_ENV_CHECKED[] = old, oldenv
    end
end

# Unseeded gamma / beta / inverse gamma / Weibull draws (SMC's initial draws, prior_function, identification's prior_mc, the prior command):
# Dynare calls Octave's gamrnd / betarnd / wblrnd (randg, rande), whose streams it never seeds, so no run of Dynare can be replayed (without a
# recording, src/replay.jl); JDyn draws with the algorithms of Distributions.jl's samplers (approved equivalent, audit row 160: the same distributions), and says
# so once per run.
const _UNSEEDED_DRAWS_WARNED = Ref(false)
function _unseeded_draws_notice()
    _UNSEEDED_DRAWS_WARNED[] && return
    _UNSEEDED_DRAWS_WARNED[] = true
    @warn "gamma, beta, inverse gamma and Weibull draws are made with the algorithms of Distributions.jl's samplers: Dynare uses Octave's gamrnd, betarnd and wblrnd (randg, rande), whose generator it does not seed, so its draws cannot be reproduced either; the distribution is the same, the numbers are not Dynare's (replay a recording of Octave's draws, src/replay.jl, to reproduce a run)"
    nothing
end
# The algorithms are those of Distributions.jl 0.25 (samplers/gamma.jl, beta.jl; MIT licence), which give its numbers bit for bit. The package
# itself is not loaded: its dependencies add methods to Base's functions, on which Julia throws away about 20,000 of JDyn's compiled methods.
"A gamma number of shape `a` and scale 1 (Marsaglia and Tsang, 2000)."
function _gamma_sample(rng, a::Float64)::Float64
    a == 1.0 && return randexp(rng)
    if a < 1.0                                         # a draw of shape a + 1, scaled down
        x = _gamma_sample(rng, a + 1.0)
        return x * exp(-inv(a) * randexp(rng))
    end
    d = a - 1 // 3
    c = inv(3 * sqrt(d))
    while true
        x = randn(rng)
        cv = 1 + c * x
        while cv <= 0.0
            x = randn(rng)
            cv = 1 + c * x
        end
        v = cv^3
        u = rand(rng)
        xsq = x^2
        (u < 1 - 0.0331 * xsq^2 || log(u) < xsq / 2 + d * (log(v) - v + 1)) && return v * d
    end
end
function _beta_sample(rng, a::Float64, b::Float64)::Float64
    if a <= 1.0 && b <= 1.0                            # Joehnk's method
        while true
            u, v = rand(rng), rand(rng)
            x, y = u^inv(a), v^inv(b)
            x + y <= 1.0 || continue
            x + y > 0 && return x / (x + y)
            lx, ly = log(u) / a, log(v) / b
            m = lx > ly ? lx : ly
            lx -= m; ly -= m
            return exp(lx - log(exp(lx) + exp(ly)))
        end
    end
    g1 = _gamma_sample(rng, a)
    g2 = _gamma_sample(rng, b)
    g1 / (g1 + g2)
end
_gamma_draw(rng, a::Real) = (_unseeded_draws_notice(); _gamma_sample(rng, Float64(a)))
_beta_draw(rng, a::Real, b::Real) = (_unseeded_draws_notice(); _beta_sample(rng, Float64(a), Float64(b)))
_weibull_draw(rng, shape::Real, scale::Real) = (_unseeded_draws_notice(); Float64(scale) * randexp(rng)^(1 / Float64(shape)))
_exponential_draw(rng) = (_unseeded_draws_notice(); randexp(rng))

"Octave's `randg(a, sz, cls)` (`sz` `nothing` or a size tuple): the recording's numbers when one is active, else gamma numbers of a Julia generator."
function replay_randg(a, sz=nothing, cls::String="double")
    A = a isa Number ? fill(Float64(a), 1, 1) : (ndims(a) == 1 ? _rp_col(a) : Float64.(a))
    args = Any[A]; sz === nothing || push!(args, Float64[sz...]'); push!(args, cls)
    shape = sz === nothing ? size(A) : Tuple(Int.(collect(sz)))
    r = replay_current()
    if r !== nothing
        out = replay_next!(r, "randg", args)
        length(out) == prod(shape) || throw(ReplayError("randg: the recorded result has size $(size(out)), the call asks for $shape"))
        return reshape(out, shape)
    end
    reshape([_gamma_draw(_REPLAY_RNG[], x) for x in (length(A) == 1 ? fill(A[1], prod(shape)) : vec(A))], shape)
end

"Octave's `rande(sz, cls)`: standard exponential numbers of size `sz`."
function replay_rande(sz, cls::String="double")
    shape = Tuple(Int.(collect(sz))); length(shape) == 1 && (shape = (shape[1], shape[1]))
    r = replay_current()
    if r !== nothing
        return reshape(replay_next!(r, "rande", Any[Float64[sz...]', cls]), shape)
    end
    reshape([_exponential_draw(_REPLAY_RNG[]) for _ in 1:prod(shape)], shape)
end

_rp_col(x) = reshape(x isa Number ? [Float64(x)] : Float64.(vec(x)), :, 1)

# The statistics package's generators, as they reach randg / rande (column vectors or scalars).
function gamrnd(k, theta)
    k = _rp_col(k); theta = _rp_col(theta)
    if length(k) == 1 && length(theta) == 1
        return 0 < k[1] < Inf && 0 < theta[1] < Inf ? theta .* replay_randg(k, (1, 1), "double") : fill(NaN, 1, 1)
    end
    r = fill(NaN, size(k)); valid = @. (k > 0) & (k < Inf) & (theta > 0) & (theta < Inf)
    g = replay_randg(reshape(k[valid], :, 1), nothing, "double")
    r[valid] = theta[valid] .* vec(g)
    r
end
function betarnd(a, b)
    a = _rp_col(a); b = _rp_col(b)
    if length(a) == 1 && length(b) == 1
        if 0 < a[1] < Inf && 0 < b[1] < Inf
            t = replay_randg(a, (1, 1), "double")
            return t ./ (t .+ replay_randg(b, (1, 1), "double"))
        end
        return fill(NaN, 1, 1)
    end
    r = fill(NaN, size(a)); k = @. (a > 0) & (a < Inf) & (b > 0) & (b < Inf)
    t = replay_randg(reshape(a[k], :, 1), nothing, "double")
    o = replay_randg(reshape(b[k], :, 1), nothing, "double")
    r[k] = vec(t ./ (t .+ o))
    r
end
function wblrnd(lam, k)
    lam = _rp_col(lam); k = _rp_col(k)
    if length(lam) == 1 && length(k) == 1
        return 0 < lam[1] < Inf && 0 < k[1] < Inf ? lam .* replay_rande((1, 1), "double") .^ (1 ./ k) : fill(NaN, 1, 1)
    end
    r = lam .* replay_rande(size(lam), "double") .^ (1 ./ k)
    r[@. (lam <= 0) | (lam == Inf) | (k <= 0) | (k == Inf)] .= NaN
    r
end
