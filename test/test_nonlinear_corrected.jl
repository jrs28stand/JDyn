# The corrected nonlinear filters and missing observations (docs/NONLINEAR_FILTERS.md): against the exact Kalman filter on
# linear models, against a bootstrap particle filter written here independently of src/nonlinear_filters*.jl on second-order
# models, and against pydyn (test/ref_nonlinear/pydyn_corrected.mat, generator gen_pydyn_corrected.py).
# The model makers, the Kalman filter and the particle filter are ports of pydyn's tests/nlf_reference.py.
include("common.jl")
using Random, Logging, LinearAlgebra, Statistics

const J = JDyn
const NAN_ = NaN
quietly(f) = with_logger(f, NullLogger())

# ------------------------------------------------------------------------------------------------ independent references
"s_t = c + A s + B e + quadratic terms, y_t likewise: `gx` ((n+p) x n), `gxx` ((n+p) x n x n), ..., e ~ N(0, Q)."
struct Quadratic
    gx::Matrix{Float64}; gu::Matrix{Float64}; gxx::Array{Float64,3}; guu::Array{Float64,3}; gxu::Array{Float64,3}
    c::Vector{Float64}; Q::Matrix{Float64}; H::Matrix{Float64}; P0::Matrix{Float64}; n::Int; q::Int; p::Int
end
lyap(A, S) = (n = size(A, 1); P = reshape((I(n * n) - kron(A, A)) \ vec(S), n, n); (P + P') / 2)
function Quadratic(gx, gu, Q, H; gxx=nothing, guu=nothing, gxu=nothing, c=nothing, P0=nothing)
    m, n = size(gx)
    q = size(gu, 2)
    Quadratic(gx, gu, gxx === nothing ? zeros(m, n, n) : gxx, guu === nothing ? zeros(m, q, q) : guu,
              gxu === nothing ? zeros(m, n, q) : gxu, c === nothing ? zeros(m) : c, Q, H,
              P0 === nothing ? lyap(gx[1:n, :], gu[1:n, :] * Q * gu[1:n, :]') : P0, n, q, m - n)
end
"JDyn's reduced form; `ss`: the steady state of the rows."
function reduced_form(m::Quadratic; ss=zeros(m.n + m.p))
    r, n, q = m.n + m.p, m.n, m.q
    gxx = zeros(r, n * n); guu = zeros(r, q * q); gxu = zeros(r, n * q)
    for i in 1:r
        for j in 1:n, k in 1:n
            gxx[i, (j-1)*n+k] = m.gxx[i, j, k]
        end
        for j in 1:q, k in 1:q
            guu[i, (j-1)*q+k] = m.guu[i, j, k]
        end
        for j in 1:n, k in 1:q
            gxu[i, (j-1)*q+k] = m.gxu[i, j, k]
        end
    end
    cst = ss .+ m.c
    J.NLReducedForm(m.gx, m.gu, gxx, guu, gxu, 2 .* m.c, ss, cst, ss[1:n], collect(1:n), collect(n+1:r), m.Q, m.H, cst[1:n], m.P0)
end

root(P) = (E = eigen(Symmetric(P)); E.vectors .* sqrt.(max.(E.values, 0))')

"Rows (s, y) for the columns of s and e; with `first` (pruned first-order states) the quadratic terms use it."
function step_(m::Quadratic, s, e, first=nothing)
    x = first === nothing ? s : first
    N = size(e, 2)
    out = m.c .+ m.gx * s .+ m.gu * e
    for i in 1:m.n+m.p
        a, b, d = view(m.gxx, i, :, :), view(m.guu, i, :, :), view(m.gxu, i, :, :)
        all(iszero, a) && all(iszero, b) && all(iszero, d) && continue
        out[i, :] .+= vec(0.5 .* sum(x .* (a * x); dims=1) .+ 0.5 .* sum(e .* (b * e); dims=1) .+ sum(x .* (d * e); dims=1))
    end
    out, first === nothing ? nothing : m.gx[1:m.n, :] * first .+ m.gu[1:m.n, :] * e
end

function simulate_(m::Quadratic, T, rng; pruning=false, burn=200)
    s = zeros(m.n, 1)
    f = pruning ? zeros(m.n, 1) : nothing
    Lq, Lh = root(m.Q), root(m.H)
    Y = zeros(m.p, T)
    for t in 1:burn+T
        out, f = step_(m, s, Lq * randn(rng, m.q, 1), f)
        s = out[1:m.n, :]
        t > burn && (Y[:, t-burn] = out[m.n+1:end, 1] .+ Lh * randn(rng, m.p))
    end
    Y
end

"Exact per-period log densities of the linear model; NaN = missing."
function kalman_(m::Quadratic, Y)
    n = m.n
    A, B, C, D = m.gx[1:n, :], m.gu[1:n, :], m.gx[n+1:end, :], m.gu[n+1:end, :]
    x, P, lik = zeros(n), copy(m.P0), Float64[]
    for y in eachcol(Y)
        i = findall(!isnan, y)
        xs, Ps = A * x, A * P * A' + B * m.Q * B'
        if isempty(i)
            push!(lik, 0.0)
            x, P = xs, (Ps + Ps') / 2
            continue
        end
        S = (C*P*C'+D*m.Q*D'+m.H)[i, i]
        S = (S + S') / 2
        cv = (A*P*C'+B*m.Q*D')[:, i]
        v = y[i] - (C*x)[i]
        push!(lik, -0.5 * (length(i) * log(2pi) + logdet(S) + dot(v, S \ v)))
        K = cv / S
        x, P = xs + K * v, Ps - K * S * K'
        P = (P + P') / 2
    end
    lik
end

"Bootstrap particle filter, systematic resampling in every period with an observation: per-period log densities."
function particle_(m::Quadratic, Y, N, seed; pruning=false)
    rng = Xoshiro(seed)
    dev = root(m.P0) * randn(rng, m.n, N)
    s = dev .+ m.c[1:m.n]
    f = pruning ? copy(dev) : nothing
    Lq, lik = root(m.Q), Float64[]
    for y in eachcol(Y)
        out, f = step_(m, s, Lq * randn(rng, m.q, N), f)
        s = out[1:m.n, :]
        i = findall(!isnan, y)
        if isempty(i)
            push!(lik, 0.0)
            continue
        end
        Hi = m.H[i, i]
        v = y[i] .- out[m.n .+ i, :]
        lw = vec(-0.5 .* sum(v .* (Hi \ v); dims=1))
        a = maximum(lw)
        w = exp.(lw .- a)
        push!(lik, a + log(mean(w)) - 0.5 * (length(i) * log(2pi) + logdet(Symmetric(Hi))))
        c = cumsum(w)
        k = [min(searchsortedfirst(c, (j - 1 + rand(rng)) / N * c[end]), N) for j in 1:N]
        s = s[:, k]
        pruning && (f = f[:, k])
    end
    lik
end

"A random stable model; `me`: s.d. of the measurement errors relative to the series; `curvature`: size of the quadratic terms."
function make(n, q, p, seed; me=0.1, correlated=false, curvature=0.0, rho=0.9)
    r = Xoshiro(seed)
    M = randn(r, n, n)
    A = M .* rho ./ maximum(abs.(eigvals(M)))
    B = randn(r, n, q)
    gx = vcat(A, p <= q ? randn(r, p, n) * A : randn(r, p, n))
    gu = vcat(B, randn(r, p, q))
    Q = Matrix(1.0I, q, q)
    base = Quadratic(gx, gu, Q, Matrix(1.0I, p, p))
    sd = sqrt.(diag(gx[n+1:end, :] * base.P0 * gx[n+1:end, :]' + gu[n+1:end, :] * gu[n+1:end, :]'))
    R = Matrix(1.0I, p, p)
    if correlated
        F = randn(r, p, p)
        R = F * F' + 0.3I
        d = sqrt.(diag(R))
        R = R ./ d ./ d'
    end
    H = (me .* sd) .* R .* (me .* sd)'
    H = (H + H') / 2
    curvature == 0 && return Quadratic(gx, gu, Q, H)
    sx = sqrt.(diag(base.P0))
    scale = sqrt.(diag(gx * base.P0 * gx' + gu * gu'))
    function sym_(k)
        Z = randn(r, n + p, k, k)
        (Z + permutedims(Z, (1, 3, 2))) / 2
    end
    gxx = curvature .* sym_(n) .* scale ./ reshape(sx, 1, n) ./ reshape(sx, 1, 1, n) ./ n
    guu = curvature .* sym_(q) .* scale ./ q
    gxu = curvature .* randn(r, n + p, n, q) .* scale ./ reshape(sx, 1, n) ./ sqrt(n * q)
    gxx[1:n, :, :] .*= 1 - rho                      # the states are persistent: their quadratic terms accumulate
    guu[1:n, :, :] .*= 1 - rho
    gxu[1:n, :, :] .*= 1 - rho
    Quadratic(gx, gu, Q, H; gxx=gxx, guu=guu, gxu=gxu, c=0.1 * curvature .* scale .* randn(r, n + p) .* (1 - rho))
end

"The missing patterns of the checks."
function gaps(Y0, kind, seed=0)
    Y, r = copy(Y0), Xoshiro(seed)
    p, T = size(Y)
    if kind == "random"
        Y[rand(r, p, T) .< 0.25] .= NaN
    elseif kind == "periods"
        Y[:, T÷4+1:min(T ÷ 4 + 12, T)] .= NaN
        Y[:, T÷2+1] .= NaN
    elseif kind == "quarterly"
        Y[1, [t for t in 1:T if t % 4 != 0]] .= NaN
    elseif kind == "late"
        Y[1, 1:T÷3] .= NaN
    elseif kind == "mixed"
        return gaps(gaps(gaps(Y, "random", seed), "periods"), "late")
    end
    Y
end
const PATTERNS = ("none", "random", "periods", "quarterly", "late", "mixed")

"(LIK, lik) of a filter of JDyn; `seed` selects a Julia stream."
function run_(name, rf, Y; seed=0, replicate=false, kw...)
    po = J.ParticleOptions(; filter_algorithm=name, replicate_dynare_bugs=replicate, kw...)
    r = quietly(() -> J.NONLINEAR_FILTERS[name](rf, Matrix{Float64}(Y), 1, po, J.JuliaStream(seed)))
    r[1], r[2]
end

const DETERMINISTIC = [("nlkf", (;)), ("nlkf", (; proposal_approximation="cubature")), ("nlkf", (; unscented_alpha=0.5)), ("gf", (;)),
                       ("gf", (; proposal_approximation="cubature", distribution_approximation="cubature")),
                       ("gmf", (; mixture_state_variables=1))]
const SIMULATION = [("sis", (;)), ("sis", (; resampling="generic")), ("apf", (;)), ("apf", (; resampling="generic")), ("cpf", (;)),
                    ("cpf", (; cpf_weights="murrayjonesparslow", proposal_approximation="cubature"))]
const ALL_FILTERS = ("sis", "apf", "cpf", "gf", "gmf", "nlkf")
const worst = Dict{String,Float64}()
track!(k, v) = (worst[k] = max(get(worst, k, 0.0), v))

@testset "nonlinear filters: corrected likelihoods and missing data" begin

@testset "deterministic filters are exact on linear models, with and without gaps" begin
    for (n, q, p, corr) in [(2, 2, 2, false), (3, 1, 1, false), (5, 2, 3, true), (2, 3, 2, true)], me in (0.01, 0.1, 0.5), seed in 0:1
        m = make(n, q, p, 10 + seed; me=me, correlated=corr)
        rf, Y0 = reduced_form(m), simulate_(m, 60, Xoshiro(seed))
        for pattern in PATTERNS
            Y = gaps(Y0, pattern, seed)
            exact = kalman_(m, Y)
            for (name, kw) in DETERMINISTIC
                LIK, lik = run_(name, rf, Y; kw...)
                d = maximum(abs.(lik .- exact))
                track!("deterministic vs Kalman, per period", d)
                @test d < 1e-8
                @test LIK ≈ -sum(exact) atol = 1e-8
            end
        end
    end
end

@testset "the default mixture (five components) is close on linear models" begin
    m = make(2, 2, 2, 10; me=0.1)
    Y = gaps(simulate_(m, 60, Xoshiro(0)), "mixed")
    d = abs(-run_("gmf", reduced_form(m), Y)[1] - sum(kalman_(m, Y)))
    track!("gmf with 5 components vs Kalman, total", d)
    @test d < 5e-3
end

@testset "particle likelihoods are unbiased on linear models: $name $kw" for (name, kw) in SIMULATION
    for (n, q, p) in [(2, 2, 2), (3, 1, 1)]
        m = make(n, q, p, 10; me=0.5)
        Y = simulate_(m, 10, Xoshiro(3))
        Y[:, 4:5] .= NaN
        Y[1, [1, 8]] .= NaN
        exact, rf = sum(kalman_(m, Y)), reduced_form(m)
        e = [exp(-run_(name, rf, Y; seed=s, number_of_particles=200, kw...)[1] - exact) for s in 0:399]
        @test abs(mean(e) - 1) < 4 * std(e) / 20
    end
end

@testset "the particle error shrinks with the number of particles" begin
    m = make(5, 2, 3, 10; me=0.5, correlated=true)          # fewer shocks than states, more observables than shocks
    Y = gaps(simulate_(m, 60, Xoshiro(3)), "mixed", 1)
    exact, rf = sum(kalman_(m, Y)), reduced_form(m)
    for name in ("sis", "apf", "cpf")
        rmse = [sqrt(mean((-run_(name, rf, Y; seed=s, number_of_particles=N)[1] - exact)^2 for s in 0:5)) for N in (300, 10000)]
        @test rmse[2] < 1.0 && rmse[2] < 0.5 * rmse[1]
    end
end

@testset "a long gap keeps the state distribution: $name $kw" for (name, kw) in SIMULATION[1:4]
    m = make(2, 2, 2, 11; me=0.3, curvature=0.3)
    for pruning in (false, true)
        Y = fill(NaN, 2, 14)
        Y[:, 1] = simulate_(m, 1, Xoshiro(1); pruning=pruning)
        Y[:, 14] = simulate_(m, 1, Xoshiro(2); pruning=pruning)
        ref = mean(particle_(m, Y, 200000, s; pruning=pruning)[14] for s in 0:2)
        got = [run_(name, reduced_form(m), Y; seed=s, number_of_particles=20000, pruning=pruning, kw...)[2] for s in 0:5]
        @test all(all(iszero, g[2:13]) for g in got)
        last_ = [g[14] for g in got]
        @test abs(mean(last_) - ref) < 4 * std(last_) / sqrt(6) + 0.01
    end
end

@testset "order 2 with gaps against the reference: $name" for name in ALL_FILTERS
    # nlkf's Gaussian density ignores the skewness of the observables: its error is proportional to the curvature
    m = make(3, 2, 2, 12; me=0.4, curvature=name == "nlkf" ? 0.01 : 0.05)
    Y = gaps(simulate_(m, 60, Xoshiro(4)), "mixed", 3)
    ref = mean(sum(particle_(m, Y, 60000, s)) for s in 0:3)
    kw = (; number_of_particles=name == "cpf" ? 2000 : 20000)
    name in ("gf", "gmf") && (kw = (; distribution_approximation="montecarlo", number_of_particles=5000))
    got = mean(-run_(name, reduced_form(m), Y; seed=s, kw...)[1] for s in 0:2)
    track!("order 2 vs reference particle filter: $name", abs(got - ref))
    @test abs(got - ref) < (name == "nlkf" ? 0.4 : 1.0)
end

@testset "pruned order 2 with gaps against the reference: $name" for name in ("sis", "apf")
    m = make(3, 2, 2, 12; me=0.4, curvature=0.2)
    Y = gaps(simulate_(m, 60, Xoshiro(4); pruning=true), "mixed", 3)
    ref = mean(sum(particle_(m, Y, 60000, s; pruning=true)) for s in 0:3)
    got = mean(-run_(name, reduced_form(m), Y; seed=s, number_of_particles=20000, pruning=true)[1] for s in 0:2)
    @test abs(got - ref) < 1.0
end

@testset "a series that is never observed changes nothing: $name" for name in ALL_FILTERS
    m = make(3, 2, 3, 12; me=0.3, correlated=true, curvature=0.05)
    Y = simulate_(m, 20, Xoshiro(4))
    Y[3, :] .= NaN
    small = Quadratic(m.gx[1:5, :], m.gu[1:5, :], m.Q, m.H[1:2, 1:2]; gxx=m.gxx[1:5, :, :], guu=m.guu[1:5, :, :],
                      gxu=m.gxu[1:5, :, :], c=m.c[1:5], P0=m.P0)
    a = run_(name, reduced_form(m), Y; number_of_particles=500)[2]
    b = run_(name, reduced_form(small), Y[1:2, :]; number_of_particles=500)[2]
    @test maximum(abs.(a .- b)) < 1e-9
end

@testset "periods before a gap are bit-identical to the complete sample: $name" for name in ALL_FILTERS
    m = make(3, 2, 2, 12; me=0.3, correlated=true, curvature=0.05)
    Y = simulate_(m, 21, Xoshiro(4))
    Z = copy(Y)
    Z[1, 20] = NaN
    Z[:, 21] .= NaN
    a, b = (run_(name, reduced_form(m), y; number_of_particles=300)[2] for y in (Y, Z))
    @test a[1:19] == b[1:19] && a[20] != b[20] && b[21] == 0.0
end

@testset "replication refuses missing observations" begin
    m = make(2, 2, 2, 10)
    Y = gaps(simulate_(m, 20, Xoshiro(0)), "random")
    for name in ALL_FILTERS
        @test_throws J.NonlinearFilterError run_(name, reduced_form(m), Y; number_of_particles=100, replicate=true)
    end
end

@testset "each corrected defect changes the likelihood under replication: $bug" for (bug, name, kw) in [
        ("nlkf-predictive-density", "nlkf", (;)), ("gf-measurement-timing", "gf", (;)), ("gmf-measurement-timing", "gmf", (;)),
        ("cpf-proposal-state-space", "cpf", (;)), ("cpf-murrayjonesparslow-timing", "cpf", (; cpf_weights="murrayjonesparslow")),
        ("particle-apf-student-weights", "apf", (;)), ("particle-smooth-resampling", "sis", (; resampling_method="smooth")),
        ("particle-pruned-initial-state", "sis", (; pruning=true))]
    m = make(2, 2, 2, 10; me=0.3, curvature=0.1)
    Y = simulate_(m, 20, Xoshiro(0))
    a = run_(name, reduced_form(m), Y; number_of_particles=300, kw...)[1]
    b = run_(name, reduced_form(m), Y; number_of_particles=300, replicate=true, kw...)[1]
    @test abs(a - b) > 1e-3
    @test any(d -> d.id == bug, J.DYNARE_BUGS)
end

@testset "smooth resampling keeps the moments" begin
    r = Xoshiro(0)
    X = randn(r, 5000, 2) * cholesky([1 0.9; 0.9 1]).U .* [1 1e-4] .+ [30 10]
    w = exp.(-0.5 .* (X[:, 1] .- 30.5) .^ 2)
    w ./= sum(w)
    mu = permutedims(w) * X
    V = (X .- mu)' * (w .* (X .- mu))
    Z = J.whitened_smooth_resampling(X, w, J.JuliaStream(1))
    s = sqrt.(diag(V))
    @test maximum(abs.(mean(Z; dims=1) .- mu) ./ s') < 0.05
    @test maximum(abs.(cov(Z) - V) ./ (s * s')) < 0.05
    L = hcat(X[:, 1], 1 .- 2 .* X[:, 1])                       # states on a line stay on it
    Z = J.whitened_smooth_resampling(L, w, J.JuliaStream(1))
    @test maximum(abs.(Z[:, 2] .- (1 .- 2 .* Z[:, 1]))) < 1e-8
    @test J.whitened_smooth_resampling(ones(10, 3), ones(10), J.JuliaStream(1)) == ones(10, 3)
end

@testset "semidefinite_root" begin
    B = randn(Xoshiro(0), 5, 2) .* [1, 1e-6, 1e3, 1, 1e-9]
    P = B * B'
    S = J.semidefinite_root(P)
    d = sqrt.(diag(P))
    @test size(S) == (5, 5) && maximum(abs.(S * S' - P) ./ (d * d')) < 1e-6
    @test J.semidefinite_root([1.0 2.0; 2.0 1.0]) === nothing
end

@testset "sigma-point collapse is reported" begin
    m = make(2, 2, 2, 11; me=0.2, curvature=1.0)
    Y = simulate_(m, 40, Xoshiro(5))
    @test_logs (:warn, r"distribution_approximation=montecarlo") match_mode = :any J.gaussian_filter(
        reduced_form(m), Y, 1, J.ParticleOptions(filter_algorithm="gf"), J.JuliaStream(0))
end

@testset "the Monte Carlo Gaussian filter keeps the variance over a long gap" begin
    gx, gu, gxx = [0.95 0; 0 0.9; 0 0.9], [1.0 0; 0 0.3; 0 0.3], zeros(3, 2, 2)
    gxx[2:3, 1, 1] .= 0.2
    m = Quadratic(gx, gu, Matrix(1.0I, 2, 2), fill(0.1, 1, 1); gxx=gxx, P0=Matrix(0.1I, 2, 2))
    Y = fill(NaN, 1, 16)
    Y[1, 1], Y[1, 16] = 0.3, 15.0
    ref = mean(particle_(m, Y, 200000, s)[16] for s in 0:2)
    for name in ("sis", "apf", "gf")
        got = run_(name, reduced_form(m), Y; number_of_particles=50000, distribution_approximation="montecarlo")[2][16]
        @test abs(got - ref) < 0.25
    end
end

@testset "agreement with pydyn (same Octave draws)" begin
    d = matread(joinpath(@__DIR__, "ref_nonlinear", "pydyn_corrected.mat"))
    names, options = vec(d["names"]), vec(d["options"])
    s_(v) = v isa AbstractString ? String(v) : ""          # an empty string is read back as an empty array
    parse_(v) = v == "True" ? true : v == "False" ? false : something(tryparse(Int, v), tryparse(Float64, v), String(v))
    for k in 0:1
        M = d["model$k"]
        n = Int(M["n"])
        a2(v) = v isa Number ? fill(Float64(v), 1, 1) : ndims(v) == 1 ? reshape(Float64.(v), :, 1) : Matrix{Float64}(v)
        v_(v) = Float64.(vec(v))
        r = size(M["ghx"], 1)
        rf = J.NLReducedForm(a2(M["ghx"]), a2(M["ghu"]), a2(M["ghxx"]), a2(M["ghuu"]), a2(M["ghxu"]), v_(M["ghs2"]), v_(M["steadystate"]),
                             v_(M["constant"]), v_(M["steadystate"])[1:n], collect(1:n), collect(n+1:r), a2(M["Q"]), a2(M["H"]),
                             v_(M["constant"])[1:n], a2(M["P0"]))
        Y = a2(M["Y"])
        for c in eachindex(names)
            name = String(names[c])
            kw = [Symbol(a) => parse_(b) for (a, b) in (split(s, "=") for s in split(s_(options[c]), ";") if !isempty(s))]
            po = J.ParticleOptions(; filter_algorithm=name, number_of_particles=200, kw...)
            _, lik, _ = quietly(() -> J.NONLINEAR_FILTERS[name](rf, Y, 1, po, J.OctaveStream(0)))
            ref = v_(M["lik$(c-1)"])
            # Model 1 with smooth resampling is chaotic: a few particles carry all the weight (log densities of -170), and rounding
            # grows tenfold a period. It is compared over the first 6 periods; the sensitivity is asserted below, and the
            # resampling itself is compared on identical inputs.
            if k == 1 && name == "sis" && s_(options[c]) == "resampling_method=smooth"
                rf2 = deepcopy(rf)
                rf2.ghx .*= 1 + 2.0^-50
                _, lik2, _ = quietly(() -> J.NONLINEAR_FILTERS[name](rf2, Y, 1, po, J.OctaveStream(0)))
                @test maximum(abs.(lik2 .- lik)) > 1e-8               # a change of 1e-15 in the model moves the likelihood this much
                ref, lik = ref[1:6], lik[1:6]
            end
            fin = isfinite.(ref)
            @test fin == isfinite.(lik)
            e = maximum(abs.(lik[fin] .- ref[fin]) ./ max.(1, abs.(ref[fin])))
            track!("vs pydyn: $name $(s_(options[c]))", e)
            e < 1e-8 || println("model $k $name $(s_(options[c])): $e")
            @test e < 1e-8
        end
    end
    for k in 0:1
        S = d["smooth$k"]
        Z = J.whitened_smooth_resampling(Matrix{Float64}(S["X"]), Float64.(vec(S["w"])), J.OctaveStream(0))
        e = maximum(abs.(Z .- S["Z"]))
        track!("vs pydyn: whitened smooth resampling alone", e)
        @test e < 1e-9
    end
end

end

# ------------------------------------------------------------------------------------------------ the estimation path
const EXDIR = mktempdir()
for f in ("mixed_frequency_order2.mod", "mixed_frequency_data.csv")
    cp(joinpath(@__DIR__, "nonlinear", f), joinpath(EXDIR, f))
end
mixed_model() = quietly(() -> J.Model(J.run_preprocessor(joinpath(EXDIR, "mixed_frequency_order2.mod"))))

@testset "estimation with missing data: the mixed-frequency example against pydyn" begin
    m = mixed_model()
    # pydyn's values (rng="octave", nobs=90, x0)
    for (name, N, kw, ref) in [("nlkf", 1, (;), 62.198651684742664), ("sis", 2000, (;), 50.964593239289115),
                               ("apf", 2000, (;), 61.247022841094214), ("cpf", 500, (;), 63.02458140699468),
                               ("cpf", 500, (; cpf_weights="murrayjonesparslow"), 63.82285467667157), ("gf", 1000, (;), 64.50459199244904),
                               ("gmf", 1000, (;), 64.44645100846624)]
        est = quietly(() -> Estimation(m; nobs=90, filter_algorithm=name, number_of_particles=N, particle_rng=:octave, kw...))
        LIK, lik, _ = quietly(() -> J.nonlinear_filter_likelihood(est, est.x0))
        track!("estimation path vs pydyn (relative): $name", abs(-LIK - ref) / abs(ref))
        @test -LIK ≈ ref rtol = 1e-7
        @test length(lik) == 90
    end
    @test_logs (:info, r"missing observations") match_mode = :any Estimation(m; nobs=90, filter_algorithm="nlkf")
    est = quietly(() -> Estimation(m; first_obs=7, nobs=60, presample=4, filter_algorithm="sis", number_of_particles=1000))
    LIK, lik, _ = J.nonlinear_filter_likelihood(est, est.x0)
    @test length(lik) == 60 && LIK ≈ -sum(lik[5:end])
    m.matlab_options["replicate_dynare_bugs"] = true
    @test_throws J.EstimationError quietly(() -> Estimation(m; nobs=90, filter_algorithm="sis"))
end

@testset "order 3: the mixed-frequency example with larger shocks against pydyn" begin
    text = read(joinpath(EXDIR, "mixed_frequency_order2.mod"), String)
    text = replace(text, "order=2" => "order=3", "stderr 0.02" => "stderr 0.05", "gam = 2" => "gam = 8")
    write(joinpath(EXDIR, "m3.mod"), text)
    m = quietly(() -> J.load(joinpath(EXDIR, "m3.mod"); output="third"))
    # pydyn's numbers are those of Dynare's k-order library. The Euler equation has coefficients of 1e-5, so solutions that satisfy the equations to 2e-15 are 1e-8 (library) and
    # 2e-7 (matrix products) away from the exact one: the filters are compared with the library's solution, the two solutions with each other
    ds = map((true, false)) do products
        J._PRODUCTS[] = products
        try J.k_order(m; order=3) finally J._PRODUCTS[] = true end
    end
    for f in ("ghx", "ghu", "ghxx", "ghuu", "ghs2", "ghxxx", "ghuuu"); @test maximum(abs, ds[1][f] .- ds[2][f]) < 2e-6 * max(1, maximum(abs, ds[2][f])); end
    J._PRODUCTS[] = false
    try
    for (name, N, kw, ref) in [("nlkf", 1, (;), 13.493169589166992), ("sis", 2000, (;), 9.823280937956369),
                               ("apf", 2000, (;), 12.725101581998796), ("cpf", 300, (;), 14.44619592168745),
                               ("cpf", 300, (; cpf_weights="murrayjonesparslow"), 14.25280211239501), ("gf", 1000, (;), 21.147479877365758),
                               ("gf", 1000, (; distribution_approximation="montecarlo"), 14.002816396721801), ("gmf", 1000, (;), 21.088033794337004)]
        est = quietly(() -> Estimation(m; nobs=45, filter_algorithm=name, number_of_particles=N, particle_rng=:octave, kw...))
        LIK = quietly(() -> J.nonlinear_filter_likelihood(est, est.x0))[1]
        track!("order 3 estimation path vs pydyn (relative): $name", abs(-LIK - ref) / abs(ref))
        @test -LIK ≈ ref rtol = 1e-7
    end
    finally
        J._PRODUCTS[] = true
    end
end

@testset "a linear model at order $order has the Kalman likelihood" for order in (2, 3)
    d = mktempdir()
    write(joinpath(d, "lin.mod"), """
var x z y1 y2 junk; varexo e v; parameters r s; r=0.9; s=0.5;
model(linear); x=r*x(-1)+e; z=s*z(-1)+0.3*x(-1)+v; y1=x+z; y2=x-0.5*z; junk=0.9*junk(+1); end;
steady_state_model; x=0; z=0; y1=0; y2=0; junk=0; end;
shocks; var e; stderr 0.1; var v; stderr 0.2; end;
estimated_params; r, beta_pdf, 0.9, 0.05; stderr y1, inv_gamma_pdf, 0.05, 2; stderr y2, inv_gamma_pdf, 0.05, 2; end;
varobs y1 y2;
""")
    m = quietly(() -> J.load(joinpath(d, "lin.mod"); output="third"))
    data = permutedims(gaps(0.3 * randn(Xoshiro(0), 2, 40), "mixed"))
    mk(; kw...) = quietly(() -> Estimation(m; data=data, kw...))
    exact = let est = mk(; order=1, riccati_tol=1e-14)
        J._dsge_likelihood(est, est.x0; bounds=(fill(-Inf, est.n), fill(Inf, est.n)))[4]
    end
    for alg in ("nlkf", "gf")
        est = mk(; order=order, filter_algorithm=alg)
        LIK = quietly(() -> J.nonlinear_filter_likelihood(est, est.x0))[1]
        track!("linear model at order $order vs Kalman: $alg", abs(-LIK - exact))
        @test -LIK ≈ exact atol = 1e-7
    end
end

@testset "a singular initial state covariance is accepted (nonlinear-singular-initial-covariance)" begin
    d = mktempdir()
    write(joinpath(d, "sing.mod"), """
var x w y junk; varexo e; parameters r; r=0.9;
model; x=r*x(-1)+e; w=r*w(-1)+e; y=x(-1)+0.5*w(-1)+0.1*x(-1)^2+e; junk=0.9*junk(+1); end;
steady_state_model; x=0; w=0; y=0; junk=0; end;
shocks; var e; stderr 0.1; end;
estimated_params; r, beta_pdf, 0.9, 0.05; stderr y, inv_gamma_pdf, 0.05, 2; end;
varobs y;
""")
    m = quietly(() -> J.Model(J.run_preprocessor(joinpath(d, "sing.mod"))))
    data = 0.2 * randn(Xoshiro(0), 30, 1)
    for alg in ("sis", "apf", "cpf", "gf", "nlkf", "gmf")
        est = quietly(() -> Estimation(m; data=data, order=2, filter_algorithm=alg, number_of_particles=200))
        @test isfinite(quietly(() -> J.nonlinear_filter_likelihood(est, est.x0))[1])
    end
end

@testset "a variance that is zero up to rounding, and a shock without variance" begin
    A = [4.0 0 0; 1 2e-3 0; 0.5 0 0]
    P = A * A'
    P0 = copy(P)
    P[3, 3] -= 0.25; P[3, :] .= 1e-17; P[:, 3] .= 1e-17; P[3, 3] = -3e-18     # a third state without variance, as rounding leaves it
    S = J.semidefinite_root(P)
    @test S !== nothing && maximum(abs, S * S' - P) < 1e-12
    @test (S0 = J.semidefinite_root(P0)) !== nothing && maximum(abs, S0 * S0' - P0) < 1e-12
    P[3, 3] = -1e-6
    @test J.semidefinite_root(P) === nothing                                  # really negative
    P[3, 3] = -3e-18; P[3, 1] = P[1, 3] = 1e-3
    @test J.semidefinite_root(P) === nothing                                  # a covariance without a variance
    @test J.semidefinite_root(zeros(2, 2)) == zeros(2, 2)
    d = mktempdir()
    text(extra_var, extra_eq) = """
var x y junk; varexo e $extra_var; parameters r; r=0.8;
model; x=r*x(-1)+e; y=x+0.1*x^2$extra_eq; junk=0.9*junk(+1); end;
steady_state_model; x=0; y=0; junk=0; end;
shocks; var e; stderr 0.1; end;
estimated_params; r, beta_pdf, 0.8, 0.05; stderr y, inv_gamma_pdf, 0.05, 2; end;
varobs y;
"""
    write(joinpath(d, "one.mod"), text("", "")); write(joinpath(d, "two.mod"), text("u", "+u"))
    data = 0.1 * randn(Xoshiro(3), 40, 1)
    for alg in ("sis", "apf", "cpf", "gf", "nlkf", "gmf")
        a, b = map(("one", "two")) do f
            m = quietly(() -> J.Model(J.run_preprocessor(joinpath(d, "$f.mod"))))
            est = quietly(() -> Estimation(m; data=data, order=2, filter_algorithm=alg, number_of_particles=20000))
            quietly(() -> J.nonlinear_filter_likelihood(est, est.x0))[1]
        end
        println("  ", alg, ": ", a, ", with a shock without variance ", b)
        @test isfinite(a) && isapprox(a, b; atol=0.5)
    end
end

@testset "unscented_kappa: the advisory, a negative value, and the same points through alpha and beta" begin
    d = mktempdir()
    text(k) = """
var x y junk; varexo e$(join([" u$i" for i in 1:k])); parameters r; r=0.8;
model; x=r*x(-1)+e; y=x+0.15*x^2; junk=0.9*junk(+1)$(join([" + u$i" for i in 1:k])); end;
steady_state_model; x=0; y=0; junk=0; end;
shocks; var e; stderr 1; $(join(["var u$i; stderr 1;" for i in 1:k])) end;
estimated_params; r, beta_pdf, 0.8, 0.05; stderr y, inv_gamma_pdf, 0.3, 2; end;
varobs y;
"""
    data = 1.5 * randn(Xoshiro(3), 60, 1)
    ms = map((0, 3, 4, 16)) do k                                             # 2, 5, 6 and 18 states and shocks
        write(joinpath(d, "k$k.mod"), text(k))
        quietly(() -> J.Model(J.run_preprocessor(joinpath(d, "k$k.mod"))))
    end
    mk(m; filter_algorithm="nlkf", kw...) = Estimation(m; data=data, order=2, filter_algorithm=filter_algorithm, kw...)
    logs(f) = (lg = Test.TestLogger(respect_maxlog=false); with_logger(f, lg); [r.message for r in lg.logs if r.id == :nlkf_unscented_kappa])
    lik(m; kw...) = quietly(() -> (est = mk(m; kw...); J.nonlinear_filter_likelihood(est, est.x0)[1]))
    @test isempty(logs(() -> mk(ms[2]))) && length(logs(() -> mk(ms[3]))) == 1
    @test occursin("('unscented_kappa', -15)", only(logs(() -> mk(ms[4]))))
    @test isempty(logs(() -> mk(ms[4]; particle_filter_options="'unscented_kappa', -15")))
    @test isempty(logs(() -> mk(ms[4]; filter_algorithm="sis")))
    base = lik(ms[1])
    @test lik(ms[4]; particle_filter_options="'unscented_kappa', -15") ≈ base atol = 1e-8
    @test lik(ms[4]; unscented_kappa=-15) ≈ base atol = 1e-8
    @test lik(ms[4]; particle_filter_options="'unscented_alpha', $(sqrt(3 / 19)), 'unscented_beta', $(1 + 3 / 19)") ≈ base atol = 1e-8
    @test abs(lik(ms[4]) - base) > 0.5                                        # the default moves
    @test_throws J.EstimationError quietly(() -> mk(ms[4]; unscented_kappa=-18))
    @test_throws J.EstimationError J.particle_options(Dict{String,Any}("particle_filter_options" => "'unscented_kappa', -15"); replicate=true)
end

for k in sort(collect(keys(worst)))
    println("  ", rpad(k, 80), worst[k])
end
