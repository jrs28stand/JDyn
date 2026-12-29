# The settings of the endogenous prior (src/endogenous_prior.jl; port of pydyn/endogenous_prior.py): missing observations, lags, finite samples. The answers are written out from
# the definitions (double sums over periods), Dynare's m-file under Octave 8.4 (ref_rulings29/endogenous_prior_octave.mat, pydyn's reference) and pydyn's numbers
# (ref_rulings29/pydyn.json: main 4f42a1cc on the models of ref_nlopt). The moments behind them: test_pruned_moments.jl.
using Test, Logging, LinearAlgebra, Random, Statistics
import JDyn, JSON, MAT
const EC = JDyn.JDynCore
const EREF = joinpath(@__DIR__, "ref_rulings29")
const EMOD = joinpath(@__DIR__, "ref_nlopt")
const EPY = JSON.parsefile(joinpath(EREF, "pydyn.json"))
const ETH = Dict("growth" => [0.79, 0.355], "linear" => [0.78, 0.55])
hush(f) = with_logger(f, NullLogger())
said(f) = (l = Test.TestLogger(min_level=Logging.Warn); v = with_logger(f, l); (v, [string(r.message) for r in l.logs if occursin("endogenous_prior", string(r.message))]))

"The object for the data `Y` (periods x series) and the notes it gives."
function eprior(Y; all=true, finite_sample=false, lags=2, replicate=false, notes=String[])
    e = EC.EndogenousPrior((; all, finite_sample, lags), Y, ["y$i" for i in axes(Y, 2)], replicate, (t, key="") -> push!(notes, t))
    e.advised = true
    e
end
evalue(e, Y, V) = EC.endogenous_log_density(e, permutedims(Y), () -> V, () -> nothing, zeros(size(V)))
function esample(T=60, n=3; seed=0, rho=0.6)
    r = Xoshiro(seed)
    M = Matrix(1.0I, n, n) .+ 0.3
    x, Y = zeros(n), zeros(T, n)
    for t in 1:T+50
        x = rho .* x .+ M * randn(r, n)
        t > 50 && (Y[t-50, :] = x)
    end
    Y
end
function with_gaps(Y)
    Y = copy(Y)
    Y[1:12, 1] .= NaN; Y[31:34, :] .= NaN; Y[41, 2] = NaN; Y[1:3:end, 3] .= NaN
    Y
end
const EV = Matrix(Diagonal([2.0, 2.5, 1.5]))

"With gaps: the normal density of the sample variances, the covariance matrix by loops over all pairs of periods."
function by_the_definition(Y, V, lags; dynare_divisors=true)
    T, n = size(Y)
    seen = .!isnan.(Y)
    F = [mean(abs2, Y[seen[:, i], i] .- mean(Y[seen[:, i], i])) for i in 1:n]
    h = [seen[t, i] ? (Y[t, i] - mean(Y[seen[:, i], i]))^2 - F[i] : 0.0 for t in 1:T, i in 1:n]
    C = zeros(n, n)
    for i in 1:n, j in 1:n, t in 1:T, s in 1:T
        k = abs(t - s)
        k <= lags && (C[i, j] += (1 - k / (lags + 1)) * h[t, i] * h[s, j] * (dynare_divisors ? T / (T - k) : 1.0))
    end
    m = vec(sum(seen; dims=1))
    C ./= m .* m'
    d = F .- diag(V)
    -n / 2 * log(2pi) - 0.5 * logabsdet(C)[1] - 0.5 * dot(d, C \ d)
end

@testset "the m-file bit for bit in Octave mode" begin
    d = MAT.matread(joinpath(EREF, "endogenous_prior_octave.mat"))
    m2(x) = x isa AbstractArray ? Matrix{Float64}(reshape(x, size(x, 1), :)) : fill(Float64(x), 1, 1)
    prev = EC.set_octave_exact!(true)
    try
        for j in 0:7
            Y, P, H, mf = m2(d["Y$j"]), m2(d["P$j"]), m2(d["H$j"]), Int.(vec(m2(d["mf$j"])))
            size(Y, 1) == length(mf) || (Y = permutedims(Y))
            n = length(mf)
            H = size(H) == (n, n) ? H : fill(H[1], n, n)
            @test EC.endogenous_log_prior(Y[:, Int(first(d["first$j"])):end], P, mf, H) == first(d["re$j"])
        end
    finally
        EC.set_octave_exact!(prev)
    end
end

@testset "every observation ($lags lags)" for lags in (0, 2, 5)
    for Y in (esample(), with_gaps(esample()))
        @test evalue(eprior(Y; lags=lags), Y, EV) ≈ by_the_definition(Y, EV, lags) rtol = 1e-11
    end
end

@testset "complete data give Dynare's numbers" begin
    Y, notes = esample(), String[]
    dynare = EC.endogenous_log_prior(permutedims(Y), EV, 1:3, zeros(3, 3))
    @test evalue(eprior(Y; notes), Y, EV) == dynare && isempty(notes)
    late = vcat(fill(NaN, 20, 3), Y)                                      # all series begin late: complete data from there on
    @test evalue(eprior(late; notes), late, EV) == dynare && isempty(notes)
    both = vcat(with_gaps(Y), Y)                                          # the last missing observation is that of period 58
    @test evalue(eprior(both; all=false), both, EV) == EC.endogenous_log_prior(permutedims(both[59:end, :]), EV, 1:3, zeros(3, 3))
end

@testset "not positive definite" begin
    # short samples: with Dynare's divisors the determinant can be negative; with one divisor the matrix is positive semidefinite
    Y = nothing
    for seed in 1:4000
        X = randn(Xoshiro(seed), 10, 3)
        det(EC._ep_moments(X)[3]) < 0 && (Y = X; break)
    end
    @test Y !== nothing
    V, notes = Matrix(1.0I, 3, 3), String[]
    v = evalue(eprior(Y; notes), Y, V)
    @test v ≈ by_the_definition(Y, V, 2; dynare_divisors=false) rtol = 1e-10
    @test length(notes) == 1 && occursin("not positive definite", notes[1])
    @test_throws "likelihood is complex" evalue(eprior(Y; all=false, replicate=true), Y, V)
    prev = EC.set_octave_exact!(true)
    try
        @test_throws "likelihood is complex" evalue(eprior(Y; all=false, replicate=true), Y, V)
        @test evalue(eprior(Y; all=false), Y, V) ≈ v rtol = 1e-10
    finally
        EC.set_octave_exact!(prev)
    end
    twin = [Y[:, 1] 2 .* Y[:, 1]]
    @test_throws "singular" evalue(eprior(twin), twin, V[1:2, 1:2])
end

@testset "messages about the data" begin
    notes = String[]
    eprior(with_gaps(esample()); notes)
    @test length(notes) == 1 && occursin("y1 44, y2 55, y3 38", notes[1]) && occursin("would stop", notes[1])
    Y = esample(); Y[21:24, 2] .= NaN
    empty!(notes); eprior(Y; notes)
    @test occursin("would use only the 36 periods", notes[1]) && occursin("'after_last_gap'", notes[1])
    empty!(notes); eprior(Y; all=false, notes)
    @test occursin("only the 36 periods", notes[1]) && occursin("y2 (missing in period 24)", notes[1])
    empty!(notes); eprior(Y; all=false, replicate=true, notes)
    Z = esample(); Z[4, 2] = NaN
    eprior(Z; all=false, notes)                                           # less than a quarter is lost
    @test isempty(notes)
    S = esample(); S[[t % 4 != 1 for t in 1:60], 3] .= NaN
    eprior(S; notes)
    @test occursin("y3: no two observations within 2 periods", notes[1])
    S[[t % 12 != 1 for t in 1:60], 3] .= NaN
    @test_throws "at least 10 observations of every series: y3 (5)" eprior(S)
    @test_throws "does not support your missing data" eprior(with_gaps(esample()); all=false)
end

@testset "Andrews's rule" begin
    r = Xoshiro(1); h = zeros(4000, 1)
    for t in 2:4000; h[t] = 0.7 * h[t-1] + randn(r); end
    q = 1.1447 * (4 * 0.49 / 0.51^2 * 4000)^(1 / 3)
    @test abs(EC._andrews_lags(h, trues(4000, 1)) / q - 1) < 0.1
    seen = reshape([t % 3 == 1 for t in 1:4000], :, 1)                    # every third period: the same process
    @test abs(EC._andrews_lags(h .* seen, seen) / q - 1) < 0.25
    Y = with_gaps(esample(; rho=0.9))
    k = [k for k in 0:19 if evalue(eprior(Y; lags=k), Y, EV) == evalue(eprior(Y; lags=-1), Y, EV)]
    @test length(k) == 1 && k[1] > 2
end

@testset "expected variances with gaps from the covariances of all periods" begin
    r = Xoshiro(2)
    A = randn(r, 4, 4); A .*= 0.95 / maximum(abs, eigvals(A))
    B, C = randn(r, 4, 2), randn(r, 3, 4)
    S = reshape((I - kron(A, A)) \ vec(B * B'), 4, 4)
    Y = with_gaps(esample()); seen = .!isnan.(Y)
    g = [diag(C * A^k * S * C') for k in 0:59]
    e = eprior(Y; finite_sample=true)
    v = EC.expected_variances(e, EC._PMLinear(A, B, Matrix(1.0I, 2, 2), C, ["a", "b", "c"]), zeros(3))
    for i in 1:3
        t = findall(seen[e.first:e.last, i])
        G = [g[abs(a - b)+1][i] for a in t, b in t]
        @test v[i] ≈ tr(G) / length(t) - mean(G) rtol = 1e-10
    end
end

# ------------------------------------------------------------------------------------------------ estimations
"A model of ref_nlopt; `edit`: replacements."
function emodel(name; order=2, edit=Pair{String,String}[], replicate=false)
    d = mktempdir(); s = read(joinpath(EMOD, name * ".mod"), String)
    for (a, b) in edit; @assert occursin(a, s) a; s = replace(s, a => b); end
    write(joinpath(d, "m.mod"), s)
    m = hush(() -> JDyn.load(joinpath(d, "m.mod"); output=order > 2 ? "third" : "second"))
    replicate && (m.matlab_options["replicate_dynare_bugs"] = true)
    m
end
function edata(name, gaps)
    Y = JDyn.load_data(joinpath(EMOD, name * ".csv"), ["c", "y"])
    gaps && (Y[5:6, 1] .= NaN; Y[11, 2] = NaN; Y[18:19, :] .= NaN)
    Y
end
eest(m, Y; order=1, kw...) = JDyn.Estimation(m; data=Y, endogenous_prior=true, (order == 1 ? (;) : (order=order, filter_algorithm="nlkf"))..., kw...)
"The term that the endogenous prior adds to the log posterior."
eterm(est, th) = hush(() -> haskey(est.options, "nl") ? EC._nl_endogenous_prior(est, th) : EC._linear_endogenous_prior(est, th))
const ESETS = Dict("default" => (;), "finite" => (endogenous_prior_finite_sample=true,), "andrews" => (endogenous_prior_lags="andrews",), "lags5" => (endogenous_prior_lags=5,),
                   "after" => (endogenous_prior_observations="after_last_gap",), "finite_after" => (endogenous_prior_observations="after_last_gap", endogenous_prior_finite_sample=true))
const EWALK = ["w=a*w(-1)+0.3*x(-1)+u" => "w=w(-1)+a*x(-1)+u"]

@testset "pydyn's numbers ($name, order $order)" for name in ("growth", "linear"), order in (1, 2, 3)
    m = emodel(name; order=order)
    for gaps in (false, true)
        Y = edata(name, gaps)
        for (k, kw) in ESETS
            est = hush(() -> eest(m, Y; order=order, kw...))
            @test eterm(est, ETH[name]) ≈ EPY["$name.$order.$(Int(gaps)).$k"] rtol = 1e-9
            order == 1 && (plain = hush(() -> JDyn.Estimation(m; data=Y));
                           @test JDyn.log_posterior(est, ETH[name]) - JDyn.log_posterior(plain, ETH[name]) ≈ EPY["$name.1.$(Int(gaps)).$k"] rtol = 1e-9)
        end
    end
end

@testset "a random walk" begin
    Y = edata("linear", true)
    for order in (1, 2, 3)
        m = emodel("linear"; order=order, edit=EWALK)
        o = order == 1 ? (diffuse_filter=true,) : (nonlinear_filter_initialization=3,)
        est = hush(() -> eest(m, Y; order=order, endogenous_prior_finite_sample=true, o...))
        @test eterm(est, ETH["linear"]) ≈ EPY["walk.$order"] rtol = 1e-8
        order == 1 || continue
        @test isfinite(JDyn.log_posterior(est, ETH["linear"]))
        @test_throws "non-stationary models (endogenous_prior_finite_sample = true allows them)" JDyn.log_posterior(hush(() -> eest(m, Y; o...)), ETH["linear"])
    end
end

@testset "refusals" begin
    m, Y = emodel("linear"), edata("linear", true)
    lp(; kw...) = hush(() -> JDyn.log_posterior(eest(m, Y; kw...), ETH["linear"]))
    for (kw, text) in (((endogenous_prior_lags=-1,), "whole number"), ((endogenous_prior_lags=1.5,), "whole number"), ((endogenous_prior_lags="nw",), "whole number"),
                       ((endogenous_prior_lags=40,), "below the number of periods"), ((endogenous_prior_observations="some",), "'all' or 'after_last_gap'"),
                       ((endogenous_prior_finite_sample="maybe",), "true or false"), ((endogenous_prior=false, endogenous_prior_lags=3), "needs the option endogenous_prior"))
        @test_throws text lp(; kw...)
    end
    @test_throws "needs the option endogenous_prior" hush(() -> JDyn.Estimation(m; data=Y, order=2, filter_algorithm="nlkf", endogenous_prior_lags=3))
    r = emodel("linear"; replicate=true)
    for kw in ((endogenous_prior_lags=3,), (endogenous_prior_finite_sample=true,), (endogenous_prior_observations="all",))
        @test_throws "Dynare 7.2 does not have this" hush(() -> eest(r, Y; kw...))
    end
    @test !EC._endo_prior(hush(() -> eest(r, Y; endogenous_prior_lags=2, endogenous_prior_finite_sample=false))).all
    @test_throws "Dynare 7.2 stops with an error" hush(() -> eest(r, Y; conditional_likelihood=true))
    prev = EC.set_octave_exact!(true)
    try; @test !EC._endo_prior(hush(() -> eest(m, Y))).all; finally; EC.set_octave_exact!(prev); end
end

@testset "samplers see the prior" begin
    m, Y = emodel("linear"), edata("linear", true)
    kw = (endogenous_prior_finite_sample=true,)
    est = hush(() -> eest(m, Y; kw..., mode_compute=4))
    mode = hush(() -> JDyn.posterior_mode(est))
    chain = hush(() -> JDyn.sample_mcmc(est; mode=mode, replic=30, nblocks=1, seed=1))
    @test chain.log_posterior[1, end] ≈ JDyn.log_posterior(est, chain.draws[1, end, :]) atol = 1e-8
    s = hush(() -> JDyn.sample_smc(eest(m, Y; kw..., posterior_sampling_method="hssmc", posterior_sampler_options="'particles',200,'steps',12"); seed=1))
    # hssmc.m draws the last particles again and leaves the order of their log posteriors: every particle has its value somewhere in the list
    @test all(k -> minimum(abs, s.log_posterior .- JDyn.log_posterior(est, s.particles[k, :])) < 1e-8, 1:20)
end

@testset "the settings in the .mod file" begin
    d = mktempdir()
    Y = edata("growth", true)
    open(io -> (println(io, "c,y"); foreach(t -> println(io, join((isnan(v) ? "NaN" : string(v) for v in Y[t, :]), ",")), axes(Y, 1))), joinpath(d, "d.csv"), "w")
    function run(lines; kw...)
        write(joinpath(d, "run.mod"), read(joinpath(EMOD, "growth.mod"), String) * lines *
              "estimation(order=1, datafile='d.csv', nograph, mode_compute=4, mh_replic=20, mh_nblocks=1, endogenous_prior);\n")
        ws, notes = said(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "run.mod"); kw...), devnull))
        [ws.oo_.posterior_mode.parameters[k] for k in ("rho", "a")], notes
    end
    x, notes = run("options_.endogenous_prior_finite_sample = true;\noptions_.endogenous_prior_lags = 'andrews';\n")
    est = hush(() -> eest(emodel("growth"), Y; endogenous_prior_finite_sample=true, endogenous_prior_lags="andrews", mode_compute=4))
    @test x ≈ hush(() -> JDyn.posterior_mode(est)).x atol = 1e-6
    @test length(notes) == 1 && occursin("use every observation", notes[1])
    _, notes = run("")
    @test length(notes) == 2 && occursin("use every observation", notes[1]) && occursin("endogenous_prior_finite_sample = true", notes[2])
    a, none = run(""; replicate_dynare_bugs=true)
    b, notes = run("options_.endogenous_prior_observations = 'after_last_gap';\n")
    @test isempty(none) && length(notes) == 2
    @test a ≈ b atol = 1e-6
    @test_throws "Dynare 7.2 does not have this" run("options_.endogenous_prior_finite_sample = 1;\n"; replicate_dynare_bugs=true)
    # through load and Estimation the lines are read too
    write(joinpath(d, "l.mod"), read(joinpath(EMOD, "growth.mod"), String) * "options_.endogenous_prior_lags = 5;\nestimation(datafile='d.csv', endogenous_prior);\n")
    @test EC._endo_prior(hush(() -> JDyn.Estimation(JDyn.load(joinpath(d, "l.mod"))))).lags == 5
end

@testset "where Dynare ignores the option" begin
    th = ETH["linear"]
    edit = ["shocks; var e; stderr 0.02; var u; stderr 0.01; var c; stderr 0.01; var y; stderr 0.012; end;" => "shocks; var e; stderr 0.02; var u; stderr 0.01; end;",
            "observation_trends; c (g); y (g*rho); end;" => "estimation(datafile='d.csv', dsge_var=1, dsge_varlag=2, first_obs=3);"]
    Y = edata("linear", false)
    kw = (dsge_varlag=2, first_obs=3)
    for rep in (false, true)
        m = emodel("linear"; edit=edit, replicate=rep)
        a, notes = said(() -> eest(m, Y; kw...))
        b = hush(() -> JDyn.Estimation(m; data=Y, kw...))
        t = eterm(a, th)
        @test JDyn.log_posterior(a, th) ≈ JDyn.log_posterior(b, th) + t atol = 1e-9
        @test (t == 0) == rep && any(contains(rep ? "ignored here too" : "JDyn adds the prior"), notes)
    end
    # OccBin: the variances of the linear model without the constraint; Dynare's inversion filter ignores the prior
    O = joinpath(@__DIR__, "ref_occbin")
    r = MAT.matread(joinpath(O, "occest_nkms_lik.mat"))
    data = Matrix{Float64}(reshape(r["data"], size(r["data"], 1), :)); x = vec(Float64.(r["X"][:, 1]))
    d = mktempdir(); cp(joinpath(O, "occest_nkms.mod"), joinpath(d, "o.mod"))
    terms = Float64[]
    for ivf in (false, true), rep in (false, true)
        m = hush(() -> JDyn.load(joinpath(d, "o.mod")))
        rep && (m.matlab_options["replicate_dynare_bugs"] = true)
        a, b = (hush(() -> JDyn.Estimation(m; data=data, endogenous_prior=k, occbin=Dict{String,Any}("likelihood.inversion_filter" => ivf))) for k in (true, false))
        t = eterm(a, x); push!(terms, t)
        @test hush(() -> JDyn.log_posterior(a, x)) ≈ hush(() -> JDyn.log_posterior(b, x)) + t atol = 1e-8
        @test (t == 0) == (rep && ivf)
    end
    @test length(unique(round.(terms; digits=6))) == 2                    # zero, and the same prior for both filters
end
