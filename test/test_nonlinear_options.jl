# observation_trends, heteroskedastic_filter and endogenous_prior with the nonlinear filters and the online sampler (src/nonlinear_options.jl): against the exact
# Kalman filter with a covariance matrix per period, against estimations that must give the same numbers, and against pydyn's likelihoods
# (test/ref_nlopt/pydyn.json: deterministic filters). Models: growth.mod (curved) and linear.mod, both with a trend and changing variances.
using Test, Logging, LinearAlgebra, Random
import JDyn, JSON
const NOC = JDyn.JDynCore
const NOREF = joinpath(@__DIR__, "ref_nlopt")
const NOP = JSON.parsefile(joinpath(NOREF, "pydyn.json"))
const NOTH = Dict("growth" => [0.79, 0.355], "linear" => [0.78, 0.55])
const NOT = 40
nosay(f) = with_logger(f, NullLogger())
"The model of a file with replacements; `order` > 2 asks for the third derivatives."
function nomodel(name; order=2, edit=Pair{String,String}[], replicate=false)
    d = mktempdir()
    s = read(joinpath(NOREF, name * ".mod"), String)
    for (a, b) in edit
        @assert occursin(a, s) a
        s = replace(s, a => b)
    end
    write(joinpath(d, "m.mod"), s)
    m = nosay(() -> JDyn.load(joinpath(d, "m.mod"); output=order > 2 ? "third" : "second"))
    replicate && (m.matlab_options["replicate_dynare_bugs"] = true)
    m
end
noest(m, name; order=2, kw...) = nosay(() -> JDyn.Estimation(m; data=joinpath(NOREF, name * ".csv"), order=order, kw...))
nolik(e, th) = -NOC.nonlinear_filter_likelihood(e, th)[1]
const NOTREND = "observation_trends; c (g); y (g*rho); end;\n"
const NOHET = "heteroskedastic_shocks; var e; periods 1:4 16:25; scales 3 2; var u; periods 22:30; values 0; end;\n"

@testset "pydyn's likelihoods ($name, order $order)" for name in ("growth", "linear"), order in (2, 3)
    m, th = nomodel(name; order=order), NOTH[name]
    for ex in ("normal", "permanent"), f in ("nlkf", "gf", "gmf")
        e = noest(m, name; order=order, filter_algorithm=f, heteroskedastic_filter=true, heteroskedastic_expectations=ex)
        @test nolik(e, th) ≈ NOP["$name.$order.$ex.$f"] rtol = 1e-9
    end
    plain = noest(m, name; order=order, filter_algorithm="nlkf")
    @test nolik(plain, th) ≈ NOP["$name.$order.plain"] rtol = 1e-9
    for v in ("solution", "first_order")
        e = noest(m, name; order=order, filter_algorithm="nlkf", endogenous_prior=true, endogenous_prior_variances=v)
        @test JDyn.log_posterior(e, th) - JDyn.log_posterior(plain, th) ≈ NOP["$name.$order.prior.$v"] rtol = 1e-8
    end
end

"Exact log likelihood of linear.mod with the covariance matrix `Qs[t]` in period t (the initial state has that of `Q`); `Y` without the trend."
function noexact(th, Y, Qs, Q)
    rho, a = th
    gx = [rho 0; 0.3 a; rho+0.09 0.3a; 0.4rho-0.3 -a]
    gu = [1 0; 0 1; 1 0.3; 0.4 -0.5]
    H = Diagonal([0.01, 0.012] .^ 2)
    A, B, C, D = gx[1:2, :], gu[1:2, :], gx[3:4, :], gu[3:4, :]
    P = reshape((I(4) - kron(A, A)) \ vec(B * Q * B'), 2, 2)
    x, ll = zeros(2), 0.0
    for t in axes(Y, 2)
        F = C * P * C' + D * Qs[t] * D' + H
        cv = A * P * C' + B * Qs[t] * D'
        v = Y[:, t] - C * x
        ll -= 0.5 * (2 * log(2pi) + logdet(F) + v' * (F \ v))
        x, P = A * x + cv * (F \ v), A * P * A' + B * Qs[t] * B' - cv * (F \ cv')
        P = (P + P') / 2
    end
    ll
end
nodata(name) = permutedims(JDyn.load_data(joinpath(NOREF, name * ".csv"), ["c", "y"]))

@testset "the exact Kalman filter with trends and a covariance matrix per period" begin
    th = NOTH["linear"]
    Q = Matrix(Diagonal([0.02, 0.01] .^ 2))
    Qs = [copy(Q) for _ in 1:NOT]
    for t in 1:NOT
        Qs[t][1, 1] *= t <= 4 ? 9 : 16 <= t <= 25 ? 4 : 1
        22 <= t <= 30 && (Qs[t][2, 2] = 0)
    end
    Y = nodata("linear") .- [0.004, 0.004 * th[1]] * (1:NOT)'
    exact = noexact(th, Y, Qs, Q)
    m = nomodel("linear")
    for f in ("nlkf", "gf")
        @test nolik(noest(m, "linear"; filter_algorithm=f, heteroskedastic_filter=true), th) ≈ exact atol = 1e-6
    end
    @test nolik(noest(m, "linear"; filter_algorithm="nlkf"), th) ≈ noexact(th, Y, fill(Q, NOT), Q) atol = 1e-6
    # simulation filters: close to it, and unbiased up to their noise
    for (f, N, tol) in (("sis", 20000, 1.0), ("apf", 20000, 1.0), ("cpf", 2000, 0.5))
        @test nolik(noest(m, "linear"; filter_algorithm=f, number_of_particles=N, heteroskedastic_filter=true), th) ≈ exact atol = tol
    end
    @test nolik(noest(m, "linear"; filter_algorithm="enkf", enkf_members=2000, heteroskedastic_filter=true), th) ≈ exact atol = 0.1
end

@testset "what must give the same numbers" begin
    th = NOTH["growth"]
    # scales of one: bit for bit the likelihood without the option
    m = nomodel("growth"; edit=["scales 3 2" => "scales 1 1", "values 0" => "values 0.01"])
    for f in ("sis", "apf", "cpf", "gf", "gmf", "nlkf", "enkf")
        a, b = (nolik(noest(m, "growth"; filter_algorithm=f, number_of_particles=300, heteroskedastic_filter=h), th) for h in (false, true))
        @test a == b
    end
    # variances changed in all periods and expected by the agents: the model with these variances, but for the initial distribution, imposed here
    whole = NOHET => "heteroskedastic_shocks; var e; periods 1:$NOT; scales 3; end;\n"
    for order in (2, 3)
        a = noest(nomodel("growth"; order=order, edit=[whole]), "growth"; order=order, filter_algorithm="nlkf", heteroskedastic_filter=true, heteroskedastic_expectations="permanent")
        b = noest(nomodel("growth"; order=order, edit=["var e; stderr 0.02" => "var e; stderr 0.06"]), "growth"; order=order, filter_algorithm="nlkf")
        ra, rb = NOC.nonlinear_filter_likelihood(a, th)[3], NOC.nonlinear_filter_likelihood(b, th)[3]
        @test maximum(abs.(ra.path[1].constant .- ra.constant)) > 1e-5
        rb.StateVectorMean, rb.StateVectorVariance = ra.StateVectorMean, ra.StateVectorVariance
        Y = nodata("growth")
        for f in ("sis", "apf", "cpf", "gf", "gmf", "nlkf")
            po = NOC.ParticleOptions(; filter_algorithm=f, number_of_particles=300)
            x, y = (nosay(() -> NOC.NONLINEAR_FILTERS[f](r, Y, 1, po, NOC.JuliaStream(0)))[1] for r in (ra, rb))
            @test x ≈ y atol = 1e-8
        end
    end
    # one solution per different set of variances
    e = noest(nomodel("growth"), "growth"; filter_algorithm="nlkf", heteroskedastic_filter=true)
    @test length(unique(objectid, NOC.nonlinear_filter_likelihood(e, th)[3].path)) == 5
    # first_obs: the periods and the trends count from the first observation of the file, as with the Kalman filter
    m = nomodel("linear"; edit=["1:4 16:25; scales 3 2" => "16:25; scales 2"])
    kw = (first_obs=8, nobs=25, heteroskedastic_filter=true)
    k = nosay(() -> JDyn.Estimation(m; data=joinpath(NOREF, "linear.csv"), kw...))
    @test nolik(noest(m, "linear"; filter_algorithm="nlkf", kw...), NOTH["linear"]) ≈ JDyn.log_likelihood(k, NOTH["linear"]) atol = 1e-5
end

@testset "the endogenous prior of a linear model is the Kalman filter's" begin
    m, th = nomodel("linear"), NOTH["linear"]
    lin(; kw...) = nosay(() -> JDyn.Estimation(m; data=joinpath(NOREF, "linear.csv"), kw...))
    d = JDyn.log_posterior(lin(endogenous_prior=true), th) - JDyn.log_posterior(lin(), th)
    @test abs(d) > 1
    @test d ≈ NOP["linear.2.prior.solution"] rtol = 1e-9
    unit = nomodel("linear"; edit=["w=a*w(-1)+0.3*x(-1)+u" => "w=w(-1)+a*x(-1)+u"])
    e = noest(unit, "linear"; filter_algorithm="nlkf", endogenous_prior=true, nonlinear_filter_initialization=3)
    @test_throws "non-stationary" JDyn.log_posterior(e, th)
end

@testset "ensemble smoother" begin
    th = NOTH["linear"]
    m = nomodel("linear"; edit=["1:4 16:25; scales 3 2" => "16:25; scales 2"])
    k = nosay(() -> JDyn.Estimation(m; data=joinpath(NOREF, "linear.csv"), heteroskedastic_filter=true))
    exact = nosay(() -> JDyn.smooth(m; estimation=k, theta=th, data=joinpath(NOREF, "linear.csv")))
    for ex in ("normal", "permanent")
        s = NOC.enkf_smoother_result(noest(m, "linear"; filter_algorithm="enkf", enkf_members=3000, heteroskedastic_filter=true, heteroskedastic_expectations=ex), th)
        @test maximum(abs, (s.shocks[:, 1] .- exact.SmoothedShocks["e"]) ./ 0.02) < 0.15
        @test maximum(abs, s.shocks[22:30, 2]) < 1e-12                 # the shock that is switched off
        @test s.trend ≈ (1:NOT) * [0.004 0.004 * th[1]] rtol = 1e-12
        @test maximum(s.replay_gap) < 1e-3
        obs = s.smoothed[:, [m.ie["c"], m.ie["y"]]]
        @test obs .+ s.trend .+ s.measurement_errors ≈ permutedims(nodata("linear")) atol = 1e-10
    end
end

@testset "online sampler with the three options" begin
    th = NOTH["linear"]
    data = JDyn.load_data(joinpath(NOREF, "linear.csv"), ["c", "y"])
    g = 0.004 .* (1:NOT)
    # (12 periods: the measurement errors are small, and over the whole sample even 1500 particles collapse)
    est(m, Y; N=400, kw...) = nosay(() -> JDyn.Estimation(m; data=Y, nobs=12, posterior_sampling_method="online", posterior_sampler_options="'particles',$N", kw...))
    # the trend is removed
    a = est(nomodel("linear"; edit=[NOHET => "", "g*rho" => "g"]), data .+ g)
    b = est(nomodel("linear"; edit=[NOHET => "", NOTREND => ""]), data)
    @test JDyn.sample_smc(a).particles ≈ JDyn.sample_smc(b).particles atol = 1e-9
    # variances changed in all periods and expected: the model with these variances
    kw = (order=2, nonlinear_filter_initialization=3, initial_state_prior_std=1e-4)
    G = JDyn.load_data(joinpath(NOREF, "growth.csv"), ["c", "y"])
    het = nomodel("growth"; edit=[NOTREND => "", NOHET => "heteroskedastic_shocks; var e; periods 1:$NOT; scales 8; end;\n"])
    p(ex) = JDyn.sample_smc(est(het, G; heteroskedastic_filter=true, heteroskedastic_expectations=ex, kw...)).particles
    c = est(nomodel("growth"; edit=[NOTREND => "", NOHET => "", "var e; stderr 0.02" => "var e; stderr 0.16"]), G; kw...)
    @test p("permanent") ≈ JDyn.sample_smc(c).particles atol = 1e-9
    @test !isapprox(p("permanent"), p("normal"); atol=1e-9)
    # the first cloud is weighted by the endogenous prior
    d, e = (est(nomodel("linear"; edit=[NOHET => "", NOTREND => ""]), data; N=1500, endogenous_prior=x) for x in (false, true))
    @test JDyn.sample_smc(e).particles != JDyn.sample_smc(d).particles
end

@testset "messages, refusals, replicate_dynare_bugs" begin
    m, Y = nomodel("growth"), "growth"
    said(f) = (l = Test.TestLogger(min_level=Logging.Warn); with_logger(f, l); [r.message for r in l.logs if occursin("Dynare 7.2", string(r.message))])
    s = said(() -> JDyn.Estimation(nomodel("growth"); data=joinpath(NOREF, "growth.csv"), order=2, filter_algorithm="nlkf", heteroskedastic_filter=true, endogenous_prior=true))
    @test length(s) == 3
    @test_throws "must be \"normal\" or \"permanent\"" noest(m, Y; heteroskedastic_filter=true, heteroskedastic_expectations="rational")
    @test_throws "needs the option heteroskedastic_filter" noest(m, Y; heteroskedastic_expectations="permanent")
    @test_throws "prefilter" noest(m, Y; prefilter=1)
    r = nomodel("growth"; edit=[NOHET => ""], replicate=true)
    @test_throws "does not support trends" noest(r, Y; filter_algorithm="sis")
    r = nomodel("growth"; edit=[NOTREND => ""], replicate=true)
    @test_throws "only supported with the Kalman filter/smoother" noest(r, Y; filter_algorithm="sis", heteroskedastic_filter=true)
    r = nomodel("growth"; edit=[NOTREND => "", NOHET => ""], replicate=true)
    a, b = (noest(r, Y; filter_algorithm="sis", number_of_particles=300, endogenous_prior=x) for x in (true, false))
    @test JDyn.log_posterior(a, NOTH["growth"]) == JDyn.log_posterior(b, NOTH["growth"])
end

@testset "through dynare(), settings by MATLAB lines" begin
    d = mktempdir()
    cp(joinpath(NOREF, "growth.csv"), joinpath(d, "d.csv"))
    cmd = "options_.particle.heteroskedastic_expectations = 'permanent';\noptions_.particle.endogenous_prior_variances = 'first_order';\n" *
          "estimation(order=2, datafile='d.csv', nograph, filter_algorithm=nlkf, mode_compute=4, mh_replic=0, heteroskedastic_filter, endogenous_prior);\n"
    write(joinpath(d, "run.mod"), read(joinpath(NOREF, "growth.mod"), String) * cmd)
    ws = nosay(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "run.mod")), devnull))
    got = [ws.oo_.posterior_mode.parameters[k] for k in ("rho", "a")]
    e = noest(nomodel("growth"), "growth"; filter_algorithm="nlkf", mode_compute=4, heteroskedastic_filter=true, endogenous_prior=true,
              heteroskedastic_expectations="permanent", endogenous_prior_variances="first_order")
    @test got ≈ nosay(() -> JDyn.posterior_mode(e)).x atol = 1e-6
end
