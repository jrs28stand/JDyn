# The filters' OccBin solver (src/occbin_fast.jl, default mode) against `simulate`: regimes, rules, first periods and error codes for random shocks,
# initial states and guesses; and the two likelihoods with and without it.
using Test; include("common.jl")
using Random, LinearAlgebra
const JC = JDyn.JDynCore
const FREF = joinpath(@__DIR__, "ref_occbin")

function fast_against_simulate(ob, nshock; maxit=30, check_ahead=200, scale=1.0, guess=false, rng, S=3)
    f = JC._occ_fast(ob)
    codes = Dict{Int,Int}()
    n_bind = 0; worst = 0.0
    sim = Dict{Symbol,Any}(:periods => 3, :maxit => maxit, :check_ahead_periods => check_ahead)
    sd = [v > 0 ? sqrt(v) : 0.01 for v in diag(ob.model.Sigma_e)]
    for q in 1:nshock
        shock = scale * sd .* randn(rng, ob.n_exo)
        init = ob.Q * (scale * sd .* randn(rng, ob.n_exo)) + ob.P * (ob.Q * (scale * sd .* randn(rng, ob.n_exo)))
        g = nothing
        if guess
            one() = (d = rand(rng, 1:12); a = rand(rng, 1:4); rand(rng, Bool) ? ([1, 0], [1, 1 + d]) : ([0, 1, 0], [1, 1 + a, 1 + a + d]))
            g = [JC.OccRegime([rand(rng) < 0.3 ? ([0], [1]) : one() for _ in 1:ob.k]) for _ in 1:rand(rng, 1:S)]
        end
        shocks = zeros(S, ob.n_exo); shocks[1, :] = shock
        c1, r1 = JC._occ_solve(ob, shocks, init, sim; init_regime=g, whole_guess=false)          # the filters keep the window
        c2, r2 = try
            JC._fast_solve(f, shock, init, S, 3, check_ahead, maxit, g)
        catch e
            e isa JC._FastGiveUp || rethrow()      # a guess longer than the horizon: left to `simulate`
            continue
        end
        codes[c1] = get(codes, c1, 0) + 1
        c1 == c2 || return (false, codes, "codes $c1 and $c2 in draw $q")
        c1 == 0 || continue
        r1.regime_history == r2.regime_history || return (false, codes, "regimes in draw $q")
        n_bind += any(r1.regime_history[1][j][1] != [0] for j in 1:ob.k)
        for sp in 1:min(S, 3)
            T, R, C = r1.ss[sp]
            r = JC._fast_rule(f, r2.node[sp])
            T2 = zeros(size(T)); T2[:, f.sc] = r[:, 1:f.ns]
            worst = max(worst, maximum(abs, T2 - T) / max(1, maximum(abs, T)), maximum(abs, r[:, f.ns+1:end-1] - R) / max(1, maximum(abs, R)),
                        maximum(abs, r[:, end] - C) / max(1, maximum(abs, C)))
        end
        x = JC._fast_first(f, r2, shock)
        worst = max(worst, maximum(abs, x - (r1.piecewise[1, :] .- ob.ys)) / max(1, maximum(abs, x)), maximum(abs, r2.s1 - x[f.sc]))
    end
    (true, codes, (n_bind, worst))
end

@testset "the filters' solver against simulate: $name" for (name, scales) in (("occest_nkm", (1.0, 3.0)), ("occest_rbc", (1.0, 3.0)))
    m = load_copy(joinpath(FREF, name * ".mod"))
    ob = JC.Occbin(m)
    rng = MersenneTwister(1)
    for scale in scales, (maxit, ca, guess) in ((30, 200, false), (30, 200, true), (1, 200, true), (3, 20, false), (30, 6, true))
        ok, codes, info = fast_against_simulate(ob, 150; maxit=maxit, check_ahead=ca, scale=scale, guess=guess, rng=rng)
        ok || println((scale, maxit, ca, guess), " ", codes, " ", info)
        @test ok
        ok && @test info[2] < 1e-9
        ok && println(name, " ", (scale, maxit, ca, guess), ": codes ", sort(collect(codes)), ", binding ", info[1], ", largest difference ", info[2])
    end
end

@testset "both likelihoods with and without the fast solver: $case" for case in ("nkm", "nkms", "rbc")
    r = matread(joinpath(FREF, "occest_$(case)_lik.mat"))
    d = r["data"]; d = d isa AbstractVector ? reshape(Float64.(d), :, 1) : Matrix{Float64}(d)
    m = load_copy(joinpath(FREF, "occest_$case.mod"))
    for opts in (Dict{String,Any}(), Dict{String,Any}("filter_use_relaxation" => true, "likelihood_max_kalman_iterations" => 3),
                 # settings that only matter where guesses alternate or reach the limit: the fast solver leaves those periods to `simulate`
                 Dict{String,Any}("likelihood_periodic_solution" => true, "likelihood_check_ahead_periods" => 60, "likelihood_max_check_ahead_periods" => 60),
                 Dict{String,Any}("likelihood_periodic_solution" => true, "likelihood_check_ahead_periods" => 4, "likelihood_max_check_ahead_periods" => 6)), ivf in (false, true)
        est = with_logger(NullLogger()) do
            JDyn.Estimation(m; data=d, nobs=size(d, 1), first_obs=1, mode_compute=0, mh_replic=0, occbin=merge(opts, Dict("likelihood_inversion_filter" => ivf)))
        end
        X = r["X"]; X = X isa AbstractVector ? reshape(X, est.n, :) : size(X, 1) == est.n ? X : Matrix(X')
        for k in 1:size(X, 2), h in (0.0, 0.02)
            x = X[:, k] .* (1 .+ h .* sin.(1:est.n))
            a = JDyn.occbin_filter(est, x)
            JC._OCC_FAST[] = false
            b = try; JDyn.occbin_filter(est, x); finally; JC._OCC_FAST[] = true; end
            @test a.error_code == b.error_code && a.error_period == b.error_period
            b.error_code == 0 || continue
            @test isapprox(a.LIK, b.LIK; rtol=1e-11, atol=1e-8)
            if a isa JC.PKFResult
                @test maximum(abs, a.a0 - b.a0) < 1e-8 && maximum(maximum(abs, p - q) for (p, q) in zip(a.P0, b.P0)) < 1e-8
            else
                @test a.regime_history == b.regime_history && maximum(abs, a.filtered_errs - b.filtered_errs) < 1e-7
            end
        end
    end
end

# a regime search that cycles: Dynare simulates and updates once more under the most likely guess and stops, and the accepted path then differs from the updated state
@testset "the filter with a regime search that cycles" begin
    r = matread(joinpath(FREF, "occest_nkm_lik.mat"))
    d = Matrix{Float64}(r["data"])
    m = load_copy(joinpath(FREF, "occest_nkm.mod"))
    est_(data, kw...) = with_logger(NullLogger()) do
        JDyn.Estimation(m; data=data, nobs=size(data, 1), first_obs=1, mode_compute=0, mh_replic=0, occbin=Dict{String,Any}(kw...))
    end
    mean_ = sum(d; dims=1) ./ size(d, 1)
    sd = sqrt.(sum(abs2, d .- mean_; dims=1) ./ size(d, 1))
    ncyc, ncompared = 0, 0
    for q in 1:10
        data = d .* (0.8 + 0.06q) .+ 0.25 .* sd .* [1.4 * sin(12.9898 * i * q + 78.233 * j * i) for i in axes(d, 1), j in axes(d, 2)]
        est, strict = est_(data), est_(data, "filter_periodic_solution" => false)
        X = size(r["X"], 1) == est.n ? r["X"] : Matrix(r["X"]')
        x = X[:, 1+q%size(X, 2)]
        a = JDyn.occbin_filter(est, x)
        JC._OCC_FAST[] = false
        b, c = try; JDyn.occbin_filter(est, x), JDyn.occbin_filter(strict, x); finally; JC._OCC_FAST[] = true; end
        @test a.error_code == b.error_code && a.error_period == b.error_period
        b.error_code == 0 || continue
        ncompared += 1
        ncyc += c.error_code == 330
        @test isapprox(a.LIK, b.LIK; rtol=1e-7)
        @test maximum(abs, a.a0 - b.a0) < 1e-6 * (1 + maximum(abs, b.a0))
    end
    println("cycling searches: ", ncyc, " of ", ncompared, " data sets compared")
    @test ncyc >= 2
end
