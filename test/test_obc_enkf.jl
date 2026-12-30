# The ensemble Kalman filter and smoother (JDynCore/src/obc_enkf.jl, docs/OBC_ENKF.md): the port of pydyn's
# tests/test_enkf.py, plus equality with pydyn given its random draws (obc/filters/make_refs.py).
include(joinpath(@__DIR__, "obc", "filters", "common_filters.jl"))
using Statistics

const EDATA = [joinpath(@__DIR__, "ref_samplers", "est_nk_data.m"), joinpath(@__DIR__, "ref_dsge_var", "est_nk_miss.m")]
const LIN = load_copy(joinpath(FDIR, "est_nk.mod"); extra=EDATA)

# data (T x p, levels) of the linear model
const LIN_Y = let src = read(EDATA[1], String)
    cols = map(["yobs", "piobs", "robs"]) do v
        body = match(Regex("(?s)\\b$v\\s*=\\s*\\[(.*?)\\]"), src).captures[1]
        parse.(Float64, split(body, r"[\s;,]+"; keepempty=false))
    end
    reduce(hcat, cols)[1:60, :]
end

function lin_data(pattern)
    Y = copy(LIN_Y)
    rng = Xoshiro(5)
    if pattern == "gaps"
        Y[rand(rng, size(Y)...) .< 0.3] .= NaN
    elseif pattern == "whole"
        Y[11:18, :] .= NaN
    elseif pattern == "quarter"
        Y[[t for t in 1:60 if (t - 1) % 4 != 3], 2] .= NaN
    end
    Y
end

function lin_problem(pattern, me)
    Yd = lin_data(pattern)
    e = with_logger(() -> JDyn.Estimation(LIN; data=Yd, nobs=60, first_obs=1, mode_compute=0, mh_replic=0), NullLogger())
    th = copy(e.x0)
    th[findfirst(==("stderr yobs"), e.names)] = me ? 0.25 : 0.0
    ss = JDyn.state_space(e, th)
    G, R, Q = ss.G, ss.Hfull, ss.Q
    P0 = JDyn.lyapunov_symm(G, R * Q * R'; qz_criterium=e.options["qz_criterium"],
                            complex_threshold=e.options["lyapunov_complex_threshold"])[1]
    tr = JDyn.LinearTransition(G, R, P0, e.obs_decl)
    e, th, ss, tr, permutedims(Yd) .- ss.constant, P0
end

# the exact Kalman filter and Rauch-Tung-Striebel smoother of s_t = G s_{t-1} + R u_t, y_t = Z s_t + e_t
function kalman_exact(G, R, Q, H, P0, obs, Y)
    n, T = size(G, 1), size(Y, 2)
    a, P, ll = zeros(n), Matrix(P0), 0.0
    am, Pm, af, Pf = [], [], [], []
    for t in 1:T
        a, P = G * a, Symmetric(G * P * G' + R * Q * R')
        push!(am, a); push!(Pm, Matrix(P))
        o = findall(isfinite, view(Y, :, t))
        if !isempty(o)
            rows = obs[o]
            F = Symmetric(P[rows, rows] + H[o, o])
            v = Y[o, t] - a[rows]
            C = cholesky(F)
            ll -= 0.5 * (dot(v, C \ v) + logdet(C) + length(o) * log(2pi))
            K = P[:, rows] / C
            a, P = a + K * v, Matrix(P) - K * P[rows, :]
        end
        push!(af, a); push!(Pf, Matrix(P))
    end
    S = Vector{Vector{Float64}}(undef, T)
    r = zeros(n)
    S[T] = af[T]
    for t in T-1:-1:1
        J = Pf[t] * G' * pinv(Matrix(Symmetric(Pm[t+1])); rtol=1e-12)
        S[t] = af[t] + J * (S[t+1] - am[t+1])
    end
    ll, permutedims(reduce(hcat, S))
end

@testset "ensemble filter: the exact Kalman filter and smoother on a linear model" begin
    for pattern in ("full", "gaps", "whole", "quarter"), me in (true, false)
        e, th, ss, tr, Yd, P0 = lin_problem(pattern, me)
        exact, sm = kalman_exact(ss.G, ss.Hfull, ss.Q, ss.H, P0, e.obs_decl, Yd)
        @test JDyn.log_likelihood(e, th) ≈ exact atol = 1e-6
        for update in ("sqrt", "perturbed")
            s = JDyn.enkf_settings(Dict("members" => 30, "update" => update), "")
            res = JDyn.enkf_filter(tr, Yd, ss.H, ss.Q, s; store=true)
            Xs = JDyn.enkf_smoother(res)[1]
            V = permutedims(reduce(hcat, [vec(mean(x; dims=2)) for x in Xs]))
            println("  $pattern me=$me $update: filter ", abs(-res.LIK - exact), ", smoother ", maximum(abs.(V .- sm)))
            @test -res.LIK ≈ exact atol = 1e-6
            @test V ≈ sm atol = 1e-6
        end
    end
    e, th, ss, tr, Yd = lin_problem("gaps", true)
    exact = JDyn.log_likelihood(e, th)
    rmse(N) = sqrt(mean((-JDyn.enkf_filter(tr, Yd, ss.H, ss.Q, JDyn.enkf_settings(Dict("members" => N, "orthogonal" => false,
                                                                                       "seed" => k), "")).LIK - exact)^2 for k in 0:2))
    small, large = rmse(100), rmse(4000)
    @test large < 0.6 * small && large < 1.0
    Yd[:, 21] .= NaN
    res = JDyn.enkf_filter(tr, Yd, ss.H, ss.Q, JDyn.enkf_settings(Dict("members" => 30), ""))
    @test res.lik[21] == 0 && res.filtered[21, :] == res.predicted[21, :]
    imp = JDyn.enkf_filter(tr, Yd, ss.H + 0.01I, ss.Q, JDyn.enkf_settings(Dict("members" => 1000, "density" => "importance"), ""))
    base = JDyn.enkf_filter(tr, Yd, ss.H + 0.01I, ss.Q, JDyn.enkf_settings(Dict("members" => 30), ""))
    @test imp.LIK ≈ base.LIK atol = 0.5
end

@testset "ensemble filter: singular forecast covariance and bad settings" begin
    tr = JDyn.LinearTransition(Matrix(0.5I, 2, 2), ones(2, 1), ones(2, 2), [1, 2])
    Y = zeros(2, 5)
    s = JDyn.enkf_settings(Dict{String,Any}(), "")
    @test_throws JDyn.EnKFError JDyn.enkf_filter(tr, Y, zeros(2, 2), ones(1, 1), s)
    @test isfinite(JDyn.enkf_filter(tr, Y, Matrix(0.1I, 2, 2), ones(1, 1), s).LIK)
    for bad in ("members" => 1, "update" => "x", "draws" => "x", "density" => "x", "nothing" => 1, "max_failures" => 2)
        @test_throws ArgumentError JDyn.enkf_settings(Dict{String,Any}(bad), "")
    end
end

@testset "ensemble filter: equal to pydyn given the same draws, $tag" for (tag, kw, gaps) in
        (("enkf_o1", (obc_formulation="lcp",), false), ("enkf_o2", (obc_order=2, obc_formulation="lcp"), true),
         ("enkf_o1_regime", (obc_formulation="regime",), false),
         ("enkf_o1_perturbed", (obc_formulation="lcp", obc_enkf_update="perturbed"), true),
         ("enkf_o1_unbiased", (obc_formulation="lcp", obc_enkf_unbiased=true, obc_enkf_clip=3.0, obc_enkf_burnin=5), false),
         ("enkf_o2_importance", (obc_order=2, obc_formulation="lcp", obc_enkf_density="importance", obc_enkf_guided_start=false), false),
         ("enkf_occbin", (obc_method="occbin",), false))
    e, th = nkm_est(30; data=gaps ? Matrix{Float64}(NKMREF["gaps"]) : NKMDATA,
                    merge((obc_filter="enkf", obc_method="news", obc_enkf_members=60), kw)...)
    s = JDyn.obc_settings(e).sim
    s.draws = same_start(enkf_injected(NKMREF["enkf_draws_o$(s.order)"], length(e.model.exo_names), length(e.varobs)), JDyn._sim_problem(e, th)[1])
    r = NKMREF[tag]
    res = JDyn.occbin_filter(e, th)
    sm = JDyn.enkf_smoother_result(e, th)
    @test -res.LIK ≈ r["loglik"] atol = 1e-6
    @test res.lik ≈ vec(r["lik"]) atol = 1e-6
    for (mine, theirs) in ((sm.smoothed, "smoothed"), (sm.shocks, "shocks"), (sm.smoothed_std, "std"), (sm.updated, "updated"),
                           (sm.filtered, "predicted"))
        @test mine ≈ r[theirs] atol = 1e-6
    end
    @test sm.replay_gap ≈ vec(r["gap"]) atol = 1e-6
end

const ENKF = (obc_filter="enkf", obc_method="news")

@testset "ensemble filter: OccBin estimation" begin
    e, th = nkm_est(120; me=0.0, ENKF...)
    a = JDyn.log_likelihood(e, th)
    @test a == JDyn.log_likelihood(e, th)
    res = JDyn.obc_filter_result(e)
    @test res.failed_members == 0 && 0.1 < mean(res.binding_share) < 0.5
    p, _ = nkm_est(120; me=0.0)
    q = JDyn.log_likelihood(p, th)
    println("  ensemble $a, piecewise Kalman $q")
    @test abs(a - q) < 15
    b, _ = nkm_est(120; me=0.0, obc_enkf_members=1500, ENKF...)
    t2 = th .* 1.03
    d1, d2 = JDyn.log_likelihood(e, t2) - a, JDyn.log_likelihood(b, t2) - JDyn.log_likelihood(b, th)
    println("  difference between parameter vectors: $d1 (default members), $d2 (1500)")
    @test d1 ≈ d2 atol = 0.5
    @test JDyn.log_posterior(e, th) ≈ a + JDyn.log_prior(e, th)
    @test sum(JDyn.log_likelihood_contributions(e, th)) ≈ a
    # far from the bound. In the first 30 periods up to 4% of the members still reach it, which is worth -0.10 (sd 0.05 over
    # 20 seeds, the same at 400 and 1500 members; pydyn: -0.10, sd 0.05, so its tolerance of 0.05 holds for seed 0 only)
    p, th = nkm_est(30; me=0.0)
    e, _ = nkm_est(30; me=0.0, ENKF...)
    @test JDyn.log_likelihood(e, th) ≈ JDyn.log_likelihood(p, th) atol = 0.3
    @test maximum(JDyn.obc_filter_result(e).binding_share) < 0.05
    # with half the shock sizes (almost) no member binds: the Kalman filter, up to the sampling error of the initial ensemble
    half = [startswith(n, "sig") ? v / 2 : v for (n, v) in zip(p.names, th)]
    e, _ = nkm_est(30; me=0.0, obc_enkf_members=4000, ENKF...)
    @test JDyn.log_likelihood(e, half) ≈ JDyn.log_likelihood(p, half) atol = 0.05
    @test maximum(JDyn.obc_filter_result(e).binding_share) < 0.002          # 3 of 4,000 members at most
    # OccBin's own solver gives the members the news solver gives them
    a_, th = nkm_est(45; me=0.0, obc_filter="enkf", obc_enkf_members=40)
    b_, _ = nkm_est(45; me=0.0, obc_enkf_members=40, ENKF...)
    @test JDyn.obc_settings(a_).method == :occbin
    @test JDyn.log_likelihood(a_, th) ≈ JDyn.log_likelihood(b_, th) atol = 1e-6
    @test sum(JDyn.obc_filter_result(a_).binding_share) > 0
end

@testset "ensemble filter: missing data, smoother, variants" begin
    data = copy(NKMDATA)
    data[1:4:end, 1] .= NaN
    data[51:53, :] .= NaN
    e, th = nkm_est(120; data=data, me=0.0, obc_enkf_members=200, ENKF...)
    @test isfinite(JDyn.log_likelihood(e, th))
    sm = JDyn.enkf_smoother_result(e, th)
    miss = isnan.(data[1:120, :])
    fit = data[1:120, :] .- sm.ys[e.obs_decl]' .- sm.smoothed[:, e.obs_decl]
    @test maximum(abs.(fit[.!miss])) < 1e-6
    @test all(>(0), sm.smoothed_std[:, e.obs_decl][miss])
    @test size(sm.shocks) == (120, 3) && size(sm.piecewise) == size(sm.smoothed)
    @test maximum(abs.(sm.piecewise .- sm.ys' .- sm.smoothed)) < 0.1
    for kw in ((obc_order=2,), (obc_order=2, obc_formulation="lcp", obc_enkf_update="perturbed"),
               (obc_enkf_rotation=true,), (obc_enkf_burnin=10,), (obc_enkf_draws="sobol",), (obc_enkf_draws="random",))
        e, th = nkm_est(60; me=0.0, obc_enkf_members=100, ENKF..., kw...)
        @test isfinite(JDyn.log_likelihood(e, th))
    end
    # no magnification of rounding by the orthogonal draws
    for order in (1, 2)
        e, th = nkm_est(120; me=0.0, obc_enkf_members=64, obc_order=order, obc_enkf_max_failures=0.5, ENKF...)
        a = JDyn.log_likelihood(e, th)
        @test abs(JDyn.log_likelihood(e, th .* (1 + 1e-9)) - a) < 1e-4
    end
    e, th = nkm_est(60; me=0.0, obc_enkf_members=100, ENKF...)
    f, _ = nkm_est(60; me=0.0, obc_enkf_members=100, obc_enkf_clip=50.0, ENKF...)
    a = JDyn.log_likelihood(e, th)
    @test isapprox(JDyn.log_likelihood(f, th), a; rtol=1e-12)          # `clip` runs the general code, which sums in another order
    JDyn.JDynCore._SF_LEAN[] = false
    try
        @test JDyn.log_likelihood(f, th) == JDyn.log_likelihood(e, th)
    finally
        JDyn.JDynCore._SF_LEAN[] = true
    end
end

@testset "ensemble filter: threads give the same numbers" begin
    for kw in ((obc_order=2, obc_formulation="regime"), (obc_formulation="lcp", obc_enkf_density="importance"))
        v = map((1, 4)) do n
            e, th = nkm_est(60; obc_enkf_members=600, obc_enkf_threads=n, ENKF..., kw...)
            JDyn.log_likelihood(e, th)
        end
        @test v[1] == v[2]
    end
end

@testset "ensemble filter: options and refusals" begin
    for (kw, word) in (((obc_enkf_members=100,), "obc_enkf_members"), ((obc_order=2,), "obc_order"),
                       (merge(ENKF, (obc_order=3,)), "obc_order"), ((obc_filter="other",), "obc_filter"),
                       (merge(ENKF, (obc_enkf_nothing=1,)), "obc_enkf_nothing"))
        m = errmsg(() -> nkm_est(60; kw...))
        println("  ", m)
        @test occursin(word, m)
    end
    lines = "options_.occbin.obc_filter = 'enkf';\noptions_.occbin.obc_method = 'news';\n" *
            "options_.occbin.obc_enkf_members = 64;\noptions_.occbin.obc_order = 2;\n"
    n, th = nkm_est(60; me=0.0, model=with_native(lines))
    s = JDyn.obc_settings(n).sim
    @test s.filter == :enkf && s.enkf.members == 64 && s.order == 2
    @test isfinite(JDyn.log_likelihood(n, th))
end

@testset "filter_algorithm = enkf: smooth second-order model" begin
    r = matread(joinpath(FDIR, "rbc.mat"))
    nl = joinpath(@__DIR__, "ref_nonlinear", "nl_rbc.mod")
    m = load_copy(nl; extra=[joinpath(@__DIR__, "ref_nonlinear", "nl_rbc_data.m")])
    Y = Matrix{Float64}(r["Y"])
    th = vec(Float64.(r["theta"]))
    mk(; kw...) = with_logger(NullLogger()) do
        JDyn.Estimation(m; data=Y, nobs=30, first_obs=1, order=2, mode_compute=0, mh_replic=0, filter_algorithm="enkf", kw...)
    end
    e = mk(; enkf_members=60)
    a = JDyn.log_likelihood(e, th)
    @test a == JDyn.log_likelihood(e, th)
    LIK, lik, _ = JDyn.nonlinear_filter_likelihood(e, th)
    @test -LIK ≈ a && sum(JDyn.log_likelihood_contributions(e, th)) ≈ a
    Q, H = JDyn.covariances(e, th)
    tr, Yd, H, Q, ys = JDyn._sim_smooth_problem(e, th, Q, H)
    s = JDyn.enkf_settings(Dict{String,Any}("members" => 60), "")
    res = JDyn.enkf_filter(tr, Yd, H, Q, s; store=true, draws=same_start(enkf_injected(r["draws"], length(m.exo_names), length(e.varobs)), tr))
    println("  smooth model: pydyn ", r["loglik"], ", with its draws ", -res.LIK, ", own draws ", a)
    @test -res.LIK ≈ r["loglik"] atol = 1e-6
    res.ys = ys
    sm = JDyn._sim_smooth(res, e.obs_decl)
    @test sm.smoothed ≈ r["smoothed"] atol = 1e-6
    @test sm.shocks ≈ r["shocks"] atol = 1e-6
    f = mk(; enkf_members=100)
    @test isfinite(JDyn.log_likelihood(f, th)) && JDyn.log_likelihood_contributions(f, th)[8] == 0
    @test isfinite(sum(JDyn.enkf_smoother_result(f, th).smoothed))
    @test occursin("enkf_members", errmsg(() -> mk(; filter_algorithm="sis", enkf_members=10)))
    # the .mod file routes: estimation(..., filter_algorithm=enkf) and options_.particle.enkf
    for (pre, extra) in (("", "filter_algorithm=enkf, "), ("options_.particle.enkf = true;\n", ""))
        d = mktempdir()
        src = replace(read(nl, String), "estimation(order=2, " => pre * "estimation(" * extra * "order=2, ")
        cp(joinpath(@__DIR__, "ref_nonlinear", "nl_rbc_data.m"), joinpath(d, "nl_rbc_data.m"))
        write(joinpath(d, "run.mod"), src)
        r = with_logger(() -> dynare(joinpath(d, "run.mod")), NullLogger())
        @test haskey(r.oo_, "posterior_mode")
    end
end

@testset "ensemble filter: simulation lines of the file are used" begin
    lines = "options_.occbin.obc_filter = 'enkf';\noptions_.occbin.obc_method = 'news';\n" *
            "options_.occbin.obc_linearisation = 'rss';\noptions_.occbin.obc_order = 2;\noptions_.occbin.obc_enkf_members = 64;\n"
    n, th = nkm_est(30; model=with_native(lines))
    @test JDyn.obc_settings(n).sim.news[:linearisation] == :rss
    @test isfinite(JDyn.log_likelihood(n, th))
end

@testset "the time limit goes with a result that is completed later" begin
    C = JDyn.JDynCore
    old = C.REGIME_MILP_TIME_LIMIT[]
    @test C._with_milp_limit(() -> C.REGIME_MILP_TIME_LIMIT[], 0.0) == 0.0
    @test C.REGIME_MILP_TIME_LIMIT[] == old
    @test occursin("was not run", C._cut_short("the integer programme", 0.0)) && occursin("cut short", C._cut_short("the integer programme", 2.0))
end
