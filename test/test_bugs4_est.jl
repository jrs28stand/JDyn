# The Dynare 7.2 bugs approved on 23 December 2026 for estimation, forecasts and moments (inv-gamma2-shifted, diffuse-corr-me-double-h,
# forecast-exo-det-order2-rows, simulated-moments-me-columns, stale-sigma-e-diagonal, reloaded-moments-old-drop): the corrected values; Dynare's own, under
# replicate_dynare_bugs, are compared with Octave's in test_dynare_review.jl (test/review/{est,sol}/refs.mat). And the places where Dynare stops and JDyn runs
# (DYNARE_STOPS): each file against one with the same solution that Dynare runs (also in refs.mat).
using JDyn, Test, Logging, LinearAlgebra, Random
import JDyn.JDynCore
const JC4 = JDynCore

const B4_DIR = joinpath(@__DIR__, "review")
function b4_copy(area, name)
    src, work = joinpath(B4_DIR, area), mktempdir()
    foreach(f -> cp(joinpath(src, f), joinpath(work, f)), filter(f -> !endswith(f, ".mat") && (!endswith(f, ".mod") || f == name * ".mod"), readdir(src)))
    work
end
"The workspace and the ids of the bugs that the run reached."
function b4_run(area, name; rep=false, work=b4_copy(area, name), kw...)
    ws = with_logger(NullLogger()) do
        redirect_stdout(devnull) do
            cd(() -> JDyn.dynare(name * ".mod"; plots=false, random=:octave, replicate_dynare_bugs=rep, kw...), work)
        end
    end
    ws, JC4.dynare_bugs_warned()
end
b4_flat(x::JDyn.MStruct, p="", o=Dict{String,Vector{Float64}}()) = (for k in keys(x)
        v = x[k]
        v isa JDyn.MStruct ? b4_flat(v, p * k * ".", o) : v isa Real ? (o[p*k] = [Float64(v)]) : v isa AbstractArray{<:Real} ? (o[p*k] = Float64.(vec(collect(v)))) : nothing
    end; o)
"The numeric fields both have, but for those named, that differ."
function b4_differ(a, b; skip=r"^$", tol=1e-8)
    A, B = b4_flat(a.oo_), b4_flat(b.oo_)
    names = [k for k in keys(A) if haskey(B, k) && !occursin(skip, k)]
    @test length(names) >= 8
    filter(names) do k
        x, y = A[k], B[k]
        length(x) == length(y) && isfinite.(x) == isfinite.(y) || return true
        f = isfinite.(x)
        any(f) && maximum(abs.(x[f] .- y[f])) > tol * max(1e-3, maximum(abs.(x[f])))
    end
end

@testset "inv-gamma2-shifted" begin
    # x - lb ~ IG2(s, nu): mean s/(nu-2), variance 2 mean^2/(nu-4)
    moments(mu, sd, lb; kw...) = ((s, nu) = JC4.inverse_gamma_specification(mu, sd^2, lb, 2; kw...); m = s / (nu - 2); [lb + m, m * sqrt(2 / (nu - 4))])
    JC4.reset_dynare_bug_warnings!()
    @test moments(0.6, 0.1, 0.0) ≈ [0.6, 0.1]
    @test isempty(JC4.dynare_bugs_warned())
    @test moments(0.6, 0.1, 0.4) ≈ [0.6, 0.1]
    @test moments(0.6, 0.1, 0.4; replicate_dynare_bugs=true) ≈ [1.0, 0.3]
    @test moments(0.6, 0.1, -0.4) ≈ [0.6, 0.1]
    @test JC4.inverse_gamma_specification(0.6, 0.01, 0.4, 1) == JC4.inverse_gamma_specification(0.6, 0.01, 0.4, 1; replicate_dynare_bugs=true)
    # the density: its mean by quadrature
    p = JC4.Prior([6], [0.6], [0.1], [0.4])
    g = 0.4 .+ (0.0005:0.001:20)
    d = [exp(JC4.logpdf(p, [x])) for x in g]
    @test sum(d) * 0.001 ≈ 1 atol = 1e-6
    @test sum(d .* g) * 0.001 ≈ 0.6 atol = 1e-6
    ws, ids = b4_run("est", "l03_ig2_shift")
    @test "inv-gamma2-shifted" in ids
    @test isempty(setdiff(["fp", "ra"], keys(ws.oo_.posterior_mode.parameters)))
end

@testset "diffuse-corr-me-double-h" begin
    lik(name, algo, rep) = begin
        m = with_logger(() -> JDyn.load(joinpath(b4_copy("est", name), name * ".mod")), NullLogger())
        m.matlab_options["replicate_dynare_bugs"] = rep
        e = JC4.Estimation(m; statement=1, kalman_algo=algo)
        with_logger(() -> JC4.log_likelihood(e, e.x0), NullLogger())
    end
    for name in ("l01_rw_corr_me0", "l01_rw_corr_me3_miss")
        exact = lik(name, 4, false)
        for algo in (0, 3)
            @test lik(name, algo, false) ≈ exact rtol = 1e-12
            @test abs(lik(name, algo, true) - exact) > 0.1
        end
        @test lik(name, 4, true) ≈ exact rtol = 1e-12
    end
    # the filter with a matrix Z is the ordinary one when Z selects rows
    m = with_logger(() -> JDyn.load(joinpath(b4_copy("est", "l02_plain_corr"), "l02_plain_corr.mod")), NullLogger())
    s = JC4.first_order(m)
    r = 1:m.n_endo
    T, QQ = Matrix(s.G), Matrix(s.H) * m.Sigma_e * Matrix(s.H)'
    z = [m.ie[v] for v in m.varobs]
    Z = zeros(length(z), m.n_endo); foreach(i -> Z[i, z[i]] = 1, eachindex(z))
    H = JC4.me_H(m, m.varobs)
    P = JC4.lyapunov_symm(T, QQ)[1]
    Y = [sin(3i + t^2 / 7) for i in 1:length(z), t in 1:40]
    di = [t % 7 == 0 ? Int[] : t % 5 == 0 ? [2] : [1, 2] for t in 1:40]
    for kw in ((;), (data_index=di, no_more_missing=36))
        a = JC4.kalman_filter(Y, zeros(m.n_endo), P, T, QQ, H, z; kw...)
        b = JC4.kalman_filter_zmatrix(Y, zeros(m.n_endo), P, T, QQ, H, Z; kw...)
        @test a[1] ≈ b[1] rtol = 1e-12
        @test a[2] ≈ b[2] rtol = 1e-10
    end
end

@testset "forecast-exo-det-order2-rows" begin
    ws, ids = b4_run("sol", "sd2_fc_det2")                            # forecast z y;
    ref, ids0 = b4_run("sol", "sd2_fc_det2a")                         # every variable in declaration order: Dynare is right
    @test "forecast-exo-det-order2-rows" in ids && !("forecast-exo-det-order2-rows" in ids0)
    bug, _ = b4_run("sol", "sd2_fc_det2"; rep=true)
    for v in ("y", "z")
        @test ws.oo_.forecast.Mean[v] ≈ ref.oo_.forecast.Mean[v] rtol = 1e-12
        @test ws.oo_.forecast.HPDinf[v] ≈ bug.oo_.forecast.HPDinf[v] rtol = 1e-12
    end
    @test bug.oo_.forecast.Mean.z ≈ ref.oo_.forecast.Mean.y rtol = 1e-12            # the first declared variable
    @test bug.oo_.forecast.Mean.y ≈ ref.oo_.forecast.Mean.c rtol = 1e-12            # the second
end

@testset "simulated-moments-me-columns" begin
    ws, ids = b4_run("sol", "sd1_sim_me")
    @test "simulated-moments-me-columns" in ids
    @test size(ws.oo_.variance_decomposition_ME) == (2, 3)
    @test ws.oo_.variance_decomposition_ME[2, 3] == 0                                # c has no measurement error
    @test ws.oo_.variance_decomposition_ME[2, 1:2] ≈ ws.oo_.variance_decomposition[2, :] rtol = 1e-12
    bug, _ = b4_run("sol", "sd1_sim_me"; rep=true)
    @test !haskey(bug.oo_, "variance_decomposition_ME")
    @test bug.oo_.var ≈ ws.oo_.var
    _, ids = b4_run("sol", "sd1_sim_meall")
    @test !("simulated-moments-me-columns" in ids)
    # a long simulation: the shares of the population
    m = ws.model
    vl = ["y", "c"]
    sim = with_logger(() -> JC4.stoch_simul_moments(m; order=1, periods=200_000, drop=100, var_list=vl), NullLogger())
    th = JC4.theoretical_moments(m; order=1, periods=0, var_list=vl)
    @test sim.variance_decomposition_me ≈ th.variance_decomposition_me atol = 2
    @test th.variance_decomposition_me[1, 3] > 5
end

@testset "stale-sigma-e-diagonal" begin
    ws, ids = b4_run("sol", "sd14_stale")
    ref, ids0 = b4_run("sol", "sd14_block")                           # the covariance declared in the shocks block
    @test "stale-sigma-e-diagonal" in ids && !("stale-sigma-e-diagonal" in ids0)
    @test ws.oo_.conditional_variance_decomposition ≈ ref.oo_.conditional_variance_decomposition rtol = 1e-12
    bug, _ = b4_run("sol", "sd14_stale"; rep=true)
    @test !isapprox(bug.oo_.conditional_variance_decomposition, ref.oo_.conditional_variance_decomposition; rtol=1e-2)
    @test ws.oo_.f == 1 && ref.oo_.f == 0 && ws.M_.sigma_e_is_diagonal == true && ref.M_.sigma_e_is_diagonal == false
    set, ids = b4_run("sol", "sd14_flag"; rep=true)                   # a MATLAB line may set the flag
    @test isempty(ids)
    @test set.oo_.conditional_variance_decomposition ≈ ref.oo_.conditional_variance_decomposition rtol = 1e-12
    # estimation of structural parameters only, with `var ea, eu = 0.03;`
    est, ids = b4_run("est", "s14_cov_est")
    @test "stale-sigma-e-diagonal" in ids && "check-calibrated-covariances-no-correlation" in ids
    rho = est.M_.Sigma_e[1, 2] / sqrt(est.M_.Sigma_e[1, 1] * est.M_.Sigma_e[2, 2])
    @test rho ≈ 0.5
    @test !isdiag(est.M_.Sigma_e)
end

@testset "reloaded-moments-old-drop" begin
    MAT = Base.require(JC4, :MAT)
    draws(work, name) = MAT.matread(joinpath(work, name, "metropolis", name * "_posterior_draws1.mat"))
    chain(work, name) = MAT.matread(joinpath(work, name, "metropolis", name * "_mh1_blck1.mat"))["x2"]
    inside(D, X) = all(x -> any(i -> X[i, :] == vec(x), axes(X, 1)), D["pdraws"][:, 1])
    for (drop, rep, marked) in ((0.6, false, true), (0.6, false, false), (0.6, true, true), (0.3, false, true), (0.3, true, false))
        work = b4_copy("est", "p42_runs")
        b4_run("est", "p42_runs"; work=work, rep=rep, extra_args=["-DRUN=1", "-DDROP=0"])
        D1 = draws(work, "p42_runs"); X = chain(work, "p42_runs")
        @test size(D1["pdraws"], 1) == 70 && inside(D1, X[31:end, :])
        if !marked                                                    # as Dynare writes the file
            f = joinpath(work, "p42_runs", "metropolis", "p42_runs_posterior_draws1.mat"); t = mtime(f)
            delete!(D1, "mh_drop"); MAT.matwrite(f, D1)
            @test mtime(f) >= t
        end
        ws, ids = b4_run("est", "p42_runs"; work=work, rep=rep, extra_args=["-DRUN=2", "-DDROP=$drop"])
        D2 = draws(work, "p42_runs")
        @test ("reloaded-moments-old-drop" in ids) == (drop != 0.3)
        if drop == 0.6 && !rep
            @test size(D2["pdraws"], 1) == 40 && inside(D2, X[61:end, :])
        else
            @test D2["pdraws"][:, 1] == D1["pdraws"][:, 1]
        end
        @test isfinite(ws.oo_.PosteriorTheoreticalMoments.dsge.covariance.Mean.yo.yo)
    end
    # more sub-draws than stored: Dynare stops
    ws, ids = b4_run("est", "p42_d")
    @test "reloaded-moments-old-drop" in ids && isfinite(ws.oo_.PosteriorTheoreticalMoments.dsge.covariance.Mean.yo.yo)
    @test_throws JC4.EstimationError b4_run("est", "p42_d"; rep=true)
end

@testset "places where Dynare stops" begin
    ids = first.(JC4.DYNARE_STOPS)
    solver = r"^dr\.(eigval|state_var|g_|Gy|gx|sdim|edim)|optimization_info|^exo_det_steady_state$"
    for (id, area, name, same) in (("forecast-missing-state-var", "sol", "sd10_fc_k1", "sd10_fc_std"), ("forecast-missing-state-var", "sol", "sd10_fc_aim", "sd10_fc_std"),
                                   ("forecast-linear-order2", "est", "p27_fc_linear2", "p27_fc_linear1"), ("cvd-nonstationary-only", "sol", "sd3_cvd_nonstat", "sd3_cvd_nonstat_np"),
                                   ("shock-decomposition-first-order2", "est", "m28_shd_back", "m28_shd_back1"), ("smoother-uncertainty-corr-me", "est", "l02_su_corr", "l02_su_corr1"),
                                   ("smoother-uncertainty-corr-me", "est", "l02_redux_corr2u", "l02_redux_corr1u"), ("osr-analytic-no-hessian", "sol", "sd6_osr_analytic", "sd6_osr_linear"),
                                   ("discretionary-varexo-det", "sol", "m33_disc_det", "m33_disc_nodet"))
        @test id in ids
        @testset "$name, replicate_dynare_bugs=$rep" for rep in (false, true)
            @test b4_differ(b4_run(area, name; rep=rep)[1], b4_run(area, same; rep=rep)[1]; skip=solver) == String[]
        end
    end
    # a purely forward model (Dynare stops at order 1 too: 'lags' undefined): every variable is a function of the shocks of its period
    for rep in (false, true)
        ws, _ = b4_run("est", "m28_shd_forw"; rep=rep)
        z = ws.oo_.shock_decomposition
        m = ws.model
        @test size(z, 1) == 3 && size(z, 2) == 4
        @test z[:, end, :] ≈ dropdims(sum(z[:, 1:end-1, :]; dims=2); dims=2) atol = 1e-10
        @test maximum(abs, z[:, 3, :]) < 1e-10                          # no initial conditions
        # y = a*y(+1) + 0.1*y(+1)^2 + e and p = b*p(+1) + 0.3*y + u: y = e, p = 0.3*e + u at first order; yo = y + 0.3 and p are the data
        @test maximum(abs, z[1, 2, :]) < 1e-10
        @test z[2, 1, :] ≈ 0.3 .* z[1, 1, :] atol = 1e-10
        d = JC4.read_m_data(joinpath(B4_DIR, "est", "d.m"))
        @test z[1, 1, :] ≈ d["yo"] .- 0.3 atol = 1e-8
        @test z[2, end, :] ≈ d["p"] atol = 1e-8
    end
end

@testset "stale-sigma-e-diagonal: a copy of M_ handed to stoch_simul" begin
    work = b4_copy("sol", "sd14_stale")
    f = joinpath(work, "sd14_stale.mod")
    src = read(f, String)
    write(f, src * "\nM2=M_; M2.sigma_e_is_diagonal=false; [info,oo2]=stoch_simul(M2,options_,oo_,{'y';'c';'z'}); oo_.k=oo2.conditional_variance_decomposition; oo_.f2=M_.sigma_e_is_diagonal;\n")
    ws, _ = b4_run("sol", "sd14_stale"; rep=true, work=work)
    ref, _ = b4_run("sol", "sd14_block"; rep=true)
    @test ws.oo_.k ≈ ref.oo_.conditional_variance_decomposition rtol = 1e-12
    @test ws.oo_.f2 == 1 && !isapprox(ws.oo_.conditional_variance_decomposition, ws.oo_.k; rtol=1e-2)
end

@testset "pydyn's review cases, user's mode (test/review/pydyn_est)" begin
    # a chain reloaded with the same mh_drop uses the stored sub-draws; with another one it draws anew
    same, ids = b4_run("pydyn_est", "reload_same")
    @test !("reloaded-moments-old-drop" in ids)
    rep, _ = b4_run("pydyn_est", "reload_same"; rep=true)
    @test same.oo_.PosteriorTheoreticalMoments.dsge.covariance.Mean.x.x ≈ rep.oo_.PosteriorTheoreticalMoments.dsge.covariance.Mean.x.x rtol = 1e-6
    _, ids = b4_run("pydyn_est", "reload_drop")
    @test "reloaded-moments-old-drop" in ids
    # p has no measurement error: its ordinary decomposition and 0 (pydyn's values; x's are Dynare's with x as the only observed variable)
    ws, _ = b4_run("pydyn_est", "b_me")
    @test ws.oo_.variance_decomposition_ME ≈ [9.51756753349469 71.13942835770067 14.896462226244655; 0.2591486707770103 100.30778816288874 0.0] rtol = 1e-7
    # no code of Dynare reads updated_covariance: accepted with a message
    ws, _ = b4_run("pydyn_est", "updcov")
    @test any(w -> occursin("updated_covariance): the option has no effect", w), ws.model.warned)
    # a trend with an estimated parameter has no analytic score
    work = b4_copy("pydyn_est", "ad_trend")
    f = joinpath(work, "ad_trend.mod")
    write(f, replace(read(f, String), "y (0.01)" => "y (a/100)"))
    @test_throws JC4.AnalyticDerivationError b4_run("pydyn_est", "ad_trend"; work=work)
    # estim_params_ may only be emptied
    work = b4_copy("pydyn_est", "empty_estim")
    f = joinpath(work, "empty_estim.mod")
    write(f, replace(read(f, String), "estim_params_=[];" => "estim_params_=3;"))
    @test_throws "replacing the global estim_params_" b4_run("pydyn_est", "empty_estim"; work=work)
end

@testset "mh-posterior-variance-parts" begin
    rng = Xoshiro(5); X = randn(rng, 2, 50, 3) .+ reshape([0.0, 2.0], 2, 1, 1)                  # two chains around different means
    mc = JDyn.MCMCResult(X, zeros(2, 50), [0.3, 0.3], ["a", "b", "c"], zeros(2, 3), 0.2, trues(2, 50))
    kept = reshape(X[:, 11:50, :], :, 3); mu = vec(sum(kept; dims=1)) / 80
    m1, V1 = JDyn._mh_mean_variance(mc)
    @test m1 ≈ mu rtol = 1e-13
    @test V1 ≈ (kept .- mu')' * (kept .- mu') / 80 rtol = 1e-13
    # Dynare's: the first chain around its own mean
    m2, V2 = JDyn._mh_mean_variance(mc; bugs=true)
    A, B = X[1, 11:50, :], X[2, 11:50, :]; ma = vec(sum(A; dims=1)) / 40
    @test m2 ≈ mu rtol = 1e-13
    @test V2 ≈ ((A .- ma')' * (A .- ma') + (B .- mu')' * (B .- mu')) / 80 rtol = 1e-13
    @test all(diag(V2) .< diag(V1))
end
