# Dynare's faults that Jacob ruled on in the afternoon of 29 December 2026: the corrected behaviour against an independent answer, Dynare's with
# replicate_dynare_bugs. The particle filter's numbers of Dynare are in test_occbin_ppf.jl.
using Test, Logging, LinearAlgebra, Statistics
include("common.jl")
const RB = JDyn.JDynCore
const PB = joinpath(@__DIR__, "ref_occbin_ppf")
const PO = joinpath(@__DIR__, "ref_occbin_opts")
const FPB = "filter.particle."
silent(f) = with_logger(() -> redirect_stdout(f, devnull), NullLogger())
"`f()` and the ids of the bugs it warns about."
function ids_of(f)
    RB.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Warn)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    v, unique(String[r.kwargs[:dynare_bug] for r in l.logs if r.group == :dynare_bug])
end

# ====================================================================== the OccBin particle filter
const PJ = RB.JSON.parsefile(joinpath(PB, "octave.json"))
"The estimation of `case` (test_occbin_ppf.jl) with the options `o`."
function pf_est(case, o=Dict(); replicate=false)
    m = silent(() -> load_copy(joinpath(PB, case * ".mod")))
    nobs = Int(first([RB.get_or(st, "options", Dict())["nobs"] for st in m.statements if get(st, "statementName", "") == "estimation"][end]))
    replicate && (m.matlab_options["replicate_dynare_bugs"] = true)
    f = matread(joinpath(PB, get(Dict("m1" => "datafile.mat", "m4" => "nkmiss.mat"), case, "nkdat.mat")))
    d = hcat((vec(Float64.(f[v]))[1:nobs] for v in m.varobs)...)
    lines = case == "m1" ? Dict{String,Any}("likelihood.max_number_of_iterations" => 30, "likelihood.periodic_solution" => true, "likelihood.check_ahead_periods" => 60,
                                            "likelihood.max_check_ahead_periods" => 60, "likelihood.first_period_occbin_update" => 1) : Dict{String,Any}()
    silent(() -> JDyn.Estimation(m; data=d, nobs=nobs, first_obs=1, mode_compute=0, mh_replic=0, occbin=merge(lines, Dict{String,Any}(o))))
end
pf_run(case, o=Dict(); kw...) = (est = pf_est(case, merge(Dict{String,Any}(FPB * "status" => true), o); kw...); ids_of(() -> JDyn.occbin_filter(est, Float64.(PJ[case]["xparam1"]))))
"The filter's parts at the parameters of `case`: context, data (observed series x periods), Kalman filter's result."
function pf_parts(case, o=Dict())
    est, th = pf_est(case, merge(Dict{String,Any}(FPB * "status" => false), o)), Float64.(PJ[case]["xparam1"])
    ob = RB.occbin_at(est, th)
    RB._pkf_context(est, ob, RB.covariances(est, th)...), Matrix{Float64}(RB._occbin_observations(est, ob)), silent(() -> JDyn.occbin_filter(est, th))
end
"The first period of the particle filter, before its engine runs."
function pf_period(ctx, Y, r, N, rep)
    mm, pp, di = ctx.mm, size(Y, 1), RB._all_index(Y)
    ctx.o[FPB*"number_of_particles"] = N
    run = RB._PPFRun(ctx, RB._PPFOptions(ctx.o), RB.OctaveRNG(0), Dict{RB.OccRegime,Int}(), RB.OccRegime[], NamedTuple[], Dict{Tuple{Symbol,Int},NamedTuple}(), 1e-10,
                     fill(false, size(Y, 2)), rep, Dict{Int,Matrix{Float64}}())
    a, P, alphahat, V1, a1y, P1y = RB._ppf_smoothed(ctx, r, 1, Y, di)
    step = RB._Step(ctx, zeros(mm), zeros(mm), zeros(mm, mm), zeros(mm, mm), Int[], di[1], Y[:, 1], ctx.T0, ctx.R0, zeros(mm), zeros(pp), zeros(pp), zeros(mm, pp), false)
    step.P1_t = zeros(mm, mm)
    g(x) = RB._ppf_number!(run, x)
    RB._PPFPeriod(run, 1, step, r.regimes[1:2], (ctx.base, ctx.base), 2 * r.lik[1], a, P, r.P0[1], alphahat, V1, a1y, P1y, 1e-10, g(r.regimes[1]), g(ctx.base), false,
                  0.0, 0, 0, zeros(mm), zeros(ctx.nexo))
end

@testset "the OccBin particle filter" begin
@testset "ppf-updated-state-is-a-mean" begin
    # a bound that is never reached and particles that are always kept: the exact answer is the Kalman filter's
    kalman = pf_run("m7", Dict(FPB * "status" => false))[1]
    keep = Dict(FPB * "use_pkf_updated_state_threshold" => 2, FPB * "number_of_particles" => 4000)
    (a, ia), (b, ib) = pf_run("m7", keep), pf_run("m7", keep; replicate=true)
    @test "ppf-updated-state-is-a-mean" in ia && "ppf-updated-state-is-a-mean" in ib
    P = kalman.P0[end]
    err(r) = opnorm(cov(r.particles.states.draws; dims=2) - P) / opnorm(P)
    println("m7: distance of the states' covariance matrix ", err(a), ", Dynare ", err(b), "; log likelihood ", -a.LIK, " Kalman filter ", -kalman.LIK, " Dynare ", -b.LIK)
    @test err(a) < 0.1 && err(b) > 0.99
    @test abs(a.LIK - kalman.LIK) < 0.15 && abs(b.LIK - kalman.LIK) > 0.3
    # nothing changes where the Kalman filter's distribution is taken
    for o in (Dict(), Dict(FPB * "state_importance_sampling.pkf_init" => false))
        (a, ia), (b, ib) = pf_run("m7", o), pf_run("m7", o; replicate=true)
        @test a.lik == b.lik && all(a.particles.use_pkf) && isempty(ia) && isempty(ib)
    end
end
@testset "ppf-harmonic-mean-jacobian" begin
    o = Dict(FPB * "state_importance_sampling.logpost_crit_threshold" => 1e9)
    truth = pf_run("m1", merge(o, Dict(FPB * "number_of_particles" => 4001)))[1].particles.history[1].ppf             # importance sampling
    s = merge(o, Dict(FPB * "number_of_particles" => 511, FPB * "state_importance_sampling.slice_override_iteration" => 3))
    (a, ia), (b, ib) = pf_run("m1", s), pf_run("m1", s; replicate=true)
    x, y = a.particles.history[1], b.particles.history[1]
    println("m1, period 1: importance sampling ", truth, ", harmonic mean ", x.ppf, ", Dynare ", y.ppf)
    @test x.harmonic_mean && y.harmonic_mean && "ppf-harmonic-mean-jacobian" in ia && "ppf-harmonic-mean-jacobian" in ib
    @test abs(x.ppf - truth) < 0.5 && abs(y.ppf - truth) > 8
end
@testset "ppf-redraw-keeps-weights" begin
    o = Dict("likelihood.max_number_of_iterations" => 1)
    (a, ia), (b, ib) = pf_run("m3", o), pf_run("m3", o; replicate=true)
    @test "ppf-redraw-keeps-weights" in ia && "ppf-redraw-keeps-weights" in ib && isfinite(a.LIK) && a.LIK != b.LIK
    # the weight terms of a particle that was drawn again are the densities at its state
    ctx, Y, r = pf_parts("m3")
    N, mm = 5, ctx.mm
    V = let A = [sin(3i + 5j) for i in 1:mm, j in 1:mm]; 1e-4 .* (A * A' + I); end
    prior, info = RB._PPFMixture(zeros(mm, 1), [V], [1.0], 1e-10), RB._PPFMixture(fill(1e-3, mm, 1), [2 .* V], [1.0], 1e-10)
    for rep in (false, true)
        p = pf_period(ctx, Y, r, N, rep)
        y, lp, lq = RB._draw_particles(RB._qmc_normals(mm, N, false, p.run.rng), info, prior, N, p.run.rng)
        u = RB._ppf_update(p, y)
        u.ok[[2, 4]] .= false
        y0 = copy(y)
        silent(() -> RB._ppf_redraw!(p, u, y, lp, lq, info, prior, mm))
        @test all(u.ok) && y[:, [1, 3, 5]] == y0[:, [1, 3, 5]] && y[:, [2, 4]] != y0[:, [2, 4]]
        good = RB._minus2log(info, y, true) ≈ lp && RB._minus2log(prior, y, false) ≈ lq
        @test good == !rep
    end
end
@testset "ppf-two-constraints-stop" begin
    o = Dict(FPB * "number_of_particles" => 2000)
    a = pf_run("m5", o)[1]
    b = pf_run("m5", merge(o, Dict(FPB * "state_importance_sampling.pkf_init" => false)))[1]               # the other algorithm runs in Dynare too
    println("m5: importance sampling ", -a.LIK, ", particles moved forward ", -b.LIK)
    @test abs(a.LIK - b.LIK) < 0.15
    @test_throws RB.OccbinParticleError pf_run("m5", o; replicate=true)
end
@testset "ppf-first-period-update" begin
    # from period 2 on: the filter started at the state of period 1 given its data
    fp = Dict("likelihood.first_period_occbin_update" => 2)
    kalman = pf_run("m7", merge(fp, Dict(FPB * "status" => false)))[1]
    @test pf_run("m7", fp)[1].lik ≈ kalman.lik rtol = 1e-10
    # (rounding decides the signs of some singular vectors, and with them the draws: one rule for both runs)
    RB._PPF_SIGNS[] = (U, s) -> (W = copy(U); for j in axes(W, 2); sum(i * W[i, j] for i in axes(W, 1)) < 0 && (W[:, j] .*= -1); end; W)
    a = pf_run("m3", fp)[1]
    ctx, Y, r = pf_parts("m3", fp)
    ctx.o["likelihood.first_period_occbin_update"] = 1
    ctx.o[FPB*"status"] = true
    b = silent(() -> RB.occbin_particle_filter(ctx, Y[:, 2:end], r.a0[:, 1], r.P0[1]; replicate=false))
    RB._PPF_SIGNS[] = nothing
    @test a.lik[2:end] ≈ b.lik rtol = 1e-10
    @test a.lik[1] == r.lik[1] && a.lik != r.lik
    @test_throws RB.OccbinParticleError pf_run("m3", fp; replicate=true)
    @test length(a.particles.history) == length(a.lik) - 1 && all(isfinite, a.lik)
end
@testset "ppf-diagnostics-never-stop, ppf-no-state-uncertainty-stops" begin
    # m1 has no measurement error: the data determine the state, and the particles are switched off
    d = Dict(FPB * "diagnostics.status" => true)
    a, b = pf_run("m1", d)[1], pf_run("m1")[1]
    @test length(a.particles.history) == length(b.particles.history) < length(a.lik)
    @test a.lik[length(a.particles.history)+1:end] == b.lik[length(a.particles.history)+1:end]
    @test_throws "positive integer" pf_run("m1", d; replicate=true)
end
end

# ====================================================================== OccBin's smoother
"T and R of each period of an expected path (`binds`: the constraint by period, slack afterwards) of v4d.mod, solved from its equations; order y pi r u inot."
function path_rules(binds)
    bet, kap, sig, phi, rho = 0.99, 0.1, 1.0, 1.5, 0.7
    function system(bind)
        A, B, C, D = zeros(5, 5), zeros(5, 5), zeros(5, 5), zeros(5, 2)
        A[1, 1] = -1; A[1, 2] = -sig; B[1, 1] = 1; B[1, 3] = sig
        A[2, 2] = -bet; B[2, 2] = 1; B[2, 1] = -kap; B[2, 4] = -1
        B[3, 5] = 1; B[3, 2] = -phi; C[3, 5] = -0.5; D[3, 2] = -1
        B[4, 4] = 1; C[4, 4] = -rho; D[4, 1] = -1
        B[5, 3] = 1; bind || (B[5, 5] = -1)
        A, B, C, D
    end
    A, B, C, _ = system(false)
    T = zeros(5, 5)
    for _ in 1:2000; T = -((A * T + B) \ C); end
    out = Tuple{Matrix{Float64},Matrix{Float64}}[]
    for bind in reverse(binds)
        A, B, C, D = system(bind)
        M = A * T + B
        T = -(M \ C)
        pushfirst!(out, (T, -(M \ D)))
    end
    out
end
function v4d_run(replicate)
    d = mktempdir(); cp(joinpath(PO, "simdata.mat"), joinpath(d, "simdata.mat"))
    write(joinpath(d, "v4d.mod"), replace(read(joinpath(PO, "v4d.mod"), String), "smoother_redux, " => ""))
    ids_of(() -> JDyn.dynare(joinpath(d, "v4d.mod"); replicate_dynare_bugs=replicate))
end
@testset "OccBin's smoother" begin
@testset "occbin-k-step-variance-regimes" begin
    (a, ia), (b, ib) = v4d_run(false), v4d_run(true)
    @test "occbin-k-step-variance-regimes" in ia && "occbin-k-step-variance-regimes" in ib
    V, Vd = a.oo_.FilteredVariablesKStepAheadVariances, b.oo_.FilteredVariablesKStepAheadVariances            # (steps 1, 2, 8; variables; variables; periods)
    @test V[1, :, :, :] == Vd[1, :, :, :]
    Q = Diagonal([0.01^2, 0.005^2])
    hist = a.oo_.occbin.smoother.realtime_regime_history
    vecof(x) = x isa Number ? [Float64(x)] : vec(Float64.(x))
    checked = changed = 0
    for t in 60:149                                              # OccBin's update from period 60 on
        reg = hist[t]
        regime, start = vecof(reg["regime"]), Int.(vecof(reg["regimestart"]))
        binds = falses(60)
        for (k, s) in enumerate(start); s <= 60 && (binds[s:end] .= regime[k] == 1); end
        rules = path_rules(binds)                                # rules[1 + h]: period t + h
        P = V[1, :, :, t+1]
        for h in 2:8
            T, R = rules[1+h]
            P = T * P * T' + R * Q * R'
            h in (2, 8) || continue
            k = h == 2 ? 2 : 3
            checked += 1
            @test V[k, :, :, t+h] ≈ P rtol = 1e-8
            changed += !isapprox(Vd[k, :, :, t+h], P; rtol=1e-6)
        end
    end
    println("k-step variances: ", checked, " checked, Dynare's differ in ", changed)
    @test changed > 0
end
@testset "occbin-posterior-duration2, occbin-posterior-periodic-regimes" begin
    # one draw with two constraints: the second binds in periods 1 to 3 and 6 to 7 of the expected path
    hist = [[([0], [1]), ([1, 0, 1, 0], [1, 4, 6, 8])], [([1, 0], [1, 3]), ([0, 1, 0], [1, 2, 5])]]
    X, _ = ids_of(() -> RB._regime_columns(hist, 2, false))
    Y, id = ids_of(() -> RB._regime_columns(hist, 2, true))
    @test X == [0 0 7 0; 2 0 4 1] && Y == [0 0 0 0; 2 0 1 1] && id == ["occbin-posterior-duration2"]
    # regimes that alternate between A and B: the last smoother ran with A
    A, B, C = [[([0], [1])], [([1, 0], [1, 3])]], [[([0], [1])], [([1, 0], [1, 2])]], [[([0], [1])], [([0], [1])]]
    z = zeros(2, 1)
    sm = RB.OccbinSmootherResult(smoothed=z, shocks=z, updated=z, filtered=z, smoothed0=[0.0], linear_smoothed=z, linear_shocks=z, error_flag=0, iterations=4, ys=[0.0], regime_history=A, realtime_regime_history=C, regime_history_iter=[C, A, B, A, B], warning_flag=321)
    a, _ = ids_of(() -> RB._draw_regimes(sm, 1, false))
    b, id = ids_of(() -> RB._draw_regimes(sm, 1, true))
    @test a[1] == [0 0; 2 0] && b[1] == [0 0; 1 0] && a[2] == b[2] == zeros(2, 2) && id == ["occbin-posterior-periodic-regimes"]
end
end

# ====================================================================== hssmc and dsmh
const PS = joinpath(@__DIR__, "ref_smc")
function smc_run(case, edits...; replicate=false, files=())
    d = mktempdir()
    mod = only(filter(endswith(".mod"), readdir(joinpath(PS, case))))
    cp(joinpath(PS, case, "simdata.mat"), joinpath(d, "simdata.mat"))
    foreach(f -> write(joinpath(d, f[1]), f[2]), files)
    src = read(joinpath(PS, case, mod), String)
    for e in edits; @assert occursin(e[1], src) e[1]; src = replace(src, e); end
    write(joinpath(d, mod), src)
    ws, ids = ids_of(() -> JDyn.dynare(joinpath(d, mod); replicate_dynare_bugs=replicate))
    ws, ids, joinpath(d, splitext(mod)[1])
end
@testset "hssmc and dsmh" begin
short = "'particles',300,'steps',15" => "'particles',60,'steps',8"
few = "filtered_vars, filter_step_ahead=[1 2], forecast=4, bayesian_irf, irf=6, moments_varendo, sub_draws=30," => "sub_draws=60,"
@testset "smc-smoother-overwritten, hssmc-final-resampling-log-posterior" begin
    (a, ia, dir), (b, ib, dib) = smc_run("post_hssmc", short, few), smc_run("post_hssmc", short, few; replicate=true)
    for id in ("smc-smoother-overwritten", "hssmc-final-resampling-log-posterior"); @test id in ia && id in ib; end
    f, g = (RB.mat_read(joinpath(x, "hssmc", "particles-8-8.mat")) for x in (dir, dib))
    m = a.model; est = silent(() -> JDyn.Estimation(m; data=nothing, statement=1))
    P = Matrix{Float64}(f["particles"])
    lp(F) = [JDyn.log_posterior(est, P[:, i]) - F["tlogpostkernel"][i] for i in axes(P, 2)]
    ll = [JDyn.log_posterior(est, P[:, i]) - RB.logpdf(est.prior, P[:, i]) for i in axes(P, 2)]
    @test f["particles"] == g["particles"]
    @test maximum(abs, lp(f)) < 1e-8 && maximum(abs, lp(g)) > 0.1
    @test vec(f["loglikelihood"]) ≈ ll rtol = 1e-10
    S = [silent(() -> JDyn.smooth(m; estimation=est, theta=P[:, i])).SmoothedVariables["y"] for i in axes(P, 2)]
    @test vec(a.oo_.SmoothedVariables.Mean.y) ≈ mean(S) rtol = 1e-10
    @test !(b.oo_.SmoothedVariables.y isa RB.MStruct)                    # Dynare: one smoothed series
end
@testset "smc-estimated-params-bounds: dime_mcmc" begin
    function chains(edits...; replicate=false)
        d = mktempdir(); cp(joinpath(PS, "dime_d1", "dat.csv"), joinpath(d, "dat.csv"))
        src = replace(read(joinpath(PS, "dime_d1", "d1.mod"), String), ", bayesian_irf, irf=8, smoother, moments_varendo, forecast=4" => "", edits...)
        write(joinpath(d, "d1.mod"), src)
        _, ids = ids_of(() -> JDyn.dynare(joinpath(d, "d1.mod"); replicate_dynare_bugs=replicate))
        RB.mat_read(joinpath(d, "d1", "dime", "chains.mat"))["chains"], ids
    end
    cut = "kappa, normal_pdf, 0.2, 0.1;" => "kappa, 0.2, 0.15, 0.25, normal_pdf, 0.2, 0.1;"
    (a, ia), (b, ib), (c, ic) = chains(cut), chains(), chains(cut; replicate=true)
    @test a == b && "smc-estimated-params-bounds" in ia && "smc-estimated-params-bounds" in ic && !("smc-estimated-params-bounds" in ib)
    @test maximum(a[:, :, 3]) > 0.27 && all(x -> 0.14 <= x <= 0.26, c[:, :, 3])                 # (stderr e, rho, kappa; dime.m widens the bounds by 0.01)
end
@testset "dsmh-no-subsample, hssmc-posterior-function-stops" begin
    small = "smoother," => "smoother, moments_varendo, sub_draws=30,"
    a, _, dir = smc_run("post_dsmh", small)
    P = Matrix{Float64}(RB.mat_read(joinpath(dir, "dsmh", "parameters_particles_final.mat"))["particles"])
    v = a.oo_.PosteriorTheoreticalMoments.dsge.covariance.Mean.y.y
    @test isfinite(v) && a.oo_.SmoothedVariables.Mean.y isa AbstractArray
    @test_throws "no branch for posterior_sampling_method=dsmh" smc_run("post_dsmh", small; replicate=true)
    fun = ("myfun.m" => "function out = myfun(x, M_, o, oo, e, b, d, di)\nout = {x(1)};\nend\n",)
    call = ") y pi;" => ") y pi;\nposterior_function(function='myfun', sampling_draws=5);"
    for (case, edits, file) in (("post_dsmh", (call,), "dsmh/parameters_particles_final.mat"), ("post_hssmc", (short, few, call), "hssmc/particles-8-8.mat"))
        ws, _, dir = smc_run(case, edits...; files=fun)
        x = Float64[only(v) for v in ws.oo_["posterior_function_results"].items]
        P = RB.mat_read(joinpath(dir, split(file, '/')...))["particles"]
        @test length(x) == 5 && all(in(P[1, :]), x)
        @test_throws "cannot find any mh-history file" smc_run(case, edits...; files=fun, replicate=true)
    end
end
end

# ====================================================================== estimated initial states
const INIT_MOD = """
var x z y; varexo e u; parameters rho mu delta;
rho = 0.8; mu = 1; delta = 0.5;
model;
x = (1-rho)*mu + rho*x(-1) + e;
z = 2*x + delta;
y = x + 0.3*z(-1) + u;
end;
steady_state_model; x = mu; z = 2*mu + delta; y = x + 0.3*z; end;
shocks; var e; stderr 0.5; var u; stderr 0.4; end;
varobs y;
estimated_params;
rho, beta_pdf, 0.8, 0.05;
delta, normal_pdf, 0.5, 0.3;
mu, normal_pdf, 1, 0.3;
end;
estimation(datafile='d.mat', mode_compute=0, mh_replic=4, mh_nblocks=1, posterior_sampling_method='slice', estimate_initial_states_endogenous_prior, nograph, plot_priors=0OPTIONS);
"""
function init_model(; options="", replicate=false)
    d = mktempdir()
    MAT.matwrite(joinpath(d, "d.mat"), Dict("y" => reshape([2.05 + 0.6 * sin(0.9t) + 0.5 * cos(2.3t) + (t < 4) for t in 1:12], :, 1)))
    write(joinpath(d, "i.mod"), replace(INIT_MOD, "OPTIONS" => options))
    m = silent(() -> JDyn.load(joinpath(d, "i.mod")))
    est = silent(() -> JDyn.Estimation(m))
    b = RB.prior_bounds(est.prior, 1e-10)
    est, RB.InitStates(est, b, b; replicate_bugs=replicate), joinpath(d, "i.mod")
end
@testset "estimated initial states" begin
@testset "init-state-draw-no-proposal-density" begin
    est, is, _ = init_model()
    x = Float64.(est.x0); ys = RB.ys_of(is, x)[is.state_var]
    m, V = RB._smoothed_initial_state(is, x)
    m, v1 = m .+ ys, V[1, 1]
    function draws(is, n)
        r = RB.Random.Xoshiro(3)
        y, lp = copy(x), JDyn.log_posterior(est, x)
        local X = zeros(length(is.index), n)
        local L = zeros(n)
        silent() do
            for k in 1:n; y, lp, _ = RB.draw_init_state(is, (false, 5), y, lp, r); X[:, k] = y[is.index]; L[k] = lp; end
        end
        X, L
    end
    X, L = draws(is, 4000)
    # the log posterior is the density of the smoothed distribution and a constant
    @test maximum(abs, diff(L .+ (X[1, :] .- m[1]) .^ 2 ./ (2 * v1))) < 1e-7
    @test abs(mean(X[1, :]) - m[1]) < 4 * sqrt(v1 / 4000) && abs(var(X[1, :]) / v1 - 1) < 4 * sqrt(2 / 4000)
    # the early rejection changes no decision
    b = RB.prior_bounds(est.prior, 1e-10)
    @test draws(RB.InitStates(est, b, b; fast_rejection=true), 50)[1] == X[:, 1:50]
    _, isd, _ = init_model(; replicate=true)
    Y, _ = draws(isd, 4000)
    println("initial state: variance of the exact distribution ", v1, ", of the draws ", var(X[1, :]), ", Dynare's ", var(Y[1, :]))
    @test abs(var(Y[1, :]) / v1 - 1) > 0.15
end
@testset "slice-initial-states-fixed-values" begin
    tie(is, y) = (d = y[is.index] .- RB.ys_of(is, y)[is.state_var]; d[2] - 2d[1])              # z = 2 x + delta: the deviations satisfy dz = 2 dx
    for rep in (false, true)
        est, is, _ = init_model(; replicate=rep)
        x = silent(() -> RB.draw_init_state(is, true, Float64.(est.x0), NaN, RB.Random.Xoshiro(1))[1])
        @test abs(tie(is, x)) < 1e-8
        y = copy(x); y[findfirst(==("delta"), est.names)] += 0.2
        (w, projected), ids = ids_of(() -> RB.set_init_state(is, y, RB.ys_of(is, x)))
        @test !projected && ids == ["slice-initial-states-fixed-values"]
        @test rep ? w == y && abs(tie(is, w) + 0.2) < 1e-8 : abs(tie(is, w)) < 1e-8
        rep || @test w[is.index] .- RB.ys_of(is, w)[is.state_var] ≈ x[is.index] .- RB.ys_of(is, x)[is.state_var]
    end
end
@testset "slice-loglinear-initial-states-in-levels" begin
    # one state in logs with a wide distribution: the rotated slice against the smoothed distribution, which is exact
    src = """
    var x y; varexo e u; parameters rho; rho = 0.8;
    model; log(x) = rho*log(x(-1)) + e; log(y) = log(x) + u; end;
    steady_state_model; x = 1; y = 1; end;
    shocks; var e; stderr 0.4; var u; stderr 0.5; end;
    varobs y;
    estimated_params; rho, beta_pdf, 0.8, 0.05; end;
    estimation(datafile='d.mat', loglinear, mode_compute=0, mh_replic=4, mh_nblocks=1, posterior_sampling_method='slice', estimate_initial_states_endogenous_prior, nograph, plot_priors=0);
    """
    d = mktempdir(); write(joinpath(d, "l.mod"), src)
    MAT.matwrite(joinpath(d, "d.mat"), Dict("y" => reshape([exp(0.5 * sin(0.9t) + 0.3 * cos(2.3t)) for t in 1:12], :, 1)))
    m = silent(() -> JDyn.load(joinpath(d, "l.mod"))); est = silent(() -> JDyn.Estimation(m))
    b = RB.prior_bounds(est.prior, 1e-10); x0 = Float64.(est.x0)
    n = 6000
    function moments(rep, step)
        is = RB.InitStates(est, b, b; replicate_bugs=rep, rotated_draws=true)
        c, v = RB._smoothed_initial_state(is, x0)
        r, y, lp, z = RB.Random.Xoshiro(5), copy(x0), JDyn.log_posterior(est, x0), zeros(n)
        silent(() -> for k in 1:n; (y, lp) = step(is, y, lp, r); z[k] = log(y[is.index[1]]); end)
        (mean(z) - c[1]) / sqrt(v[1, 1]), var(z) / v[1, 1]
    end
    # (the levels can become negative on Dynare's line: -Inf, as the sampler takes it)
    kernel(t) = try JDyn.log_posterior(est, t) catch e; e isa DomainError || rethrow(); -Inf end
    slice(is, y, lp, r) = RB.rotated_init_state_draw(is, kernel, y, b..., r)
    smooth(is, y, lp, r) = RB.draw_init_state(is, (false, 5), y, lp, r)
    a, s, w = moments(false, slice), moments(false, smooth), moments(true, slice)
    println("loglinear, (mean, variance) of the initial state against (0, 1): rotated slice ", a, ", smoother ", s, ", Dynare's slice ", w)
    @test abs(a[1]) < 0.06 && abs(a[2] - 1) < 0.09 && abs(s[1]) < 0.06 && abs(s[2] - 1) < 0.09
    @test abs(w[1]) > 0.15
    is = RB.InitStates(est, b, b; rotated_draws=true)
    @test "slice-loglinear-initial-states-in-levels" in ids_of(() -> slice(is, x0, 0.0, RB.Random.Xoshiro(1)))[2]
end
@testset "slice-modes-rotated-initial-states" begin
    est, _, _ = init_model()
    x = Float64.(est.x0)
    modes = [x, x .+ 0.05, x .- [0.03; 0.04; zeros(length(x) - 2)]]
    run(rep) = silent(() -> RB.sample_mcmc(est; replic=6, nblocks=1, modes=modes, replicate_dynare_bugs=rep, sampler_options="'draw_init_state_with_rotated_slice',1,'draw_init_state_from_smoother',0"))
    mc = run(false)
    @test all(isfinite, mc.log_posterior) && size(mc.draws, 2) == 6
    @test all(k -> abs(mc.log_posterior[1, k] - JDyn.log_posterior(est, mc.draws[1, k, :])) < 1e-9, 1:6)
    @test_throws "refused" run(true)
end
end

# ====================================================================== smoother_redux
# ref_rulings29b/redux.mat: Octave 8.4 with Dynare 7.2, <case>_r with and <case>_f without smoother_redux: het heteroskedastic_filter, het2 with kalman_algo=2, gap periods
# without observations, hg both, occ OccBin's smoother (two of its five variables are neither states nor observed). z and x depend on lagged states only, w on current ones.
const PR = joinpath(@__DIR__, "ref_rulings29b")
const RX = matread(joinpath(PR, "redux.mat"))
function redux_run(case, edits...; replicate=false)
    d = mktempdir()
    for (f, g) in (("d24.mat", "d24.mat"), ("d24gap.mat", "d24gap.mat")); cp(joinpath(PR, f), joinpath(d, g)); end
    cp(joinpath(PO, "simdata.mat"), joinpath(d, "simdata.mat"))
    write(joinpath(d, "r.mod"), replace(read(joinpath(PR, case * "_r.mod"), String), edits...))
    ws, ids = ids_of(() -> JDyn.dynare(joinpath(d, "r.mod"); replicate_dynare_bugs=replicate))
    ws.oo_, ids
end
"The largest difference between `oo` and Octave's fields of `case` that start with one of `fields`, relative to the size of the field."
function redux_off(oo, case, fields)
    worst, at, n = 0.0, "", 0
    for (k, v) in RX
        startswith(k, case * "__") || continue
        path = split(k[length(case)+3:end], "__")
        any(f -> startswith(join(path, "."), f), fields) || continue
        n += 1
        a, b = Float64.(vec(collect(foldl((s, p) -> s[p], path; init=oo)))), Float64.(vec(v))
        x = maximum(abs, a - b) / maximum(abs, b)
        x > worst && ((worst, at) = (x, k))
    end
    @assert n > 0
    worst < 1e-9 || println(case, " ", at, " ", worst)
    worst
end
const VARIANCES = ("Smoother.Variance", "Smoother.State_uncertainty", "Smoother.Init_State_uncertainty", "FilteredVariablesKStepAheadVariances")
const SERIES = ("SmoothedVariables", "UpdatedVariables")
@testset "smoother_redux" begin
@testset "$case" for (case, src, edits, bugs) in (
        ("het", "het", (), ["smoother-redux-zero-variances", "redux-heteroskedastic"]),
        ("het2", "het", ("filter_covariance," => "filter_covariance, kalman_algo=2,",), ["smoother-redux-zero-variances", "redux-heteroskedastic"]),
        ("gap", "gap", (), ["smoother-redux-zero-variances", "redux-updated-after-missing-period"]),
        ("hg", "het", ("'d24'" => "'d24gap'",), ["smoother-redux-zero-variances", "redux-heteroskedastic", "redux-updated-after-missing-period"]))
    # the block of het changes a variance in the first period too, which Octave's smoother without smoother_redux does not take into account either
    first_period = src == "het" ? ["heteroskedastic-first-period"] : String[]
    a, ia = redux_run(src, edits...; replicate=true)
    @test sort(ia) == sort(vcat(bugs, first_period))
    @test redux_off(a, case * "_r", (SERIES..., VARIANCES...)) < 1e-9                # Dynare's numbers
    b, ib = redux_run(src, edits...)
    @test sort(ib) == sort(vcat(bugs, first_period))
    # corrected: the smoother over all variables, and Dynare's where the faults of smoother_redux alone are corrected
    if src == "het"
        c, _ = redux_run(src, edits..., "smoother_redux, " => "")
        for f in ("SmoothedVariables", "UpdatedVariables"), v in ("w", "z", "x"); @test b[f][v] ≈ c[f][v] rtol = 1e-10; end
        b = try
            union!(RB.CORRECTED_BUGS, bugs)
            redux_run(src, edits...; replicate=true)[1]
        finally
            empty!(RB.CORRECTED_BUGS)
        end
    end
    if case != "hg"
        @test redux_off(b, (case == "het2" ? "het" : case) * "_f", (SERIES..., VARIANCES...)) < 1e-9
        @test redux_off(a, (case == "het2" ? "het" : case) * "_f", (SERIES..., VARIANCES...)) > 1e-3
    end
end
@testset "OccBin" begin
    a, ia = redux_run("occ"; replicate=true)
    b, ib = redux_run("occ")
    @test "smoother-redux-zero-variances" in ia && "smoother-redux-zero-variances" in ib
    @test redux_off(a, "occ_r", (SERIES..., VARIANCES...)) < 1e-7
    @test redux_off(b, "occ_f", (SERIES..., VARIANCES[1:3]...)) < 1e-7
    @test redux_off(a, "occ_f", VARIANCES[1:3]) > 1e-3
end
@testset "without the situation nothing changes" begin
    # no variable that depends on lagged states only, no missing period, constant variances
    e = ("z = 0.3*u(-1) + 0.1*g(-1) + e_r;" => "z = u + e_r;", "x = h(-1) + 0.2*z;" => "x = 0.2*z;", "'d24gap'" => "'d24'")
    (a, ia), (b, ib) = redux_run("gap", e...; replicate=true), redux_run("gap", e...)
    @test isempty(ia) && isempty(ib) && all(v -> a.SmoothedVariables[v] == b.SmoothedVariables[v] && a.UpdatedVariables[v] == b.UpdatedVariables[v], ("w", "z", "x"))
    @test a.Smoother.Variance == b.Smoother.Variance && a.Smoother.State_uncertainty == b.Smoother.State_uncertainty
end
end

@testset "forecast after heteroskedastic_shocks: a note, once" begin
    d = mktempdir(); cp(joinpath(PR, "d24.mat"), joinpath(d, "d24.mat"))
    src = replace(first(split(read(joinpath(PR, "het_r.mod"), String), "options_.smoothed_state")), "10:20; scales 2, 3" => "10:24; scales 2, 3")
    est = "estimation(datafile='d24', heteroskedastic_filter, mode_compute=0, mh_replic=0, forecast=3, smoother, nograph) y;\n"
    function notes(text)
        write(joinpath(d, "f.mod"), text)
        l = Test.TestLogger(min_level=Logging.Warn)
        with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "f.mod")), devnull), l)
        [string(r.message) for r in l.logs if r.group == :heteroskedastic_forecast]
    end
    head = src * "estimated_params; kap, normal_pdf, 0.1, 0.01; end;\n"
    n = notes(head * est * est)
    @test length(n) == 1 && occursin("e_u 0.01 in the forecast, 0.03 in the last period", n[1])
    @test isempty(notes(replace(head, "10:24;" => "10:20;") * est))
end
