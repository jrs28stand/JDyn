# Dynare's faults that Jacob ruled on in the afternoon of 29 December 2026: the corrected behaviour against an independent answer, Dynare's with
# replicate_dynare_bugs. The particle filter's numbers of Dynare are in test_occbin_ppf.jl.
using Test, Logging, LinearAlgebra, Statistics
include("common.jl")
const RB = JDyn.JDynCore
const PB = joinpath(@__DIR__, "ref_occbin_ppf")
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
    (a, ia), (b, ib) = pf_run("m7"), pf_run("m7"; replicate=true)
    @test a.lik == b.lik && isempty(ia) && isempty(ib)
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
    a = pf_run("m3", fp)[1]
    ctx, Y, r = pf_parts("m3", fp)
    ctx.o["likelihood.first_period_occbin_update"] = 1
    b = silent(() -> RB.occbin_particle_filter(ctx, Y[:, 2:end], r.a0[:, 1], r.P0[1]; replicate=false))
    @test a.lik[2:end] ≈ b.lik rtol = 1e-12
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
