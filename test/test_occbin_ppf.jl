# Dynare's OccBin particle filter (src/occbin_ppf.jl) against Dynare 7.2 under Octave 8.4 (ref_occbin_ppf, pydyn's cases of test_occbin_ppf.py): m1 an asset price with a
# lower bound and no measurement error, the others a New Keynesian model with a lower bound and measurement error (m4 missing data, m5 two constraints, m7 a bound that
# is never reached). For each setting: the posterior kernel or Dynare's stop, and period by period the likelihood term and whether the Kalman filter's distribution was kept.
using Test; include("common.jl")
const JC = JDyn.JDynCore
const PREF = joinpath(@__DIR__, "ref_occbin_ppf")
const PJSON = JC.JSON.parsefile(joinpath(PREF, "octave.json"))
const PNUM = matread(joinpath(PREF, "octave_num.mat"))
pv(k) = (x = PNUM[k]; x isa Number ? [Float64(x)] : vec(Float64.(x)))
const FP = "filter.particle."
const LINES = Dict("m1" => Dict{String,Any}("likelihood.max_number_of_iterations" => 30, "likelihood.periodic_solution" => true, "likelihood.check_ahead_periods" => 60,
                                            "likelihood.max_check_ahead_periods" => 60, "likelihood.first_period_occbin_update" => 1))
quiet(f) = with_logger(f, NullLogger())
exactly(f, on) = (JDyn.set_octave_exact!(on); try; f(); finally; JDyn.set_octave_exact!(false); end)
const PMODELS = Dict{String,Any}()
function pmodel(case)
    get!(PMODELS, case) do
        m = quiet(() -> load_copy(joinpath(PREF, case * ".mod")))
        nobs = Int(first([JC.get_or(st, "options", Dict())["nobs"] for st in m.statements if get(st, "statementName", "") == "estimation"][end]))
        f = matread(joinpath(PREF, get(Dict("m1" => "datafile.mat", "m4" => "nkmiss.mat"), case, "nkdat.mat")))
        m, hcat((vec(Float64.(f[v]))[1:nobs] for v in m.varobs)...)
    end
end
"An estimation with Dynare's faults (the corrected filter: test_rulings_29dec_b.jl)."
function pest(case; o...)
    m, d = pmodel(case)
    m.matlab_options["replicate_dynare_bugs"] = true
    opts = merge(get(LINES, case, Dict{String,Any}()), Dict{String,Any}(FP * "number_of_particles" => PJSON[case]["particles"]), Dict{String,Any}(String(k) => v for (k, v) in o))
    quiet(() -> JDyn.Estimation(m; data=d, nobs=size(d, 1), first_obs=1, mode_compute=0, mh_replic=0, occbin=opts))
end
pest(case, o::AbstractDict) = pest(case; (Symbol(k) => v for (k, v) in o)...)
point(case) = Float64.(PJSON[case]["xparam1"])

# m2, m2b, m3 and m8 are the same model at the same parameters: the signs of m3's runs serve all of them
"The singular vectors with the signs they had in the Octave run (rounding decides them where a variable has no variance)."
function octave_signs(case)
    case in ("m2", "m2b", "m8") && (case = "m3")
    sets = Dict{Int,Tuple{Matrix{Float64},Array{Float64,3}}}()
    for k in keys(PNUM)
        startswith(k, case * "_s_") || continue
        S, V = PNUM[k], PNUM[replace(k, "_s_" => "_u_")]
        S = S isa AbstractMatrix ? Matrix{Float64}(S) : reshape(Float64.(S), 1, :)
        sets[parse(Int, last(split(k, "_")))] = (S, ndims(V) == 3 ? Array{Float64}(V) : reshape(Float64.(V), size(S, 1), :, size(S, 2)))
    end
    isempty(sets) && return nothing
    function (U, s)
        k = count(>(1e-13 * max(s[1], 1e-300)), s)
        haskey(sets, k) || return U
        S, V = sets[k]
        off = [maximum(abs, S[i, :] - s[1:k]) / max(s[1], 1e-300) for i in axes(S, 1)]
        for j in sortperm(off)
            off[j] > 1e-6 && break
            c = vec(sum(U[:, 1:k] .* V[j, :, :]; dims=1))
            if all(abs.(abs.(c[s[1:k].>1e-10]) .- 1) .< 1e-4)
                W = copy(U); W[:, 1:k] .*= sign.(c)'
                return W
            end
        end
        U
    end
end

@testset "OccBin particle filter" begin
@testset "$case ($(exact ? "Octave mode" : "default"))" for case in sort(collect(keys(PJSON))), exact in (true, false)
    worst = 0.0
    for r in PJSON[case]["runs"]
        gauss = startswith(r["name"], "gauss")
        (case == "m1" && gauss && !exact) && continue        # the signs of these runs were not recorded
        case == "m2" && gauss && continue
        JC._PPF_SIGNS[] = octave_signs(case)
        try
            exactly(exact) do
                if !isempty(something(r["error"], ""))
                    @test_throws Union{JC.OccbinParticleError,JDyn.EstimationError} JDyn.log_posterior(pest(case, r["options"]), point(case))
                    return
                end
                est = pest(case, r["options"])
                lp = JDyn.log_posterior(est, point(case))
                if r["minus_inf"] === true || r["minus_inf"] == 1
                    @test lp == -Inf
                    return
                end
                @test abs(lp - r["fval"]) < 1e-10
                abs(lp - r["fval"]) < 1e-10 || println(case, " ", r["name"], ": ", lp, " Dynare ", r["fval"])
                worst = max(worst, abs(lp - r["fval"]))
                if something(r["periods"], 0) != 0
                    p = JDyn.occbin_filter(est, point(case)).particles
                    key = case * "_" * r["name"]
                    @test length(p.history) == r["periods"]
                    a, b = [2 * h.ppf for h in p.history], pv(key * "_liky")
                    @test length(a) == length(b) && maximum(abs.(a - b) ./ (1 .+ abs.(b))) < 1e-10
                    @test [h.use_pkf for h in p.history] == (pv(key * "_pkf") .== 1)
                    @test maximum(abs, vec(p.states.mean) - pv(key * "_mean")) < 1e-10
                end
            end
        finally
            JC._PPF_SIGNS[] = nothing
        end
    end
    println(case, exact ? " Octave mode" : " default", ": largest difference in the log posterior ", worst)
end
@testset "the fast update of the particles against the exact one: $case" for (case, o) in (("m2", Dict()), ("m2", Dict(FP * "state_importance_sampling.pkf_init" => false)), ("m4", Dict()),
        ("m1", Dict(FP * "state_importance_sampling.slice_override_iteration" => 3)), ("m3", Dict("likelihood.max_number_of_iterations" => 1)),
        ("m2", Dict("likelihood.periodic_solution" => true, "likelihood.check_ahead_periods" => 60, "likelihood.max_check_ahead_periods" => 60)))
    est = pest(case, merge(Dict{String,Any}(FP * "status" => true), o))
    JC._PPF_SIGNS[] = octave_signs(case)
    a = JDyn.occbin_filter(est, point(case)).particles
    JC._OCC_FAST[] = false
    b = try; JDyn.occbin_filter(est, point(case)).particles; finally; JC._OCC_FAST[] = true; JC._PPF_SIGNS[] = nothing; end
    @test [h.ppf for h in a.history] ≈ [h.ppf for h in b.history] rtol = 1e-10
end
# m9: m2 with heteroskedastic_shocks. In this Octave run every singular vector was given the sign that makes the sum of its entries times 1, 2, 3, ... positive, and here too
@testset "heteroskedastic_filter ($(exact ? "Octave mode" : "default"))" for exact in (true, false)
    ref = (19.4324414521464, 19.9265528529005, 19.3225541939295, 19.9251312676118, 27.3197139649861)
    m = quiet(() -> load_copy(joinpath(PREF, "m9.mod")))
    m.matlab_options["replicate_dynare_bugs"] = true
    f = matread(joinpath(PREF, "nkdat.mat")); d = hcat((vec(Float64.(f[v]))[1:24] for v in m.varobs)...)
    P = Dict{String,Any}(FP * "status" => true, FP * "number_of_particles" => 25)
    JC._PPF_SIGNS[] = (U, s) -> (W = copy(U); for j in axes(W, 2); sum(i * W[i, j] for i in axes(W, 1)) < 0 && (W[:, j] .*= -1); end; W)
    try
        exactly(exact) do
            for (k, (o, het)) in enumerate(((Dict{String,Any}(), true), (P, true), (merge(P, Dict(FP * "state_importance_sampling.pkf_init" => false)), true),
                                            (merge(P, Dict(FP * "draw_states_from_empirical_density" => false)), true), (merge(P, Dict(FP * "draw_states_from_empirical_density" => false)), false)))
                est = quiet(() -> JDyn.Estimation(m; data=d, nobs=24, first_obs=1, mode_compute=0, mh_replic=0, occbin=o, heteroskedastic_filter=het))
                lp = JDyn.log_posterior(est, point("m2"))
                abs(lp - ref[k]) < 1e-10 || println("m9 case ", k, ": ", lp, " Octave ", ref[k])
                @test abs(lp - ref[k]) < 1e-10
            end
        end
    finally
        JC._PPF_SIGNS[] = nothing
    end
end
@testset "a late start (ppf-first-period-update), $(exact ? "Octave mode" : "default")" for exact in (true, false)
    # minus the log posterior of m3 with 127 particles: Octave 8.4, Dynare 7.2 with the one line `StateVector=[];` before the loop of missing_observations_kalman_filter.m
    # (pydyn's test_occbin_ppf.py); without it Dynare stops for a start after period 1
    push!(JC.CORRECTED_BUGS, "ppf-first-period-update")
    JC._PPF_SIGNS[] = octave_signs("m3")
    try
        exactly(exact) do
            for (first, v) in ((1, -27.3949553953), (2, -27.2801695624), (5, -27.3660969703), (12, -27.3305917073))
                est = pest("m3", Dict(FP * "status" => true, FP * "number_of_particles" => 127, "likelihood.first_period_occbin_update" => first))
                @test JDyn.log_posterior(est, point("m3")) ≈ -v atol = 1e-9
            end
        end
    finally
        empty!(JC.CORRECTED_BUGS); JC._PPF_SIGNS[] = nothing
    end
end
@testset "Kalman filter when the bound is not reached, early rejection" begin
    a = JDyn.occbin_filter(pest("m7"), point("m7")).LIK
    r = JDyn.occbin_filter(pest("m7", Dict(FP * "status" => true)), point("m7"))
    @test abs(r.LIK - a) < 1e-10 && all(r.particles.use_pkf)
    est = pest("m2", Dict(FP * "status" => true))
    full = JDyn.occbin_filter(est, point("m2")).LIK
    @test JDyn.occbin_filter(est, point("m2"); base_value=-full - 50).LIK ≈ full
    s = JDyn.occbin_filter(est, point("m2"); base_value=-full + 1e3)
    @test 0 < s.rejected_at < 24 && -s.LIK < -full + 1e3
end
@testset "messages" begin
    m, d = pmodel("m2")
    @test_throws "exclude each other" quiet(() -> JDyn.Estimation(m; data=d, nobs=size(d, 1), occbin=Dict{String,Any}(FP * "status" => true), obc_filter="particle", obc_method="news"))
    @test_throws "obc_filter = 'enkf'" pest("m2", Dict(FP * "status" => true, FP * "ensemble_kalman_filter" => true))
end
@testset "occbin_setup does nothing in Dynare, the lines do" begin
    head, tail = rsplit(read(joinpath(PREF, "m2.mod"), String), "estimation("; limit=2)
    function run(text; dyn=true)
        dir = mktempdir(); foreach(f -> cp(joinpath(PREF, f), joinpath(dir, f)), ("nkdat.mat",)); write(joinpath(dir, "t.mod"), text * (dyn ? "options_.replicate_dynare_bugs = true;\n" : ""))
        m = quiet(() -> JDyn.load(joinpath(dir, "t.mod")))
        JC._PPF_SIGNS[] = octave_signs("m2")
        try; JDyn.log_posterior(quiet(() -> JDyn.Estimation(m)), point("m2")); finally; JC._PPF_SIGNS[] = nothing; end
    end
    pkf, ppf = (x["fval"] for x in PJSON["m2"]["runs"][1:2])
    setup = head * "occbin_setup(particle_filtering, filter_particle_number_of_particles=25);\nestimation(" * tail
    @test abs(run(setup) - pkf) < 1e-9
    lines(v) = head * "options_.occbin.filter.particle.number_of_particles=$v;\noptions_.occbin.filter.particle.status=true;\nestimation(" * tail
    @test run(setup; dyn=false) == run(lines(25); dyn=false) != run(lines(26); dyn=false)          # corrected: the statement's options count
    @test abs(run(head * "options_.occbin.filter.particle.number_of_particles=25;\noptions_.occbin.filter.particle.status=true;\nestimation(" * tail) - ppf) < 1e-9
end
@testset "occbin_setup and lines: the last one counts" begin
    head, tail = rsplit(read(joinpath(PREF, "m2.mod"), String), "estimation("; limit=2)
    line = "options_.occbin.likelihood.maxit=7; options_.occbin.filter.particle.number_of_particles=9;\n"
    setup = "occbin_setup(likelihood_maxit=40, particle_filtering, filter_particle_number_of_particles=25);\n"
    for (text, want) in ((line * setup, (40, 25)), (setup * line, (7, 9))), load in (JDyn.load, f -> JDyn.dynare(f).model)
        d = mktempdir(); write(joinpath(d, "t.mod"), head * text)
        m = quiet(() -> redirect_stdout(() -> load(joinpath(d, "t.mod")), devnull))
        o = quiet(() -> JC.occbin_filter_options(m))
        @test (o["likelihood.maxit"], o["filter.particle.number_of_particles"]) == want && o["filter.particle.status"]
    end
end
@testset "figures: the numbers of the QQ plots" begin
    r = PJSON["m8"]["runs"][1]
    JC._PPF_SIGNS[] = octave_signs("m8")
    p = JDyn.occbin_filter(pest("m8", merge(r["options"], Dict(FP * "status" => true))), point("m8")).particles.figures
    JC._PPF_SIGNS[] = nothing
    @test sort(collect(keys(p))) == [(k, t) for k in (:predictive, :state) for t in (3, 16, 20)]
    for ((kind, t), f) in p
        R = PNUM["fig_$(kind)_$t"]
        @test maximum(abs, f.x - R[1, :]) < 1e-9 * maximum(R[1, :]) && maximum(abs, f.y - R[2, :]) < 1e-9 * maximum(R[2, :])
        kind == :predictive && @test maximum(abs, [x[i] for x in f.data, i in 1:2] - PNUM["fig_data_$t"]) < 1e-8 * maximum(abs, PNUM["fig_data_$t"])
    end
end
@testset "time and types" begin
    est = pest("m2", Dict(FP * "status" => true, FP * "number_of_particles" => 511))
    JDyn.occbin_filter(est, point("m2"))
    t = minimum(@elapsed(JDyn.occbin_filter(est, point("m2"))) for _ in 1:5)
    println("m2, 511 particles, ", round(1000t; digits=1), " ms an evaluation")
    @test t < 2.0
end
end
