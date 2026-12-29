# The piecewise Kalman filter after a regime search that cycles (`pkf-cycle-two-states`, noted, not corrected; `filter.periodic_solution_state`;
# docs/OCCBIN_ESTIMATION.md), and what JDyn says about periodic solutions. Port of pydyn's tests/test_pkf_gaps.py.
#
# ref_pkf_gap/octave.mat: Dynare 7.2 under Octave 8.4 on the model of its test occbin/filter/NKM.mod (ref_occbin/occest_nkm.mod), simulated data; only
# the policy rate is observed in period 76, nothing in periods 77-82. a0, a1, lik: a copy of missing_observations_kalman_filter.m that saves them;
# realtime, updated: oo_.occbin.smoother.
using Test; include("common.jl")

const PKC = JDyn.JDynCore
const PKR = matread(joinpath(@__DIR__, "ref_pkf_gap", "octave.mat"))
const PKDATA = Matrix{Float64}(PKR["data"])
const THETA = [100, 2, 0.5, 0.8, 0.8, 0.8, 0.005, 0.005, 0.002]
const PKM = load_copy(joinpath(@__DIR__, "ref_occbin", "occest_nkm.mod"))
const LAST_UPDATE = Dict{String,Any}("filter.periodic_solution_state" => "last_update")

forget() = filter!(k -> !startswith(k, "pkf-cycle-two-states"), PKM.warned)
function pkest(data=PKDATA; occbin=Dict{String,Any}(), kw...)
    with_logger(NullLogger()) do
        JDyn.Estimation(PKM; data=data, nobs=size(data, 1), first_obs=1, mode_compute=0, mh_replic=0, occbin=occbin, kw...)
    end
end
"What `f` returns and the warnings about periodic solutions that it logs."
function said(f)
    lg = Test.TestLogger(min_level=Logging.Warn)
    out = with_logger(f, lg)
    out, String[r.message for r in lg.logs if r.group == :periodic_solution]
end
run_(est) = said(() -> JDyn.occbin_filter(est, THETA))
spells(regimes) = [r[1][2][end] - 1 for r in regimes]
"Run `f` with the solver of occbin_fast.jl (default) or the other one."
function solver(f, fast::Bool)
    old = PKC._OCC_FAST[]
    PKC._OCC_FAST[] = fast
    try f() finally PKC._OCC_FAST[] = old end
end
"The path of the filter's states from the filtered state of period t if no shock arrives."
function without_shocks(res, ctx, t, periods)
    ob, r = res.occbin, ctx.r
    init = zeros(ob.n); init[r] = res.a0[:, t]
    sim = PKC.simulate(ob, zeros(1, ob.model.n_exo); init=init, periods=periods, maxit=50)
    permutedims(sim.piecewise[1:periods, r] .- ob.ys[r]'), sim
end
pkctx(est) = ((Q, Hm) = PKC.covariances(est, THETA); PKC._pkf_context(est, PKC.occbin_at(est, THETA), Q, Hm))

@testset "default is Dynare's (fast = $fast)" for fast in (true, false)
    solver(fast) do
        forget()
        res, _ = run_(pkest())
        @test maximum(abs, res.lik .- vec(PKR["lik"])) < 1e-8
        @test maximum(abs, res.a0 .- PKR["a0"]) < 1e-10
        @test maximum(abs, res.a1[:, 1:120] .- PKR["a1"]) < 1e-10
        @test spells(res.regimes) == Int.(vec(PKR["spell"]))
        @test spells(res.regimes)[75:83] == [6, 7, 3, 5, 1, 3, 0, 1, 0]
        ctx = pkctx(pkest())
        @test maximum(abs, res.a0[:, 77:82] .- without_shocks(res, ctx, 76, 6)[1]) > 0.01    # not the path that the filter's own state implies
    end
end

@testset "last_update over a gap (fast = $fast)" for fast in (true, false)
    solver(fast) do
        forget()
        est = pkest(occbin=LAST_UPDATE)
        res, _ = run_(est)
        @test spells(res.regimes)[75:83] == [6, 7, 3, 2, 1, 0, 0, 0, 0]
        ctx = pkctx(est)
        mean_, sim = without_shocks(res, ctx, 76, 7)
        @test maximum(abs, res.a0[:, 77:82] .- mean_[:, 1:6]) < 1e-12
        # the first period with data after the gap: its likelihood from the state before the gap, carried over the gap in one go
        P, reg = res.P0[76], sim.regime_history[1]
        for _ in 1:7
            T, R, _ = PKC._rule(ctx, PKC._regime_rule(res.occbin, reg, ctx.sim))
            P = T * P * T' + R * ctx.Q * R'
            reg = PKC._shift_regime(reg)
        end
        v = PKDATA[83, :] .- res.occbin.ys[est.obs_decl] .- ctx.Z * mean_[:, 7]
        F = ctx.Z * P * ctx.Z' + ctx.H
        @test spells(res.regimes)[83] == 0
        @test res.lik[83] ≈ 0.5 * (logdet(F) + dot(v, F \ v) + 3 * log(2pi)) rtol = 1e-9
    end
end

@testset "the warning (fast = $fast)" for fast in (true, false)
    solver(fast) do
        forget()
        est = pkest()
        res, texts = run_(est)
        p = res.periodic_periods
        @test p[1] == 76 && length(texts) == 1
        @test occursin("in period(s) $(PKC.period_names(p)) (counted from the first observation)", texts[1])
        for part in ("No regime there agrees with the data", "many log points", "first case", "filter.periodic_solution = false", "Pfeiffer and Ratto 2021",
                     "obc_filter='particle'", "'last_update'")
            @test occursin(part, texts[1])
        end
        @test isempty(run_(est)[2])                                   # once per model
        @test isempty(run_(pkest())[2])
        forget()
        res2, texts = run_(pkest(occbin=LAST_UPDATE))
        @test !isempty(res2.periodic_periods) && length(texts) == 1 && occursin("You chose", texts[1])
    end
end

@testset "names of periods" begin
    @test PKC.period_names([3, 5]) == "3, 5"
    @test PKC.period_names(collect(1:14)) == "1, 2, 3, 4, 5, 6, 7, 8, 9, 10 and 4 more"
    @test PKC.period_names([1, 6], PKC.string2date("2009Q1")) == "2009Q1, 2010Q2"
    @test PKC._data_date((1, 4.0)) === nothing && PKC._data_date(nothing) === nothing
    @test PKC._data_date(PKC.string2date("2009Q1")) == PKC.string2date("2009Q1")
end

@testset "without a cycle no bit changes (fast = $fast)" for fast in (true, false)
    solver(fast) do
        forget()
        res, texts = run_(pkest(PKDATA[1:75, :]))
        @test isempty(res.periodic_periods) && isempty(texts)
        data = PKDATA[1:75, :]
        data[41:43, :] .= NaN
        data[51:55, [1, 3]] .= NaN
        a, b = run_(pkest(data))[1], run_(pkest(data; occbin=LAST_UPDATE))[1]
        @test a.regimes == b.regimes
        @test all(isequal(getfield(a, k), getfield(b, k)) for k in (:lik, :a0, :a1, :P0, :P1, :v, :TT))
    end
end

"Run `f` with `replicate_dynare_bugs` set on the model (the .mod line `options_.replicate_dynare_bugs = true`, or `JDyn.load`'s keyword)."
function replicating(f)
    PKM.matlab_options["replicate_dynare_bugs"] = true
    try f() finally delete!(PKM.matlab_options, "replicate_dynare_bugs") end
end

@testset "replicate_dynare_bugs, a bad value" begin
    forget()
    replicating() do
        res, texts = run_(pkest())
        @test res.LIK ≈ sum(PKR["lik"]) atol = 1e-7
        @test !isempty(res.periodic_periods) && isempty(texts)
        @test_throws "replicate_dynare_bugs" pkest(occbin=LAST_UPDATE)
    end
    @test_throws "replicate_dynare_bugs" JDyn.smooth(PKM; data=PKDATA, occbin=LAST_UPDATE, replicate_dynare_bugs=true)
    @test_throws "'dynare' or 'last_update'" pkest(occbin=Dict{String,Any}("filter.periodic_solution_state" => "latest"))
end

@testset "periodic_solution = false rejects" begin
    res, texts = run_(pkest(occbin=Dict{String,Any}("filter.periodic_solution" => false)))
    @test res.error_code == 330 && res.error_period == 76 && isempty(texts)
end

@testset "smoother" begin
    forget()
    order = [findfirst(==(v), String.(vec(PKR["names"]))) for v in PKM.endo_names]
    sm = said(() -> JDyn.smooth(PKM; estimation=pkest(), data=PKDATA, theta=THETA))[1].occbin.smoother
    @test maximum(abs, sm.updated .+ sm.ys' .- PKR["updated"][:, order]) < 1e-9
    @test spells(sm.realtime_regime_history)[1:120] == Int.(vec(PKR["realtime"]))[1:120]
    forget()
    est = pkest(occbin=LAST_UPDATE)
    res, texts = said(() -> JDyn.smooth(PKM; estimation=est, data=PKDATA, theta=THETA, filter_step_ahead=collect(1:6)))
    sm = res.occbin.smoother
    @test sm.periodic_periods[1] == 76 && length(texts) == 1
    @test spells(sm.realtime_regime_history)[75:83] == [6, 7, 3, 2, 1, 0, 0, 0, 0]
    # the predictions 1 to 6 periods ahead from period 76, whose search cycled, start from its updated state and follow its accepted regimes
    ob = PKC.occbin_at(est, THETA)
    sim = PKC._occ_sim(PKC.occbin_options(est), "smoother")
    x, reg, ov = sm.updated[76, :], sm.realtime_regime_history[76], sm.order_var
    for j in 1:6
        reg = PKC._shift_regime(reg)
        T, _, C = PKC._regime_rule(ob, reg, sim)
        x = T * x + C
        @test maximum(abs, sm.aK[j, :, 76+j] .- x[ov]) < 1e-10
    end
end

const PPF = Dict{String,Any}("filter.particle.status" => true, "filter.particle.number_of_particles" => 100)

@testset "Dynare's particle filter" begin
    seen = Vector{Int}[]
    for fast in (true, false)
        solver(fast) do
            forget()
            est = pkest(occbin=PPF)
            res, texts = run_(est)
            @test length(texts) == 1 && startswith(texts[1], "Dynare's OccBin particle filter (ppf)")
            @test 76 in res.periodic_periods
            @test occursin("in period(s) $(PKC.period_names(res.periodic_periods))", texts[1])
            again, texts = run_(est)
            @test isempty(texts) && again.LIK == res.LIK
            @test est.periodic_counts.evaluated[] == 0                 # no report for the particle filter
            push!(seen, res.periodic_periods)
        end
    end
    @test seen[1] == seen[2]                                          # both solvers count the same periods
end

"A square root of a small proposal covariance."
smallcov() = Matrix(Diagonal((0.002 .* THETA) .^ 2))

@testset "counts and report: cycles = $cycles" for cycles in (true, false)
    forget()
    est = pkest(cycles ? PKDATA : PKDATA[1:75, :])
    mode, texts = said(() -> posterior_mode(est; x0=copy(THETA), mode_compute=4, maxiter=2, compute_hessian=false))
    r = est.periodic_report
    @test r.what == "mode search" && r.evaluated > 20 && r.evaluated <= est.periodic_counts.evaluated[]
    if cycles
        at_mode = said(() -> JDyn.occbin_filter(est, mode.x))[1].periodic_periods
        @test r.cycled >= 1 && !isempty(at_mode) && r.mode_periods == at_mode
        @test length(texts) == 2 && occursin("first case", texts[1])
        @test occursin("mode search: the regime search cycled (a periodic solution) at $(r.cycled) of $(r.evaluated)", texts[2])
        @test occursin("The mode itself has one, in period(s) $(PKC.period_names(at_mode))", texts[2])
    else
        @test r.mode_periods !== nothing
    end
    runs = map((1, 2)) do _
        before = (est.periodic_counts.evaluated[], est.periodic_counts.cycled[])
        mc, texts = said(() -> sample_posterior(est; mode=copy(THETA), cov=smallcov(), jscale=0.3, replic=15, nblocks=2, seed=3))
        c = est.periodic_report
        @test c.what == "chains" && c.evaluated >= 20
        cycles && @test c.cycled >= 1 && occursin("chains: the regime search cycled", texts[end])
        cycles || @test isempty(texts)
        c
    end
    @test runs[1] == runs[2]
    said(() -> sample_mcmc(est; mode=copy(THETA), cov=smallcov(), jscale=0.3, replic=10, nblocks=2, seed=3))
    @test est.periodic_report.what == "chains" && est.periodic_report.evaluated >= 15
    # OccBin's chains run one after the other in JDyn; copies of the estimation in other threads would count into the same numbers
    @test !isempty(PKC.parallel_objections(est))
    @test deepcopy(est).periodic_counts === est.periodic_counts
    @test PKC._report_periodic(est, "chains", 10, 0, nothing, false) === nothing
end

@testset "no report under replicate_dynare_bugs" begin
    forget()
    replicating() do
        est = pkest()
        _, texts = said(() -> sample_posterior(est; mode=copy(THETA), cov=smallcov(), jscale=0.3, replic=5, nblocks=2, seed=3))
        @test isempty(texts) && est.periodic_report === nothing
    end
end

"occest_nkm with a data file (dated or not) and `command` in place of its estimation statement; `lines` before it."
function dated_model(command; dates=true, lines="")
    d = mktempdir()
    rows = [join(vcat(dates ? ["dates"] : String[], ["yg", "inom", "pi"]), ",")]
    for i in axes(PKDATA, 1)
        head = dates ? ["$(2000 + (i - 1) ÷ 4)Q$((i - 1) % 4 + 1)"] : String[]
        push!(rows, join(vcat(head, [isnan(v) ? "NaN" : repr(v) for v in PKDATA[i, :]]), ","))
    end
    write(joinpath(d, "dataobsfile.csv"), join(rows, "\n") * "\n")
    text = read(joinpath(@__DIR__, "ref_occbin", "occest_nkm.mod"), String)
    a = findfirst("estimation(datafile", text)[1]
    write(joinpath(d, "t.mod"), text[1:a-1] * lines * command * "\n")
    joinpath(d, "t.mod")
end

@testset "dynare(): a given vector: $command, dates = $dates" for (command, dates) in (
        ("calib_smoother(datafile='dataobsfile.csv');", true), ("calib_smoother(datafile='dataobsfile.csv');", false),
        ("estimation(datafile='dataobsfile.csv', mode_compute=0, mh_replic=0, smoother, nograph, plot_priors=0);", true),
        ("estimation(datafile='dataobsfile.csv', mode_compute=0, mh_replic=0, nograph, plot_priors=0);", true))
    _, texts = said(() -> JDyn.dynare(dated_model(command; dates=dates)))
    @test length(texts) == 1
    t = texts[1]
    @test occursin("This is the result at the given parameter vector", t) && !occursin("first case", t)
    @test occursin("in period(s) 2018Q4", t) == dates
    @test occursin("(counted from the first observation)", t) == !dates
end

@testset "the line options_.occbin.filter.periodic_solution_state" begin
    line = "options_.occbin.filter.periodic_solution_state = 'last_update';\n"
    command = "estimation(datafile='dataobsfile.csv', mode_compute=0, mh_replic=0, nograph, plot_priors=0);"
    mod = dated_model(command; lines=line)
    _, texts = said(() -> JDyn.dynare(mod))
    @test length(texts) == 1 && occursin("You chose", texts[1])
    m = with_logger(() -> JDyn.load(mod), NullLogger())
    @test PKC.occbin_filter_options(m)["filter.periodic_solution_state"] == "last_update"
    est = with_logger(() -> JDyn.Estimation(m), NullLogger())
    res = said(() -> JDyn.occbin_filter(est, THETA))[1]
    @test spells(res.regimes)[75:83] == [6, 7, 3, 2, 1, 0, 0, 0, 0]
    @test_throws "replicate_dynare_bugs" JDyn.dynare(dated_model(command; lines=line); replicate_dynare_bugs=true)
end

@testset "dynare(): mode search and chains" begin
    mod = dated_model("estimation(datafile='dataobsfile.csv', mode_compute=4, optim=('MaxIter',2), cova_compute=0, mh_replic=20, mh_nblocks=1, " *
                      "mcmc_jumping_covariance=prior_variance, mh_jscale=0.02, nograph, plot_priors=0);")
    _, texts = said(() -> JDyn.dynare(mod))
    @test length(texts) == 3
    @test occursin("in period(s) 2018Q4", texts[1])
    for (t, what) in zip(texts[2:3], ("mode search", "chains"))
        @test occursin("$what: the regime search cycled", t) && occursin("The mode itself has one, in period(s) 20", t)
    end
end
