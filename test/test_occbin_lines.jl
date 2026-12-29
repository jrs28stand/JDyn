# options_.occbin.* lines: the likelihood's settings (status, filter.guess_regime, init_regime_history, ...), heteroskedastic_filter in the piecewise Kalman filter,
# and the smoother's linear_smoother and store_results, against Dynare 7.2 under Octave 8.4 (ref_occbin_opts: a, h, c, inr, s1 to s4). JDyn has two versions of the
# filter: every case runs in both, also on data for which the search for the regimes cycles.
using Test; include("common.jl")
const JC = JDyn.JDynCore
const OREF = joinpath(@__DIR__, "ref_occbin_opts")
quiet(f) = with_logger(f, NullLogger())
"A copy of <case>.mod up to the MATLAB lines that made the reference, with `lines` before the estimation or calib_smoother command."
function mod_copy(case, lines=""; stop="O=options_;", at="estimation(")
    d = mktempdir(); cp(joinpath(OREF, "simdata.mat"), joinpath(d, "simdata.mat"))
    s = String(first(split(read(joinpath(OREF, case * ".mod"), String), stop)))
    write(joinpath(d, case * ".mod"), replace(s, at => lines * "\n" * at; count=1))
    joinpath(d, case * ".mod")
end
exactly(f, on) = (JDyn.set_octave_exact!(on); try; f(); finally; JDyn.set_octave_exact!(false); end)

@testset "OccBin option lines" begin
rows = (Dict{String,Any}(), Dict{String,Any}("likelihood.status" => false), Dict{String,Any}("filter.guess_regime" => true), Dict{String,Any}(),
        Dict{String,Any}("likelihood.first_period_occbin_update" => 25), Dict{String,Any}("likelihood.use_updated_regime" => false),
        Dict{String,Any}("filter.guess_regime" => true, "filter.use_relaxation" => true))
GC.gc()
@testset "likelihood: $case ($(exact ? "Octave mode" : "default"))" for case in ("a", "h", "c"), exact in (true, false)
    r = matread(joinpath(OREF, case * "_lk.mat"))
    quiet() do; exactly(exact) do
        m = JDyn.load(mod_copy(case))
        for (k, o) in enumerate(rows)
            est = JDyn.Estimation(m; occbin=o)
            for (i, x) in enumerate(r["P0"])
                v = JDyn.log_posterior(est, [x])
                @test isapprox(v, r["Lk"][k, i]; rtol=1e-9)
                isapprox(v, r["Lk"][k, i]; rtol=1e-9) || println(case, " row ", k, " theta ", x, ": ", v, " ", r["Lk"][k, i])
            end
        end
    end; end
end
GC.gc()
@testset "initial regimes ($(exact ? "Octave mode" : "default"))" for exact in (true, false)
    r = matread(joinpath(OREF, "inr_lk.mat"))
    b, z = ([1, 0], [1, 9]), ([0], [1])
    rh = [[b], [([1, 0], [1, 8])], [z]]
    rl = [q in 20:23 ? [([1, 0], [1, 27 - q])] : q == 1 ? [b] : q == 2 ? [([1, 0], [1, 8])] : [z] for q in 1:30]
    os = (Dict{String,Any}("likelihood.init_regime_history" => rh), Dict{String,Any}("likelihood.init_binding_indicator" => [0, 1, 1, 1, 0, 0]),
          Dict{String,Any}("likelihood.init_regime_history" => rl, "likelihood.first_period_occbin_update" => 20))
    quiet() do; exactly(exact) do
        m = JDyn.load(mod_copy("inr"; stop="rh(1)"))
        for (k, o) in enumerate(os), (i, x) in enumerate(r["P0"])
            @test isapprox(JDyn.log_posterior(JDyn.Estimation(m; occbin=o), [x]), r["Lk"][k, i]; rtol=1e-9)
        end
        o = Dict{String,Any}("likelihood.init_regime_history" => rh, "likelihood.first_period_occbin_update" => 20)
        @test_throws JDyn.EstimationError JDyn.log_posterior(JDyn.Estimation(m; occbin=o), [0.7])          # Dynare: regimes_(21): out of bound
    end; end
end
GC.gc()
@testset "the lines through load and dynare()" begin
    r = matread(joinpath(OREF, "a_lk.mat"))["Lk"]
    line = "options_.occbin.likelihood.status=false;"
    quiet() do
        @test isapprox(JDyn.log_posterior(JDyn.Estimation(JDyn.load(mod_copy("a", line))), [0.7]), r[2, 1]; rtol=1e-9)
        ws = JDyn.dynare(mod_copy("a", line))
        @test ws.options_.occbin.likelihood.status == false
        # mode_compute = 0 stores nothing about the value: a second estimation object from the live options_
        est = JDyn.Estimation(ws.model; occbin=JC._occbin_overrides(ws))
        @test isapprox(JDyn.log_posterior(est, [0.7]), r[2, 1]; rtol=1e-9)
    end
    for f in ("occbin.likelihood.piecewise_only", "occbin.simul.irfshock", "occbin.shock_decomp.i_var"); @test JC.classify_option_field(f)[1] === :noeffect; end
    for f in ("occbin.likelihood.status", "occbin.filter.guess_regime", "occbin.smoother.linear_smoother", "occbin.smoother.store_results"); @test JC.classify_option_field(f) === nothing; end
end
GC.gc()
@testset "smoother: linear_smoother, store_results, init_regime_history" begin
    for case in ("s1", "s2", "s4"), exact in (true, false)
        r = matread(joinpath(OREF, case * "_ref.mat"))
        ws = quiet() do; exactly(() -> JDyn.dynare(mod_copy(case)), exact); end
        oo = ws.oo_
        @test maximum(abs, oo.SmoothedVariables.pi - r["y"]) < 1e-9 && maximum(abs, oo.SmoothedShocks.e_u - r["e"]) < 1e-9
        @test maximum(abs, oo.FilteredVariables.y - r["f"]) < 1e-9 && maximum(abs, oo.UpdatedVariables.r - r["u"]) < 1e-9
        @test [last(vec(s.regimestart)) for s in oo.occbin.smoother.realtime_regime_history.items] == vec(r["rt"])
        @test haskey(oo.occbin, "linear_smoother") == (case != "s1")
        @test haskey(oo.occbin.smoother, "alphahat") == (case != "s2") && haskey(oo.occbin.smoother, "regime_history_iter")
    end
    @test_throws "store_results" quiet(() -> JDyn.dynare(mod_copy("s3")))
end
# heteroskedastic_filter: the fast filter against the exact one, on data for which the regime search cycles too
GC.gc()
@testset "changing variances: both filters" begin
    P = joinpath(@__DIR__, "ref_occbin")
    r = matread(joinpath(P, "occest_nkm_lik.mat")); d = Matrix{Float64}(r["data"])
    dir = mktempdir(); T = size(d, 1)
    s = read(joinpath(P, "occest_nkm.mod"), String)
    m0 = quiet(() -> load_copy(joinpath(P, "occest_nkm.mod")))
    write(joinpath(dir, "n.mod"), s * "\nheteroskedastic_shocks;\nvar $(m0.exo_names[1]); periods 5:20 40:50; scales 2 0.3;\nvar $(m0.exo_names[2]); periods 30:45; scales 3;\nend;\n")
    m = quiet(() -> JDyn.load(joinpath(dir, "n.mod")))
    est_(data, kw...) = quiet(() -> JDyn.Estimation(m; data=data, nobs=T, first_obs=1, mode_compute=0, mh_replic=0, heteroskedastic_filter=true, occbin=Dict{String,Any}(kw...)))
    mean_ = sum(d; dims=1) ./ T; sd = sqrt.(sum(abs2, d .- mean_; dims=1) ./ T)
    ncyc = n = 0
    for q in 1:24
        q % 4 == 0 && GC.gc()                                     # keeps the test's memory down
        data = d .* (0.8 + 0.06q) .+ 0.25 .* sd .* [1.4 * sin(12.9898 * i * q + 78.233 * j * i) for i in axes(d, 1), j in axes(d, 2)]
        est, strict = est_(data), est_(data, "filter_periodic_solution" => false)
        X = size(r["X"], 1) == est.n ? r["X"] : Matrix(r["X"]'); x = X[:, 1+q%size(X, 2)]
        a = JDyn.occbin_filter(est, x)
        JC._OCC_FAST[] = false
        b, c = try; JDyn.occbin_filter(est, x), JDyn.occbin_filter(strict, x); finally; JC._OCC_FAST[] = true; end
        @test a.error_code == b.error_code && a.error_period == b.error_period
        (b.error_code == 0 && abs(b.LIK) < 1e8) || continue        # (some of these data sets drive the state out of all bounds after a cycle: nothing to compare)
        n += 1; ncyc += c.error_code == 330
        @test isapprox(a.LIK, b.LIK; rtol=1e-7) && maximum(abs, a.a0 - b.a0) < 1e-6 * (1 + maximum(abs, b.a0))
        # the early rejection's bound reads the changing variances too: a value that is not rejected is the full one
        e = JDyn.occbin_filter(est, x; base_value=-a.LIK - 50); @test e.LIK ≈ a.LIK && e.rejected_at == 0
    end
    println("changing variances: ", ncyc, " cycling of ", n, " data sets")
    @test ncyc >= 2
end
GC.gc()
@testset "restrict_state_space with the inversion filter, prior restrictions with estimated initial states" begin
    # Octave (q3 of ref_occbin_bands): the kernel is the same with and without the line
    d = mktempdir(); foreach(f -> cp(joinpath(@__DIR__, "ref_occbin_bands", f), joinpath(d, f)), ("q3.mod", "simdata.mat"))
    m = quiet(() -> JDyn.load(joinpath(d, "q3.mod")))
    k(o) = quiet(() -> JDyn.log_posterior(JDyn.Estimation(m; occbin=o), [0.6]))
    a = k(Dict{String,Any}())
    @test a ≈ -218960.784510803 rtol = 1e-9
    @test k(Dict{String,Any}("likelihood.restrict_state_space" => false)) == a
    # bf.mod estimates its initial states; the routine's value is added to the kernel (dsge_likelihood.m)
    b = quiet(() -> load_copy(joinpath(@__DIR__, "obc", "est", "bf.mod")))
    dd = matread(joinpath(@__DIR__, "obc", "est", "occest_bf_data.mat"))
    est = quiet(() -> JDyn.Estimation(b; data=hcat(Float64.(vec(dd["q"])), Float64.(vec(dd["r"]))), mode_compute=0, mh_replic=0))
    @test length(est.x0) > 5                                       # the initial states are among the parameters
    v = JDyn.log_posterior(est, est.x0)
    est.prior_restrictions = (e, th) -> 1.5
    @test isfinite(v) && JDyn.log_posterior(est, est.x0) ≈ v + 1.5
end
end
