# options_.occbin.*.max_rule_size: a regime guess whose decision rules explode is a failed evaluation (JDyn's and pydyn's own; Inf: as Dynare). After pydyn's tests/test_max_rule_size.py,
# with its model: a very persistent slump at the bound, in which OccBin accepts a path on which x is -3e9.
using Test; include("common.jl")
using Logging
const MR = JDyn.JDynCore
const MR_TEXT = read(joinpath(@__DIR__, "data", "absorbing_bound.mod"), String)
const MR_SHOCK = [-0.22 0.0]
function mr_model(; scale=1, extra="")
    d = mktempdir(); write(joinpath(d, "m.mod"), "@#define SCALE = $scale\n" * MR_TEXT * extra)
    with_logger(() -> JDyn.load(joinpath(d, "m.mod")), NullLogger())
end
function mr_error(f)
    try f(); nothing catch e; e end
end
"In the default mode with and without the fast solver of the filters, and in Octave mode."
function mr_ways(f)
    for way in (:fast, :general, :octave)
        MR._OCC_FAST[] = way != :general; MR.set_octave_exact!(way == :octave)
        try
            @testset "$way" begin f() end
        finally
            MR._OCC_FAST[] = true; MR.set_octave_exact!(false)
        end
    end
end

@testset "simulation" begin
    mr_ways() do
        ob = MR.Occbin(mr_model())
        e = mr_error(() -> MR.simulate(ob, MR_SHOCK; periods=30))
        @test e isa MR.OccbinExplosionError && MR.error_flag(e) == 314 && e.period == 1
        @test occursin(r"explode \(error 314\).*7[23] periods the rule of [xz].*max_rule_size", sprint(showerror, e))
        free = MR.simulate(ob, MR_SHOCK; periods=30, max_rule_size=Inf)
        @test free.regime_history[1] == [([1, 0], [1, 83])] && minimum(free.piecewise) < -1e7
        @test_throws MR.OccbinExplosionError MR.simulate(ob, MR_SHOCK; periods=30, max_rule_size=1e10)       # after the rules have been kept without a limit
        small = MR.simulate(ob, 0.5 .* MR_SHOCK; periods=30)                                                    # nothing changes where nothing explodes
        @test small.piecewise == MR.simulate(ob, 0.5 .* MR_SHOCK; periods=30, max_rule_size=Inf).piecewise
        @test_throws MR.OccbinExplosionError MR.simulate(ob, MR_SHOCK; periods=30, max_rule_size=50)
        for v in (-1, "big", NaN); @test_throws "max_rule_size" MR.simulate(ob, MR_SHOCK; max_rule_size=v); end
        # Dynare has no limit
        ob = MR.Occbin(mr_model())
        @test MR.simulate(ob, MR_SHOCK; periods=30, replicate_dynare_bugs=true).regime_history[1] == [([1, 0], [1, 83])]
        @test_throws MR.OccbinExplosionError MR.simulate(ob, MR_SHOCK; periods=30)                             # the setting is back
    end
end

@testset "the limit grows with the units" begin
    # z in units a hundred million times smaller: its ordinary rule has entries of 1e8 and more, and the same guesses are accepted
    a, b = MR.Occbin(mr_model()), MR.Occbin(mr_model(scale=100000000))
    @test maximum(abs, b.Q) > 1e8 && maximum(MR._rule_limit(b)) > 1e18 && minimum(MR._rule_limit(b)) < 1e11
    kw = (; periods=30, max_check_ahead_periods=200)
    for ob in (a, b); @test_throws MR.OccbinExplosionError MR.simulate(ob, 2 .* MR_SHOCK; kw...); end
    ra, rb = (MR.simulate(ob, 0.85 .* MR_SHOCK; kw...) for ob in (a, b))
    @test ra.regime_history[1][1][2][end] > 50 && ra.regime_history == rb.regime_history
end

@testset "the option in a .mod file" begin
    ob = MR.Occbin(mr_model(extra="options_.occbin.simul.max_rule_size = Inf;\n"))
    @test minimum(MR.simulate(ob, MR_SHOCK; periods=30).piecewise) < -1e7
    shocks = "shocks(surprise);\nvar eg; periods 1; values -0.22;\nend;\noccbin_setup(simul_periods=30);\n"
    d = mktempdir()
    write(joinpath(d, "a.mod"), MR_TEXT * shocks * "options_.occbin.simul.max_rule_size = Inf;\noccbin_solver;\nlow = min(oo_.occbin.simul.piecewise(:,1));\n")
    write(joinpath(d, "b.mod"), MR_TEXT * shocks * "occbin_solver;\n")
    ws = with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "a.mod"); plots=false), devnull), NullLogger())
    @test minimum(ws.oo_.occbin.simul.piecewise) < -1e7
    @test_throws "max_rule_size" with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "b.mod"); plots=false), devnull), NullLogger())
    @test_throws MR.OccbinExplosionError MR.irf_occbin(MR.Occbin(mr_model()); periods=100, shocksize=[0.22, 0.01], exo_names=["eg", "er"], shocksigns=["neg"], maxit=100)
end

"x at -0.1 and r at 0, then what the exploding path predicts."
mr_data() = (Y = zeros(12, 2); Y[:, 1] .= -0.1; Y[6:end, 1] .= -1e8; Y[6:end, 2] .= -0.25; Y)
@testset "estimation, inversion filter = $ivf" for ivf in (false, true)
    mr_ways() do
        m = mr_model(); est(; o...) = with_logger(() -> JDyn.Estimation(m; data=mr_data(), first_obs=1, nobs=12, mode_compute=0, mh_replic=0,
                                                                          occbin=Dict{String,Any}("likelihood.inversion_filter" => ivf, (String(k) => v for (k, v) in o)...)), NullLogger())
        e = est(); log = Test.TestLogger()
        @test with_logger(() -> (JDyn.log_likelihood(e, e.x0), JDyn.log_likelihood(e, e.x0)), log) == (-Inf, -Inf)
        @test count(l -> occursin("max_rule_size", string(l.message)), log.logs) == 1
        @test occursin("explode (error 314)", e.last_info)
        e = est(; Symbol("likelihood.max_rule_size") => Inf)
        with_logger(() -> JDyn.log_likelihood(e, e.x0), NullLogger())
        @test !occursin("314", e.last_info) && !occursin("max_rule_size", e.last_info)          # whatever OccBin makes of it, but not this
    end
    m = mr_model()
    @test_throws "max_rule_size" JDyn.Estimation(m; data=mr_data(), first_obs=1, nobs=12, mode_compute=0, mh_replic=0, occbin=Dict{String,Any}("likelihood.max_rule_size" => "big"))
end

@testset "estimation settings from the file" begin
    m = mr_model(extra="options_.occbin.likelihood.max_rule_size = 1e12;\noptions_.occbin.smoother.max_rule_size = Inf;\n")
    o = MR.occbin_filter_options(m)
    @test o["likelihood.max_rule_size"] == 1e12 && o["smoother.max_rule_size"] == Inf
end
