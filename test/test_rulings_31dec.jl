# Jacob's rulings of 31 December 2026 on eight points of Dynare 7.2, with Dynare's results under Octave 8.4 (ref_rulings31dec: from pydyn's tests).
isdefined(@__MODULE__, :REF) || include("common.jl")
const R31 = joinpath(@__DIR__, "ref_rulings31dec")
const J31 = JDyn.JDynCore

"The variables of MATLAB code, and the ids of the bugs whose warning was shown."
function r31_code(code, replicate)
    J31.reset_dynare_bug_warnings!()
    v = with_logger(() -> J31.mrun("d = dates('2000Q1'); a = dseries((1:8)', d, 'u'); r = d:d+7;\n" * code; rng=:octave, replicate_dynare_bugs=replicate), NullLogger())
    v, sort(J31.dynare_bugs_warned())
end
r31_dates(x) = join([J31.date2string(t, x.freq) for t in x.time], " ")
r31_seen(kind, v) = kind == "D" ? join([r31_dates(v["d"]), r31_dates(v["r"]), first(split(r31_dates(v["a"].dates), " ")), join(v["a"].name, "."), r31_dates(v["x"])], "|") :
    join(["$n=$(join(v[n].name, "."))|$(join(v[n].tex, "."))" for n in ("a", "b")], " ")

@testset "dates and series as handles: Octave's results under replicate_dynare_bugs" begin
    n = 0
    for line in eachline(joinpath(R31, "dates_series_objects.txt"))
        startswith(line, "#") && continue
        kind, code, want = strip.(split(line, " @ "))
        got = try r31_seen(kind, r31_code(String(code), true)[1]) catch e; first(sprint(showerror, e), 150) end
        got == want || println(code, "\n   Octave: ", want, "\n   JDyn:   ", got)
        @test got == want
        n += 1
    end
    @test n > 110
end

@testset "by default a shifted date and an assigned series stay as they are" begin
    v, ids = r31_code("e = d; x = +(+d); y = -d; +a.dates; c = a.dates;", false)
    @test [r31_dates(v[k]) for k in ("d", "e", "x", "y")] == ["2000Q1", "2000Q1", "2000Q3", "1999Q4"]
    @test startswith(r31_dates(v["c"]), "2000Q1 ") && ids == ["date-unary-shift-changes-operand"]
    v, ids = r31_code("c = dseries((11:18)', d, 'c', 'C'); e = c; a.v = c; a{'w'} = c; q = c.c;", false)
    @test v["a"].name == ["u", "v", "w"] && v["c"].name == v["e"].name == ["c"] && v["c"].tex == ["C"] && ids == ["dseries-assignment-renames-source"]
    @test v["a"].data[:, 2] == 11.0:18.0
    # nothing of the user's changes: no warning
    for code in ("x = +dates('2000Q3');", "x = -(d+1);", "x = +r(2);", "x = +a.init;", "a.v = a.u.log();", "a{'v'} = a{'u'};", "a.v = a + 1;", "c = dseries((1:8)', d, 'v'); a.v = c;")
        for replicate in (false, true)
            v, ids = r31_code(code, replicate)
            @test isempty(ids) && r31_dates(v["d"]) == "2000Q1"
        end
    end
end

"A run of the model file `name` of ref_rulings31dec, changed: the workspace, the ids of the bugs met, the messages."
function r31_run(name, change=identity; kw...)
    d = mktempdir()
    for f in ("bdat.m", "cdat.m", "mo2.mat"); cp(joinpath(R31, f), joinpath(d, f)); end
    write(joinpath(d, "m.mod"), change(read(joinpath(R31, name), String)))
    J31.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Info)
    ws = with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, "m.mod"); plots=false, kw...), devnull), l)
    ws, J31.dynare_bugs_warned(), [string(x.message) for x in l.logs]
end

@testset "occbin.forecast after surprises of some shocks (replicate $replicate)" for replicate in (false, true)
    line = "options_.occbin.simul.exo_pos=1:3;\n"               # Dynare stops without it
    want = matread(joinpath(R31, "fcps_octave.mat"))["oo_"]["yf"]
    ws, _, said = r31_run("fcps.mod", s -> replace(s, line => ""); replicate_dynare_bugs=replicate)
    @test ws.oo_.yf ≈ want atol = 1e-10
    @test count(contains("the forecast goes on with all of them"), said) == 1
end

@testset "conditional_forecast at the estimates of an OccBin model (replicate $replicate)" for replicate in (false, true)
    cf(set) = "conditional_forecast_paths; var y; periods 1,2; values 0.06,0.055; end;\nconditional_forecast(parameter_set=$set,controlled_varexo=(er),periods=5,replic=30);\n"
    at(tail) = s -> s[1:first(findlast("estimation(", s))-1] * "estimation(datafile=cdat,mode_compute=0,mode_file=mo2,mh_replic=0,smoother,nograph,nobs=22) y;\n" * tail
    a, _, said = r31_run("pfss.mod", at(cf("posterior_mode")); replicate_dynare_bugs=replicate, random=:octave)
    b, _, _ = r31_run("pfss.mod", at("stoch_simul(irf=0,noprint,order=1);\nsmoother2histval;\n" * cf("calibration")); replicate_dynare_bugs=replicate, random=:octave)
    @test count(startswith("conditional_forecast works with the linear model"), said) == 1
    A, B = a.oo_.conditional_forecast, b.oo_.conditional_forecast
    for part in ("cond", "uncond"), v in ("y", "p", "r", "rn", "a", "u")
        @test A[part]["Mean"][v] ≈ B[part]["Mean"][v] rtol = 1e-11
    end
    @test vec(A.cond.Mean.y)[2:3] ≈ [0.06, 0.055] atol = 1e-10
    @test vec(A.cond.Mean.r)[1:3] ≈ [0.02, -0.096203, -0.030728] atol = 1e-6             # Octave, at the calibration
end

@testset "a guess of the regimes that is longer than the window" begin
    ws, _, _ = r31_run("ob5a.mod", s -> first(split(s, "varobs")) * "occbin_setup;\n")
    ob = JDyn.Occbin(ws.model); shock = [-0.1 0.0 0.0]
    want = JDyn.simulate(ob, shock; periods=30)
    @test want.regime_history == [[([1, 0], [1, 12])]]
    for n in (1, 5, 10, 20)
        got = JDyn.simulate(ob, shock; periods=2, check_ahead_periods=n, init_regime=want.regime_history)
        @test got.regime_history == want.regime_history
        @test got.piecewise[1:2, :] ≈ want.piecewise[1:2, :] atol = 1e-14
    end
    @test_throws J31.OccbinHorizonError JDyn.simulate(ob, shock; periods=2, check_ahead_periods=5, init_regime=want.regime_history, replicate_dynare_bugs=true)
end

@testset "the OccBin smoother with a short window" begin
    cut(s) = first(split(s, "shock_decomposition"))
    want, _, _ = r31_run("ob5a.mod", cut)
    got, _, _ = r31_run("ob5a.mod", s -> replace(cut(s), "occbin_setup;" => "occbin_setup(smoother_check_ahead_periods=3);"))
    for v in ("y", "a", "u", "r")
        @test got.oo_.SmoothedVariables[v] ≈ want.oo_.SmoothedVariables[v] atol = 1e-12
    end
end

@testset "occbin.squeeze_shock_decomposition without q2a (replicate $replicate)" for replicate in (false, true)
    line(before) = "oo_=occbin.shock_decomposition(oo_,M_,options_);\n$before[oo_,options_]=occbin.squeeze_shock_decomposition(M_,oo_,options_,{'y'});\n"
    a, b = [r31_run("ob5a.mod", s -> s * line(x); replicate_dynare_bugs=replicate)[1].oo_ for x in ("", "options_.plot_shock_decomp.q2a=0;\n")]
    full = r31_run("ob5a.mod", s -> s * "oo_=occbin.shock_decomposition(oo_,M_,options_);\n"; replicate_dynare_bugs=replicate)[1].oo_
    for get_ in (o -> o.shock_decomposition, o -> o.occbin.smoother.decomp, o -> o.occbin.linear_smoother.decomp, o -> o.occbin.smoother.wdecomp)
        @test size(get_(a), 1) == 1 && get_(a) == get_(b) && get_(a) == get_(full)[1:1, :, :]
    end
end
