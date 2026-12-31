# Decompositions that go beyond the sample (docs/FORECAST_DECOMPOSITIONS.md): options_.shock_decomp.forecast_periods, the forecasts of shock_decomposition(forecast_type=...), the
# starting values of smoother2histval, the dates of the figures, and dated rows of an Excel sheet without numbers. The checks are pydyn's (tests/test_forecast_decompositions.py,
# tests/test_list57_figures.py); Dynare's numbers are those of Dynare 7.2 under Octave 8.4.
include("common.jl")
import MAT
isdefined(@__MODULE__, :JC) || (const JC = JDyn.JDynCore)
const FDREF = joinpath(@__DIR__, "ref_optrest", "shockdec")
const FDTEXT = read(joinpath(FDREF, "r0.mod"), String)
const FDBASE = first(split(FDTEXT, "shock_decomposition("))
const FDQ = let d = MAT.matread(joinpath(FDREF, "q.mat")); [k => vec(Float64.(d[k])) for k in ("y", "p") if haskey(d, k)]; end
const FDN = 8
const SET = "options_.shock_decomp.forecast_periods = $FDN;\n"
const SD = "shock_decomposition(datafile=q, parameter_set=calibration, nograph) y p r;\n"
const ICD = "initial_condition_decomposition y;\n"
const FORECAST = "shock_decomposition(datafile=q, parameter_set=calibration, forecast_type=unconditional, nograph) y p r a;\n"
const CALIB = "calib_smoother(datafile=q) y p r a;\n"
q3(i) = "$(1990 + (i + 2) ÷ 4)Q$((i + 2) % 4 + 1)"              # i = 0, 1, ...: from 1990Q3

"The run of `text`, the ids of the bugs it met and its warnings: q.mat with `missing_` rows of NaN at the end, after the rows of `future`."
function fd_run(text; missing_=0, future=nothing, data=FDQ, dates=nothing, exact=false, rep=false, files=(), dir=mktempdir(), kw...)
    x = [k => vcat(v, future === nothing ? Float64[] : future[k], fill(NaN, missing_)) for (k, v) in data]
    MAT.matwrite(joinpath(dir, "q.mat"), Dict(k => reshape(v, :, 1) for (k, v) in x))
    if dates !== nothing
        open(joinpath(dir, "q.csv"), "w") do io
            println(io, ",", join(first.(x), ","))
            for i in eachindex(x[1][2]); println(io, dates(i - 1), ",", join([isnan(v[i]) ? "" : repr(v[i]) for (_, v) in x], ",")); end
        end
        text = replace(text, "datafile=q" => "datafile='q.csv'")
    end
    foreach(((n, c),) -> write(joinpath(dir, n), c), files)
    write(joinpath(dir, "m.mod"), text)
    was = JDyn.set_octave_exact!(exact)
    logs, ws = try
        Test.collect_test_logs(; min_level=Logging.Warn) do
            redirect_stdout(() -> dynare(joinpath(dir, "m.mod"); display=false, replicate_dynare_bugs=rep, kw...), devnull)
        end
    finally
        JDyn.set_octave_exact!(was)
    end
    (ws=ws, ids=JC.dynare_bugs_warned(), said=[string(l.message) for l in logs], dir=dir)
end
fd_error(text; kw...) = try fd_run(text; kw...); "" catch e; e isa InterruptException && rethrow(); sprint(showerror, e) end
fdz(r, f="shock_decomposition") = r.ws.oo_[f]
fdc(r, kind="unconditional") = r.ws.oo_.forecast_shock_decomposition[kind]
fdiff(a, b) = size(a) == size(b) ? maximum(abs, a - b) : Inf
starts(r) = filter(s -> occursin("does not start from the end of the sample", s), r.said)

@testset "the setting gives what rows of missing data give: $case, $(exact ? "Octave" : "default") mode" for exact in (false, true), (case, extra) in (
        "plain" => "", "redux" => "options_.smoother_redux = true;\n", "diffuse" => "options_.diffuse_filter = true;\n", "init_state" => "options_.shock_decomp.init_state = 3;\n",
        "univariate" => "options_.kalman_algo = 2;\n", "trends" => "observation_trends; y (0.001); p (0.002); end;\n", "prefilter" => "options_.prefilter = 1;\n",
        "initial" => "filter_initial_state; a(0) = 0.05; end;\n",
        "heteroskedastic" => "heteroskedastic_shocks; var ea; periods 5:10, 38:42; values 0.05, 0.03; end;\noptions_.heteroskedastic_filter = true;\n",
        "errors" => "shocks; var y; stderr 0.003; end;\n", "nobs" => "options_.first_obs = 5;\n")
    text = FDBASE * extra
    a, b, c = fd_run(text * SET * SD * ICD; exact=exact, rep=exact), fd_run(text * SD * ICD; missing_=FDN, exact=exact, rep=exact), fd_run(text * SD * ICD; exact=exact, rep=exact)
    for f in ("shock_decomposition", "initval_decomposition")
        T = size(fdz(c, f), 3)
        @test size(fdz(a, f), 3) == T + FDN
        @test fdiff(fdz(a, f), fdz(b, f)) < 2e-15
        @test fdz(a, f)[:, :, 1:T] == fdz(c, f)                  # the sample's part does not change
        @test maximum(abs, fdz(a, f)[1, end, T+1:end]) > 1e-4
    end
    @test !any(occursin("forecast_periods"), a.said)
end

@testset "a future that is partly known, nobs, another parameter set" begin
    future = Dict("y" => fill(NaN, 4), "p" => [0.001, 0.002, 0.003, 0.004])
    a, b = fd_run(FDBASE * SET * SD; future=future), fd_run(FDBASE * SD; future=future, missing_=FDN)
    @test size(fdz(a), 3) == 44 + FDN && fdiff(fdz(a), fdz(b)) < 2e-15
    @test maximum(abs, fdz(a)[2, end, 41:44] - future["p"]) < 1e-14
    c, d = fd_run(FDBASE * SET * replace(SD, "datafile=q" => "datafile=q, nobs=40"); future=future), fd_run(FDBASE * SET * SD)
    @test fdz(c) == fdz(d)
    est = "estimated_params; stderr ea, 0.02, normal_pdf, 0.02, 0.001; stderr ey, 0.01, normal_pdf, 0.015, 0.001; end;\n"
    text = FDBASE * est * "%s" * replace(SD, "calibration" => "prior_mean") * CALIB
    a, b, c = fd_run(replace(text, "%s" => SET)), fd_run(replace(text, "%s" => ""); missing_=FDN), fd_run(replace(text, "%s" => ""))
    @test fdiff(fdz(a), fdz(b)) < 2e-15 && fdiff(fdz(a), fdz(d)) > 1e-4
    for f in ("SmoothedVariables", "SmoothedShocks", "UpdatedVariables"), v in keys(c.ws.oo_[f])
        @test isequal(a.ws.oo_[f][v], c.ws.oo_[f][v])            # what calib_smoother stores does not see the setting
    end
end

const COND = "conditional_forecast_paths; var r; periods 1:4; values 0.03; var y; periods 1:4; values 0.01; var a; periods 1:4; values 0.005; end;\n" *
             "conditional_forecast(parameter_set=calibration, controlled_varexo=(%s), periods=8);\n" * replace(FORECAST, "unconditional" => "conditional")

@testset "the ways of the guide: a path given to one shock, a conditional forecast" begin
    nan = fill(NaN, 4)
    data = vcat(FDQ, "r" => fill(NaN, 40))
    het = "heteroskedastic_shocks; var ea; periods 41:44; values 0; var ey; periods 41:44; values 0; end;\noptions_.heteroskedastic_filter = true;\n"
    r = fd_run(replace(FDBASE, "varobs y p;" => "varobs y p r;") * het * "options_.shock_decomp.forecast_periods = 4;\n" * SD; data=data, future=Dict("y" => nan, "p" => nan, "r" => fill(0.03, 4)))
    x = fdz(r)
    @test maximum(abs, x[4, end, 41:44] .+ 0.02 / 0.75 .- 0.03) < 1e-12
    @test maximum(abs, x[3, 1, 41:44] - x[3, 1, 40] .* 0.8 .^ (1:4)) < 1e-14 && size(x, 3) == 48 && maximum(abs, x[4, 3, 41:44]) > 1e-3
    d = fd_run(FDBASE * CALIB * replace(COND, "%s" => "ep, ey, ea"))
    t = only(starts(d))
    @test occursin("forecast_type=conditional", t) && occursin("between calib_smoother and conditional_forecast.", t) && !occursin("forecast_periods", t)
    c = fd_run(FDBASE * CALIB * "smoother2histval;\n" * replace(COND, "%s" => "ep, ey, ea"))
    @test isempty(starts(c))
    b = fdc(c, "conditional")
    @test maximum(abs, b[[4, 1, 3], end, 41:44] .+ [0.02 / 0.75, 0, 0] .- [0.03, 0.01, 0.005]) < 1e-10
    @test maximum(abs, b[:, end-1, 41:end]) < 1e-7                # it starts from the end of the sample
    # one controlled shock (conditional-decomposition-all-shocks)
    one_ = FDBASE * CALIB * "smoother2histval;\nconditional_forecast_paths; var r; periods 1:4; values 0.03; end;\n" *
           "conditional_forecast(parameter_set=calibration, controlled_varexo=(ep), periods=8);\n" * replace(FORECAST, "unconditional" => "conditional")
    r = fd_run(one_)
    @test r.ids == ["conditional-decomposition-all-shocks"]
    x = fdc(r, "conditional")
    @test maximum(abs, x[3, 1, 41:end] - x[3, 1, 40] .* 0.8 .^ (1:8)) < 1e-15 && maximum(abs, x[4, 3, 41:44]) > 1e-3 && maximum(abs, x[:, 4, 41:end]) < 2e-3
    @test occursin("ea", fd_error(one_; rep=true))
end

@testset "against forecast_type, and a forecast that does not continue the sample" begin
    fc = "forecast(periods=$FDN, nograph) y p r a;\n"
    a, b = fd_run(FDBASE * SET * SD), fd_run(FDBASE * CALIB * "smoother2histval;\n" * fc * FORECAST)
    @test fdiff(fdz(a), fdc(b)) < 2e-15 && isempty(starts(b)) && isempty(b.ids)
    for rep in (false, true)
        r = fd_run(FDBASE * CALIB * fc * FORECAST * FORECAST; rep=rep)
        t = only(starts(r))                                      # once in a run
        @test all(s -> occursin(s, t), ("smoother2histval;", "forecast_periods = 8;", "Initial values", "period 40", "steady state")) && !occursin("histval or", t)
        @test maximum(abs, fdc(r)[1, end-1, 41:end]) > 1e-3
    end
    t = only(starts(fd_run(FDBASE * "histval; a(0) = 0.01; end;\n" * CALIB * fc * FORECAST; dates=q3)))
    @test occursin("values of histval", t) && occursin("2000Q2", t)
    two = "stoch_simul(order=2, irf=0, noprint, nograph);\n"      # order 2: the paths differ for another reason too; the starting values decide
    @test length(starts(fd_run(FDBASE * CALIB * two * fc * FORECAST))) == 1
    @test isempty(starts(fd_run(FDBASE * CALIB * "smoother2histval;\n" * two * fc * FORECAST)))
end

@testset "smoother2histval with observation trends" begin
    trends = "observation_trends; y (0.001); p (0.002); end;\n"
    text = FDBASE * trends * CALIB * "smoother2histval;\nforecast(periods=$FDN, nograph) y p r a;\n"
    a, s, r = fd_run(text * FORECAST), fd_run(FDBASE * trends * SET * SD), fd_run(text * FORECAST; rep=true)
    @test a.ids == ["smoother2histval-observation-trends"] && isempty(starts(a)) && fdiff(fdz(s), fdc(a)) < 2e-15
    t = only(starts(r))
    @test occursin("smoother2histval does not help", t) && occursin("forecast_periods = 8;", t) && r.ids == ["smoother2histval-observation-trends"]
    first_(x) = [vec(x.ws.oo_.forecast.Mean[v])[1] for v in ("y", "p", "a", "r")]
    @test maximum(abs, first_(r) - [-3.3329e-02, -1.6704e-02, -2.2507e-02, 3.4197e-03]) < 1e-6           # Octave
    @test maximum(abs, first_(a) - [-0.053329, -0.070704, -0.022507, -0.023580]) < 1e-6
    @test fd_run(FDBASE * trends * CALIB * "smoother2histval(period=20, outfile=h);\n").ids == ["smoother2histval-observation-trends"]
    @test isempty(fd_run(FDBASE * trends * CALIB * "smoother2histval(invars=(a));\n").ids) && isempty(fd_run(FDBASE * CALIB * "smoother2histval;\n").ids)
end

@testset "every variable has its own forecast (forecast-decomposition-list), order $order: forecast of $fc, list $sd" for order in (1, 2), (fc, sd) in (("y p r a", "r"), ("r", "r"), ("r", "y r"))
    two = order == 2 ? "stoch_simul(order=2, irf=0, noprint, nograph);\n" : ""
    text(f, l) = replace(FDBASE, "r = 0.02" => "r = 0.1*a(-2) + 0.02") * CALIB * "smoother2histval;\n" * two * "forecast(periods=8, nograph) $f;\n" * replace(FORECAST, "y p r a;" => "$l;")
    full, one_ = fd_run(text("y p r a", "y p r a")), fd_run(text(fc, sd))
    @test count(==("forecast-decomposition-list"), one_.ids) == 1 && fdiff(fdc(one_), fdc(full)) < 2e-15
    @test size(fdc(one_), 1) == 5 && minimum(abs, fdc(one_)[:, end, 41]) > 1e-4                         # the auxiliary variable too
    if order == 2                                   # linear equations: Dynare's stoch_simul(order=2) leaves no ghs2, and `forecast` stops (Octave, 31 December)
        @test occursin("structure has no member 'ghs2'", fd_error(text(fc, sd); rep=true))
    elseif sd == "r"
        old = fd_run(text(fc, sd); rep=true)
        @test "forecast-decomposition-list" in old.ids && all(iszero, fdc(old)[[1, 2, 3, 5], end, 41:end]) && fdc(old)[4, :, :] == fdc(full)[4, :, :]
    else
        @test occursin("non-existent field 'y'", fd_error(text(fc, sd); rep=true))
    end
end

@testset "a forecast that is not of this run" begin
    r = fd_run(FDBASE * CALIB * "smoother2histval;\nforecast(periods=8, nograph) r;\noo_.forecast.Mean.r = oo_.forecast.Mean.r + 1;\n" * replace(FORECAST, "y p r a;" => "r;"))
    t = only(filter(s -> occursin("NaN", s), r.said))
    @test occursin("no forecast of y, p, a.", t)
    x = fdc(r)
    @test all(isnan, x[1:3, end-1:end, 41:end]) && all(isfinite, x[:, 1:end-2, :]) && all(isfinite, x[4, :, :]) && all(isfinite, x[:, :, 1:40])
end

const FDML = "estimated_params; stderr ea, 0.01, 0.0001, 1; end;\n"
const FDEST = "estimated_params; stderr ea, 0.01, inv_gamma_pdf, 0.01, 0.1; end;\n"
const FDTR = "observation_trends; y (0.001); p (0.002); end;\n"
@testset "the forecasts of an estimation, $(ml ? "maximum likelihood" : "Metropolis")" for ml in (true, false)
    est(l) = (ml ? FDML : FDEST) * "estimation(datafile=q, order=1, mode_compute=4, forecast=8, smoother, nograph, mh_nblocks=1, mh_replic=$(ml ? 0 : 200)) $l;\n" *
             replace(FORECAST, "calibration" => ml ? "mle_mode" : "posterior_mean", "y p r a;" => "$l;")
    a, b = fd_run(FDBASE * est("y p r a")), fd_run(FDBASE * est("r"))
    @test "forecast-decomposition-list" in b.ids && !any(s -> occursin("NaN in the forecast", s), b.said)
    @test fdiff(fdc(b), fdc(a)) < 1e-14 && abs(fdc(b)[1, end, 41]) > 1e-3
end

@testset "trends and data means after an estimation (forecast-decomposition-trend): $options $listed" for (trends, options, theirs) in (
        (FDTR, "", 0.041), ("", ", prefilter=1", -0.004169), (FDTR, ", prefilter=1, first_obs=5", 0.013410)), listed in ("y p r a", "r")
    first_ = occursin("first_obs", options) ? ", first_obs=5" : ""
    listed == "r" && occursin("prefilter", options) && (listed = "y p")                    # Dynare's forecast needs the observed variables in the list
    est(more) = "estimation(datafile=q, order=1, mode_compute=4$more, smoother, nograph$options) $listed;\n"
    text = FDBASE * trends * FDML * est(", forecast=8")
    dec = replace(FORECAST, "calibration" => "mle_mode$first_")
    a = fd_run(text * replace(dec, "y p r a;" => "$listed;"))
    s = fd_run(FDBASE * trends * FDML * est("") * SET * replace(SD, "calibration" => "mle_mode$first_"))
    @test fdiff(fdc(a), fdz(s)) < 1e-14
    @test ("forecast-decomposition-trend" in a.ids) == (listed != "r")
    if listed == "y p r a"
        b = fd_run(text * dec; rep=true)
        @test "forecast-decomposition-trend" in b.ids && isapprox(fdc(b)[1, end-1, end-7], theirs; atol=2e-6)       # Octave
    end
    occursin("prefilter", options) || @test !("forecast-decomposition-trend" in fd_run(text * "forecast(periods=8, nograph) y p r a;\n" * dec).ids)       # no trend in this command's forecast
end

@testset "trends and data means after a Metropolis, and in a conditional forecast" begin
    est(o) = FDEST * "estimation(datafile=q, order=1, mode_compute=4, forecast=8, smoother, nograph, mh_nblocks=1, mh_replic=200$o) y p r a;\n" * replace(FORECAST, "calibration" => "posterior_mean")
    for (o, theirs) in ((", prefilter=1", 0.0166), ("", 0.041))
        r, old = fd_run(FDBASE * FDTR * est(o)), fd_run(FDBASE * FDTR * est(o); rep=true)
        @test "forecast-decomposition-trend" in r.ids && maximum(abs, fdc(r)[:, end-1, 41:end]) < 2e-3        # the mean of the draws is not the path at their mean
        @test isapprox(fdc(old)[1, end-1, 41], theirs; atol=2e-3)
    end
    text = FDBASE * FDTR * FDML * "estimation(datafile=q, order=1, mode_compute=4, first_obs=1, smoother, nograph) y p r a;\n" *
           replace(COND, "%s" => "ep, ey, ea", "calibration" => "mle_mode", "periods=8" => "periods=8, replic=10")
    a, b = fd_run(text), fd_run(text; rep=true)
    @test a.ids == ["forecast-decomposition-trend"] && maximum(abs, fdc(a, "conditional")[:, end-1, 41:end]) < 1e-6
    @test maximum(abs, fdc(a, "conditional")[1, end, 41:44] - (0.01 .- 0.001 .* (41:44))) < 1e-12
    @test isapprox(fdc(b, "conditional")[1, end-1, 41], 0.041; atol=1e-6)
end

@testset "smoother2histval with prefilter, log=$log_, trends=$(trends != "")" for trends in ("", FDTR), log_ in (false, true)
    base, data, names = FDBASE, FDQ, "y p r a"
    if log_
        names = "y p a"
        base = "var y p a; varexo ea ey ep; model; a = a(-1)^0.8*exp(ea); y = y(-1)^0.5*a*exp(ey); p = p(-1)^0.6*y^0.3*exp(ep); end;\n" *
               "initval; a = 1; y = 1; p = 1; end; shocks; var ea; stderr 0.01; var ey; stderr 0.01; var ep; stderr 0.005; end;\nsteady; varobs y p;\noptions_.loglinear = true;\n"
        data = [k => (k == "y" ? 1.02 : 1.03) .* exp.(v) for (k, v) in FDQ]
    end
    base *= trends * "options_.prefilter = 1;\n"
    calib, fc = replace(CALIB, "y p r a" => names), replace(FORECAST, "y p r a" => names)
    text = base * calib * "smoother2histval;\noptions_.prefilter = 0;\nforecast(periods=8, nograph) $names;\noptions_.prefilter = 1;\n" * fc
    a, s, b = fd_run(text; data=data), fd_run(base * SET * replace(SD, "y p r" => "y p"); data=data), fd_run(text; data=data, rep=true)
    @test "smoother2histval-prefilter" in a.ids && isempty(starts(a)) && fdiff(fdc(a), fdz(s)) < 1e-14
    @test "smoother2histval-prefilter" in b.ids && occursin("smoother2histval does not help", only(starts(b)))
    raw = vec(b.ws.oo_.SmoothedVariables.y)[end]
    @test b.ws.M_.endo_histval[1] == (log_ ? exp(raw) : raw) && (log_ || trends != "" || isapprox(raw, -0.021642; atol=1e-6))
    r = fd_run(base * calib * "smoother2histval(outfile=h);\n"; data=data)       # an outfile holds the same values
    @test "smoother2histval-prefilter" in r.ids
    f = only([joinpath(d, x) for (d, _, xs) in walkdir(r.dir) for x in xs if x == "h.mat"])
    @test JC.mat_read(f)["DATA__"][1] == a.ws.M_.endo_histval[1]
end

"The model of the check in Octave, in levels with loglinear, or written in logs."
function fd_logs(log_, statements; kw...)
    model = log_ ? "model(linear); a = (1-rho)*log(2)+rho*a(-1)+ea; y = 0.5*y(-1)+a+ey; p = log(3)+0.6*(p(-1)-log(3))+0.3*(y-log(4))+ep; end;\ninitval; a = log(2); y = log(4); p = log(3); end;\n" :
            "model; a = 2^(1-rho)*a(-1)^rho*exp(ea); y = y(-1)^0.5*a*exp(ey); p = 3*(p(-1)/3)^0.6*(y/4)^0.3*exp(ep); end;\ninitval; a = 2; y = 4; p = 3; end;\n"
    data = [k => log(k == "y" ? 4 : 3) .+ v .- sum(v) / length(v) for (k, v) in FDQ]
    fd_run("var y p a; varexo ea ey ep; parameters rho; rho = 0.8;\n" * model * "shocks; var ea; stderr 0.01; var ey; stderr 0.01; var ep; stderr 0.005; end;\nsteady;\nvarobs y p;\n" *
           (log_ ? "" : "options_.loglinear = true;\n") * statements; data=log_ ? data : [k => exp.(v) for (k, v) in data], kw...)
end
@testset "loglinear (forecast-decomposition-loglinear), $kind" for kind in ("unconditional", "conditional")
    text = "calib_smoother(datafile=q) y p a;\nsmoother2histval;\n" * (kind == "unconditional" ? "forecast(periods=8, nograph) y p a;\n" :
           "conditional_forecast_paths; var y; periods 1:2; values 1.4; var p; periods 1:2; values 1.12; var a; periods 1:2; values 0.7; end;\n" *
           "conditional_forecast(parameter_set=calibration, controlled_varexo=(ey, ep, ea), periods=8, replic=10);\n") * replace(FORECAST, "unconditional" => kind, "y p r a" => "y p a")
    a, b, c = fd_logs(false, text), fd_logs(true, text), fd_logs(false, text; rep=true)
    @test a.ids == ["forecast-decomposition-loglinear"] && isempty(starts(a)) && isempty(b.ids)
    @test fdiff(fdc(a, kind), fdc(b, kind)) < 1e-13
    @test "forecast-decomposition-loglinear" in c.ids && maximum(abs, fdc(c, kind)[1, 4:5, 41] - [-2.613705, kind == "unconditional" ? -2.629361 : -2.6]) < 2e-6       # Octave
end

@testset "refusals, realtime, a changed setting, the epilogue" begin
    @test occursin("cannot be combined", fd_error(FDBASE * CALIB * "smoother2histval;\nforecast(periods=8, nograph) y p r a;\n" * SET * FORECAST))
    for bad in ("-1", "2.5", "[1 2]", "NaN", "Inf", "'8'", "true")
        @test occursin("must be a non-negative integer", fd_error(FDBASE * "options_.shock_decomp.forecast_periods = $bad;\n" * SD))
    end
    a = fd_run(FDBASE * "options_.shock_decomp.forecast_periods = [];\n" * SD)
    @test fdz(a) == fdz(fd_run(FDBASE * SD)) && isempty(a.said)
    rt = "realtime_shock_decomposition(datafile=q, nobs=40, parameter_set=calibration, forecast=2, nograph) y;\n"
    a, b = fd_run(FDBASE * SET * rt * rt), fd_run(FDBASE * rt)
    @test occursin("realtime_shock_decomposition(forecast=8", only(filter(s -> occursin("has no effect on realtime", s), a.said)))
    @test a.ws.oo_.realtime_shock_decomposition.pool == b.ws.oo_.realtime_shock_decomposition.pool
    r = fd_run(FDBASE * SET * CALIB * ICD * "options_.shock_decomp.forecast_periods = 2;\n" * ICD)
    @test size(fdz(r, "initval_decomposition"), 3) == 42
    dir = joinpath(FDREF, "epilogue")
    text = first(split(read(joinpath(dir, "a.mod"), String), "realtime_shock"))
    text = replace(text, "initial_condition_decomposition(with_epilogue)" => "options_.initial_condition_decomp.with_epilogue=true;\ninitial_condition_decomposition")
    csv = rstrip(read(joinpath(dir, "dat.csv"), String)) * "\n"
    a, b = fd_run(replace(text, "calib_smoother" => SET * "calib_smoother"; count=1); files=("dat.csv" => csv,)), fd_run(text; files=("dat.csv" => csv * "NaN,NaN\n"^FDN,))
    for f in ("shock_decomposition", "initval_decomposition")
        @test size(fdz(a, f), 1) == 6 && all(isapprox.(fdz(a, f), fdz(b, f); rtol=1e-12, atol=1e-13, nans=true))
    end
end

# ------------------------------------------------------------------------------------------------ the figures
"the red lines of the figures that the statement draws (again) with the options as they stand"
function redlines(ws, kind, var="y")
    figs = with_logger(() -> JC._decomposition_output!(ws, kind, Dict{String,Any}("symbol_list" => [var])), NullLogger())
    figs === nothing ? Any[] : [[only(c.x) for c in p.curves if c.kind == :vline] for f in figs for p in f.panels]
end
"the rows of the last spreadsheet: (heads, axis, last column)"
function fdsheet(r, name="y")
    c = JC._xlsx_cells(JC._xlsx_book(last(r.ws.state[:spreadsheets])), JC._xlsx_sheet(JC._xlsx_book(last(r.ws.state[:spreadsheets])).names, name))
    n = maximum(x -> x[2], c)
    heads = [v for (i, j, v) in sort(c) if i == 1]
    rows = sort(unique(x[1] for x in c if x[2] == 1 && x[3] isa Float64))
    at(i, j) = (k = findfirst(x -> x[1] == i && x[2] == j, c); k === nothing ? NaN : c[k][3])
    (heads=heads, axis=[at(i, 1) for i in rows], last=[at(i, n) for i in rows], table=[at(i, j) for i in rows, j in 2:n])
end

# data from 1990Q3 to 2000Q2: the forecast starts in 2000Q3; the first year with a fourth quarter after the sample is 2000
@testset "the figures and spreadsheets mark the start: $options, $kind" for (options, line, first_) in (("", 2000.375, 2000.5), ("type=qoq", 2000.375, 2000.5), ("type=yoy", 2000.375, 2000.5),
        ("type=aoa", 1999.5, 2000.0), ("plot_init_date=1998Q1", 2000.375, 2000.5), ("plot_init_date=2001Q1", nothing, 2001.0), ("plot_end_date=1999Q4", nothing, nothing), ("diff", 2000.375, 2000.5)),
        kind in ("plot_shock_decomposition", "initial_condition_decomposition")
    r = fd_run(FDBASE * SET * SD * "$kind(write_xls$(isempty(options) ? "" : ", ")$options) y;\n"; dates=q3, plots=true)
    @test redlines(r.ws, kind) == [line === nothing ? Float64[] : [line]]
    s = fdsheet(r)
    @test (s.heads[end] == "Forecast") == (first_ !== nothing)
    first_ === nothing || @test s.axis[s.last .== 1] == s.axis[s.axis .>= first_] && s.axis[findfirst(==(1.0), s.last)] == first_
end

@testset "the red line of forecast_type (forecast-decomposition-line), $kind, replicate $rep" for kind in ("unconditional", "conditional"), rep in (false, true)
    text = FDBASE * CALIB * "smoother2histval;\n" * (kind == "unconditional" ? "forecast(periods=8) y p r a;\n" : first(split(replace(COND, "%s" => "ep, ey, ea"), "shock_decomp"))) *
           "shock_decomposition(datafile=q, parameter_set=calibration, forecast_type=$kind) y;\n"
    r = fd_run(text; plots=true, rep=rep)
    @test any(endswith("m_shock_decomposition_y_$(kind)_forecast_calibration.svg"), r.ws.state[:figure_files])       # shock_decomposition draws its own figure
    svg = read(only(filter(endswith("m_shock_decomposition_y_$(kind)_forecast_calibration.svg"), r.ws.state[:figure_files])), String)
    @test parse(Float64, match(r"font-size=\"([\d.]+)\"[^>]*>Historical shock", svg).captures[1]) < 14                   # the long title fits into the narrow figure
    @test redlines(r.ws, "shock_decomposition") == [[rep && kind == "unconditional" ? 41.5 : 40.5]]                  # Octave: 41.5 and 40.5
    @test ("forecast-decomposition-line" in r.ids) == (kind == "unconditional")
    r = fd_run(text; plots=true, rep=rep, dates=q3)
    @test redlines(r.ws, "shock_decomposition") == [rep ? Float64[] : [2000.375]] && "forecast-decomposition-line" in r.ids            # Dynare's is outside the figure
end

@testset "the annual squeeze, the detailed figure, and no line without the setting" begin
    q2a = "options_.plot_shock_decomp.q2a.qname='y';\noptions_.plot_shock_decomp.q2a.name='yy';\noptions_.plot_shock_decomp.q2a.plot=2;\nplot_shock_decomposition(type=aoa) y;\n"
    @test redlines(fd_run(FDBASE * SET * SD * q2a; dates=q3, plots=true).ws, "plot_shock_decomposition") == [[1999.5]]
    @test redlines(fd_run(FDBASE * SD * q2a; dates=q3, plots=true).ws, "plot_shock_decomposition") == [Float64[]]
    r = fd_run(FDBASE * SET * SD * "plot_shock_decomposition(detail_plot) y;\n"; plots=true)               # data without dates: periods 1, 2, ...
    @test all(==([40.5]), redlines(r.ws, "plot_shock_decomposition"))
end

"The bugs reached, without the two of a spreadsheet with a type (test_rulings_30dec_afternoon.jl)."
other_ids(r) = filter(!in(("aoa-decomposition-first-year-dropped", "decomposition-spreadsheet-names")), r.ids)
@testset "the dates of the data (plot-decomposition-forgets-dates): $body$option" for (body, option, new, old) in (("write_xls", "", 1990.5, 1), ("write_xls", ", first_obs=5", 1991.5, 1),
        ("write_xls, type=qoq", "", 1990.5, 1), ("write_xls, type=yoy", "", 1991.25, 1.75), ("write_xls, plot_init_date=1995Q1", "", 1995, nothing))
    text = FDBASE * replace(SD, "datafile=q" => "datafile=q$option") * "plot_shock_decomposition($body) y;\n"
    r = fd_run(text; dates=q3)
    @test fdsheet(r).axis[1:2] == [new, new + 0.25] && other_ids(r) == ["plot-decomposition-forgets-dates"]
    if old === nothing
        @test occursin("frequency", fd_error(text; dates=q3, rep=true))
    else
        r = fd_run(text; dates=q3, rep=true)
        @test fdsheet(r).axis[1] == old && "plot-decomposition-forgets-dates" in r.ids
    end
end

@testset "annual figures of a sample from a third quarter; where Dynare's numbers stay; realtime; options_.initial_date" begin
    body = "plot_shock_decomposition(write_xls, type=aoa) y;\n"
    a, told, old = fd_run(FDBASE * SD * body; dates=q3), fd_run(FDBASE * SD * "options_.initial_date=dates('1990Q3');\n" * body; dates=q3), fd_run(FDBASE * SD * body; dates=q3, rep=true)
    @test other_ids(a) == ["plot-decomposition-forgets-dates"] && isempty(other_ids(told)) && isequal(fdsheet(a), fdsheet(told))
    @test fdsheet(a).axis[1] > 1990 && fdsheet(old).axis[1] < 10 && fdsheet(a).table[2, :] != fdsheet(old).table[2, :]
    for (dates, b, first_) in ((i -> "$(1990 + i ÷ 52)W$(i % 52 + 1)", "write_xls", 1), (q3, "write_xls, plot_init_date=5Y", 5), (q3, "write_xls, type=qoq, plot_init_date=5Q1", 5),
                               (i -> "$(1990 + i ÷ 12)M$(i % 12 + 1)", "write_xls, type=qoq", 1))
        r = fd_run(FDBASE * SD * "plot_shock_decomposition($b) y;\n"; dates=dates)
        @test fdsheet(r).axis[1] == first_ && isempty(other_ids(r))
    end
    r1 = first(split(read(joinpath(FDREF, "r1.mod"), String), "options_.initial_date"))
    r = fd_run(replace(r1, r"datafile=q\b" => "datafile=q") * "plot_shock_decomposition(write_xls, realtime=1) y;\n"; dates=q3)
    @test fdsheet(r).axis[1] == 1990.5 && r.ids == ["plot-decomposition-forgets-dates"]
    # data without dates: options_.initial_date, else 1Y, or 1Q1 with a type
    for (option, b, axis) in (("options_.initial_date=dates('2000Q1');\n", "write_xls", [2000.0, 2000.25]), ("", "write_xls", [1.0, 2.0]), ("", "write_xls, type=qoq", [1.0, 1.25]))
        @test fdsheet(fd_run(FDBASE * SD * option * "plot_shock_decomposition($b) y;\n")).axis[1:2] == axis
    end
    # each type has its own file
    r = fd_run(FDBASE * SD * join("plot_shock_decomposition($(t)) y;\n" for t in ("detail_plot=false", "type=qoq", "type=yoy", "type=aoa")) |> t -> replace(t, "(detail_plot=false)" => ""); plots=true, dates=q3)
    @test basename.(filter(f -> occursin("_decomposition_", f), r.ws.state[:figure_files])) == ["m_shock_decomposition_y$(t)_calibration.svg" for t in ("", "_qoq", "_yoy", "_aoa")]
end

# ------------------------------------------------------------------------------------------------ from Julia
@testset "the Julia functions" begin
    m = build(FDBASE)
    Y = hcat(FDQ[1][2], FDQ[2][2])
    longer = vcat(Y, fill(NaN, FDN, 2))
    sd, icd = JDyn.shock_decomposition(m, Y; forecast_periods=FDN), JDyn.initial_condition_decomposition(m, Y; forecast_periods=FDN)
    @test fdiff(sd.z, JDyn.shock_decomposition(m, longer).z) < 2e-15 && fdiff(icd.z, JDyn.initial_condition_decomposition(m, longer).z) < 2e-15
    @test JDyn.shock_decomposition(m, JDyn.smooth(m, Y); forecast_periods=FDN).z == sd.z
    grouped = JDyn.group_shocks(sd; groups=["supply" => ["ea", "ey"], "prices" => ["ep"]])
    for (d, kw, at) in ((sd, (;), 40.5), (grouped, (;), 40.5), (icd, (;), 40.5), (sd, (; type="yoy"), 40.5), (sd, (; type="aoa", first_quarter=3), 10.5), (sd, (; plot_end_date=30), nothing),
                        (JDyn.squeeze_shock_decomposition(sd, ["y"]), (;), 40.5))
        f = JDyn.decomposition_figures(JDyn.decomposition_plot_data(d, ["y"]; kw...), m)[1]
        @test [only(c.x) for c in f.panels[1].curves if c.kind == :vline] == (at === nothing ? [] : [at])
    end
    @test JDyn.decomposition_plot_data(JDyn.shock_decomposition(m, Y)).forecast_start === nothing
    @test_throws "same forecast_periods" JDyn.apply_init2shocks(sd, JDyn.initial_condition_decomposition(m, Y), [("y", "ey")])
    @test_throws "non-negative integer" JDyn.shock_decomposition(m, Y; forecast_periods=-1)
    @test_throws "use forecast=N" JDyn.realtime_shock_decomposition(m, Y; forecast_periods=2)
    s = build(FDBASE * SET)                                      # the line of the .mod file is the default
    @test JDyn.shock_decomposition(s, Y).z == sd.z && size(JDyn.shock_decomposition(s, Y; forecast_periods=0).z, 3) == 40
    # skewed shocks: rows of NaN give it up to the error of the pruning
    k = build(FDBASE * "shocks; skew ea = 0.6; end;\n")
    o = (; kalman_algo=5, Symbol("skewed_kalman.prune_tol") => 0.0)
    with_logger(NullLogger()) do
        @test fdiff(JDyn.shock_decomposition(k, Y[1:12, :]; forecast_periods=4, o...).z, JDyn.shock_decomposition(k, vcat(Y[1:12, :], fill(NaN, 4, 2)); o...).z) < 1e-12
    end
end

# ------------------------------------------------------------------------------------------------ Excel files
function fdbook(dir; rows=48, dates=true, column=nothing, cell=missing, future_p=0)
    c = Matrix{Any}(missing, rows + 1, dates + length(FDQ) + (column !== nothing))
    for (j, (k, v)) in enumerate(FDQ)
        c[1, dates+j] = k
        for i in 1:rows; c[i+1, dates+j] = i <= 40 ? v[i] : k == "p" && i <= 40 + future_p ? 0.001 : cell; end
    end
    dates && for i in 1:rows; c[i+1, 1] = q3(i - 1); end
    column === nothing || (c[1, end] = column; for i in 1:rows; c[i+1, end] = i; end)
    JC.write_xlsx(joinpath(dir, "d.xlsx"), ["Sheet1" => c])
end
const XLS = replace(SD, "datafile=q" => "datafile='d.xlsx'")
function fd_xls(text=XLS; line="", kw...)
    dir = mktempdir(); fdbook(dir; kw...)
    fd_run(FDBASE * line * text; dir=dir)
end
dropped(r) = filter(s -> occursin("but no numbers", s), r.said)
@testset "dated rows of an Excel sheet without numbers, and what helps" begin
    r = fd_xls(XLS * replace(CALIB, "datafile=q" => "datafile='d.xlsx'") * XLS)
    t = only(dropped(r))                                         # once, though several commands read the file
    @test size(fdz(r), 3) == 40 && all(s -> occursin(s, t), ("d.xlsx", "last 8 rows", "2000Q3 to 2002Q2", "forecast_periods = 8;", ".csv", "column of numbers"))
    @test occursin("the last row", only(dropped(fd_xls(; rows=41))))
    t = only(dropped(fd_xls(; future_p=4)))
    @test occursin("last 4 rows", t) && occursin("2001Q3 to 2002Q2", t)
    for kw in ((; rows=40), (; dates=false), (; future_p=8)); @test isempty(dropped(fd_xls(; kw...))); end
    want = fdz(fd_run(FDBASE * SD; missing_=FDN))
    csv, col = fd_run(FDBASE * SD; missing_=FDN, dates=q3), fd_xls(; column="row")
    @test all(x -> fdiff(fdz(x), want) < 2e-15, (fd_xls(; line=SET), csv, col)) && isempty(dropped(csv)) && isempty(dropped(col))       # empty cells of a .csv file are missing (csv-empty-cells-octave)
    est = "estimated_params; stderr ea, 0.01, normal_pdf, 0.01, 0.001; end;\nestimation(datafile='d.xlsx', mode_compute=0, order=1, mh_replic=0, nograph, smoother%s) y;\n"
    for (opt, kw) in (("", (; cell="NaN")), (", xls_range=A1:C49", (;)))
        r = fd_xls(replace(est, "%s" => opt); kw...)
        @test length(vec(r.ws.oo_.SmoothedVariables.y)) == 40 && length(dropped(r)) == 1
    end
end
