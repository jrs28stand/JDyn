# The posterior distributions of an OccBin model's smoother after a Metropolis-Hastings run, against Dynare 7.2 under Octave 8.4 (ref_occbin_bands): p1 filter_covariance and
# filter_step_ahead, p2 smoothed_state_uncertainty (the initial state of every draw is drawn at random: the same numbers), q2 two constraints, q3 the inversion filter.
using Test; include("common.jl")
const JC = JDyn.JDynCore
const BREF = joinpath(@__DIR__, "ref_occbin_bands")
exactly(f, on) = (JDyn.set_octave_exact!(on); try; f(); finally; JDyn.set_octave_exact!(false); end)
val(x) = x isa AbstractArray ? vec(Float64.(collect(x))) : [Float64(x)]
function band_run(case; exact=true, change=identity, kw...)
    dir = mktempdir(); cp(joinpath(BREF, "simdata.mat"), joinpath(dir, "simdata.mat"))
    write(joinpath(dir, case * ".mod"), change(read(joinpath(BREF, case * ".mod"), String)))
    ws = with_logger(NullLogger()) do
        redirect_stdout(devnull) do
            exactly(() -> JDyn.dynare(joinpath(dir, case * ".mod"); random=:octave, replicate_dynare_bugs=exact, kw...), exact)
        end
    end
    ws, dir
end
@testset "posterior bands of the OccBin smoother" begin
@testset "$case" for case in ("p1", "p2", "q2", "q3")
    ref = matread(joinpath(BREF, case * "_octave.mat"))
    ws, _ = band_run(case)
    worst, at = 0.0, ""
    for (k, v) in ref
        x = try; foldl((s, p) -> s[p], split(k, "__"); init=ws.oo_); catch; println(case, ": ", k, " missing"); nothing; end
        @test x !== nothing
        x === nothing && continue
        a, b = val(x), val(v)
        ok = length(a) == length(b) && isnan.(a) == isnan.(b)
        ok || println(case, " ", k, ": sizes ", size(x), " ", size(v), " NaN ", count(isnan, a), " ", count(isnan, b))
        @test ok
        ok || continue
        d = maximum(abs, filter(!isnan, a - b); init=0.0)
        d > worst && ((worst, at) = (d, k))
        @test d < 1e-9 || d < 1e-6 * maximum(abs, filter(!isnan, b); init=0.0)
    end
    println(case, ": largest difference ", worst, " in ", at)
end
@testset "figures, default mode, refusals" begin
    ws, dir = band_run("p1"; exact=false, change=s -> replace(s, "nograph" => "nodisplay"), plots=true)
    @test ws.oo_.Smoother.Occbin_Regime.Mean.duration isa AbstractArray
    g = readdir(joinpath(dir, "p1", "graphs"))
    @test any(startswith("p1_Occbin_Regime_"), g) && any(startswith("p1_Occbin_Realtime_Regime_"), g)
    r = JC.OccbinRegimeBands(JC.series_distribution(["duration1", "start1", "duration2", "start2"], rand(12, 5, 4), 0.9; density=false),
                             JC.series_distribution(["duration1", "start1", "duration2", "start2"], rand(12, 5, 4), 0.9; density=false))
    f = JC.occbin_regime_band_figures(ws.model, r)
    @test length(f) == 4 && f[2].title == "Occbin_Regime 2" && f[2].panels[1].curves[10].y == r.regime.mean[:, 3] && length(f[1].panels) == 2
    @test_throws "incompatible with the bayesian_irf option" band_run("p1"; change=s -> replace(s, "smoother, filter_covariance" => "bayesian_irf, smoother, filter_covariance"))
    @test_throws "posterior forecasts" band_run("p1"; change=s -> replace(s, "smoother, filter_covariance" => "forecast=4, smoother, filter_covariance"))
end
end
