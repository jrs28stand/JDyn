# occbin.posterior_importance_sampling, cli.evaluate.posterior_kernel, evaluate_posterior_kernel and evaluate_likelihood against Dynare 7.2 under Octave 8.4:
# ref_occbin_ppf/m6 (draws of a chain with the piecewise Kalman filter, weighted with that filter and with the particle filter) and ref_occbin_is (a chain with the linear
# likelihood, options_.occbin.likelihood.status = false, weighted with the piecewise Kalman filter). Also the QQ plots of the particle filter.
using Test; include("common.jl")
const JC = JDyn.JDynCore
exactly(f, on) = (JDyn.set_octave_exact!(on); try; f(); finally; JDyn.set_octave_exact!(false); end)
"dynare() on a copy of `folder`'s files with Octave's random numbers: (workspace, printed text, directory)"
function isrun(folder, name; exact=false, change=identity, kw...)
    dir = mktempdir()
    for f in readdir(joinpath(@__DIR__, folder)); endswith(f, ".mat") && !(f in ("importance.mat", "octave.mat", "octave_num.mat")) && cp(joinpath(@__DIR__, folder, f), joinpath(dir, f)); end
    write(joinpath(dir, name * ".mod"), change(read(joinpath(@__DIR__, folder, name * ".mod"), String)))
    log = joinpath(dir, "out.txt")
    ws = open(log, "w") do io
        redirect_stdout(io) do
            with_logger(NullLogger()) do; exactly(() -> JDyn.dynare(joinpath(dir, name * ".mod"); random=:octave, replicate_dynare_bugs=exact, kw...), exact); end
        end
    end
    ws, read(log, String), dir
end
val(x) = x isa AbstractArray ? vec(Float64.(collect(x))) : [Float64(x)]

@testset "OccBin importance sampling" begin
"The .mod file up to its first weighting: 25 draws with the piecewise Kalman filter."
first_block(s) = String(first(split(s, "options_.occbin.posterior_importance_sampling.filter='ppf'"))) * "end;\n"
function compare(ref, tag, dir, ws; mode_file=true)
    f = matread(joinpath(dir, "m6", "metropolis", "m6_occbin_importance_sampling.mat"))
    for k in ("params0", "lpost", "lpk", "weights", "resampled_params", "ESS")
        @test val(f[k]) ≈ val(ref[tag * k]) rtol = 1e-11
    end
    f = matread(joinpath(dir, "m6", "Output", "m6_mhocc_mode.mat"))
    for k in ("fval", "xparam1", "hh")
        @test val(f[k]) ≈ val(ref[tag * k]) rtol = 1e-12
    end
    for k in ("posterior_mean", "posterior_std", "posterior_median")
        @test ws.oo_.occbin[k].parameters.phipi ≈ only(val(ref["$(tag)$(k)_phipi"])) rtol = 1e-11
    end
end
IREF = matread(joinpath(@__DIR__, "ref_occbin_ppf", "importance.mat"))
@testset "weighted with the piecewise Kalman filter ($(exact ? "Octave mode" : "default"))" for exact in (true, false)
    ws, _, dir = isrun("ref_occbin_ppf", "m6"; exact=exact, change=first_block)
    compare(IREF, "pkf_", dir, ws)
end
@testset "weighted with the particle filter ($(exact ? "Octave mode" : "default"))" for exact in (true, false)
    ws, out, dir = isrun("ref_occbin_ppf", "m6"; exact=exact)
    occ = ws.oo_.occbin
    @test ws.oo_.posterior_mean.parameters.phipi ≈ only(val(IREF["base_mean"])) rtol = 1e-12
    @test rand(JC.dynare_rng(ws)) == only(val(IREF["nxt"]))                      # the same random numbers were used
    if exact
        compare(IREF, "all_", dir, ws)
        @test val(occ.posterior_deciles.parameters.kappa) ≈ val(IREF["deciles"]) rtol = 1e-12
        @test maximum(abs, val(occ.posterior_density.shocks_std.eg) - val(IREF["density"])) < 1e-8 * maximum(abs, IREF["density"])
        @test occursin("The effective sample size (ESS) is 50.43 for 60 draws", out)
        @test occursin(r"phipi +ppf +1.600 +1.4276 +1.3668 +1.4896 +norm +0.2000", out)
    else
        # in the default mode rounding gives some singular vectors the other sign: other random draws of the state (docs/OCCBIN_PPF.md), a kernel up to 0.17 away at 25 particles
        f = matread(joinpath(dir, "m6", "metropolis", "m6_occbin_importance_sampling.mat"))
        @test val(f["params0"]) == val(IREF["all_params0"]) && val(f["lpost"]) ≈ val(IREF["all_lpost"])
        @test maximum(abs, val(f["lpk"]) - val(IREF["all_lpk"])) < 0.5 && abs(f["ESS"] - 50.43) < 5
        @test f["ESS"] ≈ occ.ESS && f["ESS"] ≈ 1 / sum(abs2, f["weights"])
    end
end
@testset "chain with the linear likelihood" begin
    ref = matread(joinpath(@__DIR__, "ref_occbin_is", "octave.mat"))
    ws, out, dir = isrun("ref_occbin_is", "is"; exact=true)
    worst = 0.0
    for (k, v) in ref
        x = foldl((s, p) -> s[p], split(k, "_dot_"); init=ws.oo_)
        @test isnan.(val(x)) == isnan.(val(v))                                  # HPD limits of 10 draws are NaN
        d = maximum(filter(!isnan, abs.(val(x) - val(v)) ./ (1e-3 .+ abs.(val(v)))); init=0.0)
        d < 1e-7 || println(k, ": ", d)
        @test d < 1e-7
        worst = max(worst, d)
    end
    println("linear chain: largest relative difference ", worst)
    @test occursin("The effective sample size (ESS) is 5.71 for 10 draws", out)
end
@testset "messages" begin
    failed(change, folder="ref_occbin_ppf", name="m6") = try; isrun(folder, name; change=change); ""; catch e; sprint(showerror, e); end
    @test occursin("invalid filter name", failed(s -> replace(s, "filter='pkf'" => "filter='kf'")))
    @test occursin("no MH history file", failed(s -> replace(s, "mh_replic=100" => "mh_replic=0", "mode_compute=5" => "mode_compute=4"), "ref_occbin_is", "is"))
end
@testset "evaluate_likelihood, evaluate_posterior_kernel, cli.evaluate.posterior_kernel, figures" begin
    head(s) = replace(first(split(s, "verbatim;")), "mh_replic=60" => "mh_replic=0", "nograph" => "nodisplay", "options_.occbin.filter.particle.number_of_particles=25;" =>
                      "options_.occbin.filter.particle.number_of_particles=25; options_.occbin.filter.particle.status=true;")
    lines = """
    x = [0.2; 0.1; 0.05; 0.05; 0.05; 1.55; 0.84];
    a = cli.evaluate.posterior_kernel(x);
    b = evaluate_posterior_kernel(x, M_, estim_params_, oo_, options_, bayestopt_);
    [c, x2] = evaluate_likelihood(x, M_, estim_params_, oo_, options_, bayestopt_);
    d = evaluate_prior(x, M_, estim_params_, oo_, options_, bayestopt_);
    o2 = options_; o2.occbin.filter.particle.status = false;
    e = evaluate_posterior_kernel(x, M_, estim_params_, oo_, o2, bayestopt_);
    options_.occbin.filter.particle.diagnostics.status = true; options_.occbin.filter.particle.diagnostics.nograph = false;
    options_.occbin.filter.particle.diagnostics.graph_periods = [3 16 20];
    f = cli.evaluate.posterior_kernel(x);
    """
    ws, _, dir = isrun("ref_occbin_ppf", "m6"; change=s -> head(s) * lines, plots=true)
    v = ws.vars
    @test v["a"] ≈ v["b"] rtol = 1e-14
    @test v["c"] + v["d"] ≈ v["a"] rtol = 1e-12
    @test abs(v["e"] - v["a"]) > 1e-3
    @test val(v["x2"]) == val(v["x"])
    kernel(diagnostics) = JDyn.log_posterior(with_logger(() -> JDyn.Estimation(ws.model; occbin=Dict{String,Any}("filter.particle.status" => true,
        "filter.particle.diagnostics.status" => diagnostics)), NullLogger()), val(v["x"]))
    @test kernel(false) ≈ v["a"] rtol = 1e-12
    @test kernel(true) ≈ v["f"] rtol = 1e-12                    # the diagnostics draw more random numbers, as in Dynare: another value
    figs = ws.state[:occbin_ppf_figures]
    @test sort([f.name for f in figs]) == sort(["m6_QQ_plot_$(k)_density_t$t" for k in ("state", "predictive") for t in (3, 16, 20)])
    @test length(readdir(joinpath(dir, "m6", "occbin_ppf_graphs"))) >= length(figs)
    f = figs[1].panels[1].curves
    @test issorted(f[2].y) && issorted(f[1].x) && f[1].x == f[2].x
end
end
