# options_.posterior_sampler_options.<sampler>.<field> set by MATLAB lines of the .mod file (pydyn's note of 24 December 2026): honoured,
# refused, or reported as having no effect. test/review/sampler_fields: pydyn's cases with Dynare 7.2's results (Octave 8.4).
using JDyn, Test, Logging
import MAT as MATLIB
include("oo_compare.jl")

const SF_DIR = joinpath(@__DIR__, "review", "sampler_fields")

"The workspace and the warnings of case `name` run in Octave mode, its file changed by `edit`."
function sf_run(name; edit=identity, rep=true)
    work = mktempdir()
    foreach(f -> cp(joinpath(SF_DIR, name, f), joinpath(work, f)), readdir(joinpath(SF_DIR, name)))
    file = joinpath(work, name * ".mod")
    write(file, edit(read(file, String)))
    lg = Test.TestLogger(min_level=Logging.Warn)
    old = JDyn.octave_exact()
    ws = try
        JDyn.set_octave_exact!(true)
        with_logger(lg) do; redirect_stdout(devnull) do
            JDyn.dynare(file; random=:octave, replicate_dynare_bugs=rep, plots=false)
        end; end
    finally
        JDyn.set_octave_exact!(old)
    end
    ws, join((string(r.message) for r in lg.logs), "\n")
end
sf_error(name, edit) = try
    sf_run(name; edit=edit); ""
catch e
    sprint(showerror, e)
end

@testset "sampler fields set by MATLAB lines: Dynare's draws" begin
    for name in sort(readdir(SF_DIR))
        ws, _ = sf_run(name)
        ref = MATLIB.matread(joinpath(SF_DIR, name, "octave.mat"))["oo_"]
        probs = oo_compare(ws.oo_, ref; skip=Set(["time", "gui", "optimization_info", "initval_series", "initial_", "endo_simul", "exo_simul", "exo_det_simul"]), rtol=1e-7)[1]
        probs = filter(p -> !endswith(p, "extra field in JDyn"), probs)
        isempty(probs) || println(name, ": ", join(first(probs, 8), "\n  "))
        @test isempty(probs)
    end
end

const SF_P = "options_.posterior_sampler_options."
"`s_step` (slice) or `r_prop` (random walk) with `line` instead of its MATLAB line."
sf_line(line) = s -> replace(s, r"options_\.posterior_sampler_options\.[^\n]*" => line)

@testset "sampler fields without effect or not supported" begin
    _, w = sf_run("r_prop"; edit=sf_line(SF_P * "slice.initial_step_size=0.3; " * SF_P * "rwmh.typo=1;"))
    @test count("has no effect: the sampler is random_walk_metropolis_hastings", w) == 1
    @test count("rwmh.typo has no effect: Dynare 7.2 does not read it", w) == 1
    @test occursin("use_prior_draws.mh_blck", sf_error("s_step", sf_line(SF_P * "slice.use_prior_draws.status=true;")))
    _, w = sf_run("s_step"; edit=sf_line(SF_P * "slice.WR=[1;1];"))
    @test count("slice.WR has no effect: Dynare sets it itself for the rotated slice", w) == 1
end

@testset "posterior_sampling_method set by a MATLAB line" begin
    ws, _ = sf_run("s_step"; edit=s -> replace(replace(s, ",posterior_sampling_method='slice'" => ""),
                                                "estimation(" => SF_P * "posterior_sampling_method='slice';\nestimation("))
    ref = MATLIB.matread(joinpath(SF_DIR, "s_step", "octave.mat"))["oo_"]
    @test ws.oo_.posterior_mean.parameters.a ≈ ref["posterior_mean"]["parameters"]["a"] rtol = 1e-7
end

@testset "mh_tune_jscale with a Student proposal (tune-jscale-student)" begin
    tune = s -> replace(s, "nodiagnostic," => "nodiagnostic,mh_tune_jscale=0.4,")
    @test occursin("nonconformant arguments (op1 is 1x25, op2 is 1x24)", sf_error("r_prop", tune))
    option = s -> replace(sf_line("")(tune(s)), "nodiagnostic," => "nodiagnostic,posterior_sampler_options=('proposal_distribution','rand_multivariate_student'),")
    _, w = sf_run("r_prop"; edit=option)
    @test occursin("tunes the scale with the Gaussian proposal", w)
end
