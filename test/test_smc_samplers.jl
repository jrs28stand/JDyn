# posterior_sampling_method = dime_mcmc, online, hssmc, dsmh (src/dime.jl, src/online.jl, src/smc.jl) and the posterior analyses after them, against Dynare 7.2
# under Octave 8.4. test/ref_smc/<case> holds the .mod file, its data and Octave's numbers (from pydyn's tests/data): octave.mat with the
# names of the fields of oo_ (`names`) and their values (`v1`, `v2`, ...); chains.mat, parameters_particles*.mat are Dynare's own files.
# The priors are uniform and normal, so every random number is Dynare's from the seed; dime_d2 replays a recording (docs/REPLAY).
using Test, Logging, LinearAlgebra
import JDyn
const SJC = JDyn.JDynCore
const SREF = joinpath(@__DIR__, "ref_smc")
smat(case, f) = SJC.mat_read(joinpath(SREF, case, f))

"Run the .mod file of a case in a fresh folder; returns the workspace and the folder. `exact`: Octave mode with Dynare's bugs."
function smcrun(case; edit=Pair{String,String}[], files=Pair{String,String}[], exact=true, replay=nothing, kw...)
    d = mktempdir()
    foreach(f -> write(joinpath(d, first(f)), last(f)), files)
    mod = ""
    for f in readdir(joinpath(SREF, case))
        f == "octave.mat" && continue
        cp(joinpath(SREF, case, f), joinpath(d, f))
        endswith(f, ".mod") && (mod = joinpath(d, f))
    end
    foreach(f -> (f in ("chains.mat", "particles_final.mat") || startswith(f, "parameters_particles")) && rm(joinpath(d, f)), readdir(d))
    src = read(mod, String)
    for (a, b) in edit
        @assert occursin(a, src) a
        src = replace(src, a => b)
    end
    write(mod, src)
    prev = SJC.set_octave_exact!(exact)
    go() = with_logger(NullLogger()) do
        redirect_stdout(devnull) do
            exact ? JDyn.dynare(mod; random=:octave, mcmc_rng=:octave, replicate_dynare_bugs=true, kw...) : JDyn.dynare(mod; kw...)
        end
    end
    try
        ws = replay === nothing ? go() : SJC.replay_using(_ -> go(), joinpath(d, replay))
        return ws, joinpath(d, splitext(basename(mod))[1])
    finally
        SJC.set_octave_exact!(prev)
    end
end
function sfield(oo, path)
    v = oo
    for p in split(path, '.'); v = v[String(p)]; end
    v isa Number ? [Float64(v)] : Float64.(vec(collect(v)))
end
"The largest difference from Octave's numbers, relative to each field's largest value, and its field."
function sworst(oo, case; skip=())
    ref = smat(case, "octave.mat")
    names = String.(vec(ref["names"]))
    worst, at = 0.0, ""
    for (i, path) in enumerate(names)
        any(s -> startswith(path, s), skip) && continue
        r = (v = ref["v$i"]; v isa Number ? [Float64(v)] : Float64.(vec(v)))
        j = try sfield(oo, path) catch; return (Inf, path * " (missing)") end
        length(j) == length(r) || return (Inf, "$path (size $(length(j)), Octave $(length(r)))")
        isnan.(j) == isnan.(r) || return (Inf, "$path (NaN)")
        k = isfinite.(r)
        any(k) || continue
        d = maximum(abs.(j[k] .- r[k])) / max(maximum(abs.(r[k])), 1e-12)
        d > worst && ((worst, at) = (d, path))
    end
    worst, at
end
serr(f) = try f(); "" catch e; sprint(showerror, e) end

@testset "dime_mcmc against Octave" begin
    ws, out = smcrun("dime_d1")
    a, b = smat("dime_d1", "chains.mat"), SJC.mat_read(joinpath(out, "dime", "chains.mat"))
    @test b["chains"] == a["chains"]
    @test b["lprobs"] == a["lprobs"]
    @test only(b["tune"]) == 30
    @test ws.oo_["posterior"]["metropolis"]["mean"][:] == SJC.farr(smat("dime_d1", "octave.mat")["v$(findfirst(==("posterior.metropolis.mean"), String.(vec(smat("dime_d1", "octave.mat")["names"]))))"])[:]
    w = sworst(ws.oo_, "dime_d1"; skip=("time", "gui", "Smoother.occbin", "Smoother.loglinear"))
    @test w[1] < 1e-15
    w[1] < 1e-15 || println("   dime_d1: ", w)
    @test isfile(joinpath(out, "Output", "d1_mh_mode.mat")) && isfile(joinpath(out, "dime", "particles-1-60.mat"))
    @test !haskey(ws.oo_, "MarginalDensity") || !haskey(ws.oo_["MarginalDensity"], "ModifiedHarmonicMean")
    @test ws.options_["mh_replic"] == 0 && ws.options_["prior_trunc"] == 0
    # beta, gamma and inverse gamma priors, whose draws Octave does not seed: replayed
    _, out2 = smcrun("dime_d2"; replay="rec.txt")
    a, b = smat("dime_d2", "chains.mat"), SJC.mat_read(joinpath(out2, "dime", "chains.mat"))
    @test b["chains"] == a["chains"]
    @test b["lprobs"] == a["lprobs"]
end

@testset "dime_mcmc: options, errors, default mode" begin
    msg(a, b) = serr(() -> smcrun("dime_d1"; edit=[a => b]))
    @test occursin("at least 6", msg("'nchain',8", "'nchain',5"))
    @test occursin("IMIN <= IMAX", msg("'nchain',8", "'nchain',6"))
    @test occursin("exceeds number of iterations", msg("'tune',30", "'tune',61"))
    @test occursin("index out of bound", msg("'tune',30", "'tune',60"))
    o = @test_logs (:warn, r"dime: Unknown option \(colour\)") SJC.sampler_options("dime_mcmc", "'niter',7,'gamma',0.5,'colour',1")
    @test o["niter"] == 7 && o["gamma"] == 0.5 && o["aimh_prob"] == 0.1 && o["rho"] == 0.999 && o["tune"] === nothing
    # settings by MATLAB lines, the figure, Julia's random numbers
    ws, out = smcrun("dime_d1"; exact=false, plots=true, edit=["('niter',60,'tune',30,'nchain',8)" => "('tune',10,'nchain',8)", "nograph, " => "",
                                                     "estimation(order=1," => "options_.posterior_sampler_options.dime.niter=20;\nestimation(order=1,"])
    @test size(SJC.mat_read(joinpath(out, "dime", "chains.mat"))["chains"]) == (20, 8, 3)
    @test size(ws.oo_["lprob"]) == (10, 8)
    @test any(startswith("d1_trace_lprob"), readdir(joinpath(out, "graphs")))
end

@testset "online against Octave" begin
    for (case, name) in (("online_l1", "l1"), ("online_l3", "l3"), ("online_l4", "l4"))
        ws, out = smcrun(case)
        P(f, v) = (smat(case, f)[v], SJC.mat_read(joinpath(out, "online", f))[v])
        for (f, v) in (("parameters_particles_final.mat", "param"), ("parameters_particles-30.mat", "xparam"))
            a, b = P(f, v)
            # order 3: the third-order terms of the k-order library differ from Dynare's in the last bits
            @test case == "online_l4" ? maximum(abs.(b .- a) ./ abs.(a)) < 1e-12 : b == a
        end
        a = smat(case, "parameters_particles_final.mat")["param"]
        @test ws.oo_["posterior"]["metropolis"]["mean"][:] ≈ vec(sum(a; dims=2) ./ size(a, 2)) rtol = 1e-12
        @test !haskey(ws.oo_, "posterior_mode") && ws.options_["mh_replic"] == 0
    end
    for case in ("online_order1_prefilter", "online_order1_threshold", "online_order1_init3", "online_init2_order1", "online_init2_pruned", "online_init2_order3", "mode_file_online")
        w = sworst(smcrun(case)[1].oo_, case)
        @test w[1] < 1e-15
        w[1] < 1e-15 || println("   ", case, ": ", w)
    end
end

@testset "online: where Dynare stops, and from Julia" begin
    msg(e...) = serr(() -> smcrun("online_l1"; edit=collect(e)))
    @test occursin("multiple of 40", msg("'particles',120" => "'particles',101,'second_resampling',1", "sub_draws=120" => "sub_draws=101"))
    @test occursin("pdraws", msg("smoother, forecast=4, sub_draws=120)" => "bayesian_irf, sub_draws=60)"))
    @test occursin("sub_draws equal to the number of particles", msg("sub_draws=120" => "sub_draws=60"))
    @test occursin("unable to solve the model in 1 tries", msg("'particles',120" => "'particles',120,'liu_west_max_resampling_tries',1"))
    @test occursin("grid", serr(() -> smcrun("online_l1"; plots=true, edit=["stderr u, 0.3, uniform_pdf, , , 0.05, 1;\n" => "", "nograph, " => ""])))
    o = @test_logs (:warn, r"online: Unknown option \(colour\)") SJC.sampler_options("online", "'particles',80,'colour',1")
    @test o["particles"] == 80 && o["liu_west_delta"] == 0.99 && o["second_resampling"] == false
    m = with_logger(() -> JDyn.load(joinpath(SREF, "online_l1", "l1.mod")), NullLogger())
    est = with_logger(() -> JDyn.Estimation(m; posterior_sampler_options="'particles',1000", smoother=false, forecast=0), NullLogger())       # (80 collapse)
    r = JDyn.sample_smc(est)
    @test size(r.particles) == (1000, 4) && size(r.mean) == (4, 30) && all(r.lower .<= r.upper)
    @test JDyn.sample_smc(est; seed=5).particles != r.particles
end

@testset "particle filters with pruning at order 3" begin
    lik(e...; kw...) = smcrun("pruned_order3"; edit=collect(e), kw...)[1].oo_.likelihood_at_initial_parameters
    @test lik() ≈ 113.45738590564638 rtol = 1e-10                                      # sis, Octave 8.4
    gen = "number_of_particles=1000" => "number_of_particles=1000, resampling=generic"
    @test lik(gen) ≈ 116.39836996643947 rtol = 1e-10
    @test occursin("undefined variable", serr(() -> lik("filter_algorithm=sis" => "filter_algorithm=apf")))
    # the default mode starts the components of the pruned state at the right place: both filters agree
    more = "number_of_particles=1000" => "number_of_particles=40000"
    a = lik(more; exact=false)
    @test lik("filter_algorithm=sis" => "filter_algorithm=apf", more; exact=false) ≈ a atol = 0.5
end

@testset "posterior analyses after hssmc and dsmh against Octave" begin
    for case in ("post_hssmc", "post_dsmh")
        w = sworst(smcrun(case)[1].oo_, case)
        @test w[1] < 1e-15
        w[1] < 1e-15 || println("   ", case, ": ", w)
    end
    # the particles themselves, and the bounds of the estimated_params block, which cut the posterior of these samplers
    for (case, name, file) in (("post_hssmc", "h", "hssmc/particles-15-15.mat"), ("post_dsmh", "d", "dsmh/parameters_particles_final.mat"),
                               ("bounds_hssmc", "hb", "hssmc/particles-8-8.mat"), ("bounds_dsmh", "db", "dsmh/parameters_particles_final.mat"))
        a, b = smat(case, "particles_final.mat"), SJC.mat_read(joinpath(smcrun(case)[2], split(file, '/')...))
        @test all(k -> a[k] == b[k], ("particles", "tlogpostkernel", "loglikelihood"))
    end
    small = "smoother," => "smoother, sub_draws=30,"
    @test occursin("no branch for posterior_sampling_method=dsmh", serr(() -> smcrun("post_dsmh"; edit=[small])))
    @test occursin("no branch for posterior_sampling_method=dsmh", serr(() -> smcrun("post_dsmh"; edit=["smoother," => "moments_varendo,"])))
    # posterior_function: with hssmc, dsmh and online Dynare looks for Metropolis-Hastings files; dime_mcmc has its own branch
    fun = "myfun.m" => "function out = myfun(x, M_, o, oo, e, b, d, di)\nout = {x(1)};\nend\n"
    call = ") y pi;" => ") y pi;\nposterior_function(function='myfun', sampling_draws=5);"
    @test occursin("cannot find any mh-history file", serr(() -> smcrun("post_dsmh"; files=[fun], edit=["smoother," => "", call])))
    r = smcrun("dime_d1"; files=[fun], edit=[call])[1]
    x = [only(v) for v in r.oo_["posterior_function_results"].items]
    @test length(x) == 5 && all(in(vec(smat("dime_d1", "chains.mat")["chains"][30:end, :, 1])), x)
end

@testset "smc_posterior_mode_estimation and mode_file" begin
    for case in ("smc_mode_only_hssmc", "smc_mode_only_dime", "mode_file_hssmc", "mode_file_dsmh", "mode_file_dime")
        w = sworst(smcrun(case)[1].oo_, case)
        @test w[1] < 1e-15
        w[1] < 1e-15 || println("   ", case, ": ", w)
    end
    for method in ("dsmh", "online")
        @test occursin("cannot find any mh-history file", serr(() -> smcrun("smc_mode_only_hssmc"; edit=["'hssmc', posterior_sampler_options=('steps',5,'particles',60)" => "'$method'"])))
    end
end
