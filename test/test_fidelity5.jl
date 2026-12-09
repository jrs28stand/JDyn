# fidelity5 (docs/FIDELITY5_PROGRESS.md): first-divergence traces of round 5.
include("common.jl")

const FID5_TESTS = joinpath(get(ENV, "DYNARE_ROOT", "/root/ref/dynare-7.2"), "tests")

@testset "item 2: hssmc in Octave's arithmetic, Prior.density, frequentist smoother after SMC (dsge_base_hssmc)" begin
    # dprior's density (@dprior/density.m): uniform priors as -sum(log(p4-p3))
    pr = JDyn.JDynCore.Prior([5, 5], [NaN, NaN], [NaN, NaN], [0.0001, 0.00001], [0.99, 0.1])
    @test JDyn.JDynCore.dprior_logpdf(pr, [0.5, 0.05]) == -(JDyn.JDynCore._glog(0.99 - 0.0001) + JDyn.JDynCore._glog(0.1 - 0.00001))
    @test JDyn.JDynCore.dprior_logpdf(pr, [1.5, 0.05]) == -Inf
    # tests/estimation/hssmc/dsge_base_hssmc.mod with steps=8, lambda=4, particles=200: Dynare 7.2 under Octave 8.4
    d = mktempdir()
    mkpath(joinpath(d, "estimation", "hssmc")); mkpath(joinpath(d, "particle"))
    for f in ("dsge_base.inc", "mysample.m")
        cp(joinpath(FID5_TESTS, "particle", f), joinpath(d, "particle", f))
    end
    txt = read(joinpath(FID5_TESTS, "estimation", "hssmc", "dsge_base_hssmc.mod"), String)
    txt = replace(txt, r"estimation\(order=1.*\);" => "estimation(order=1,posterior_sampling_method='hssmc',posterior_sampler_options=('steps',8,'lambda',4,'particles', 200,'scale',.5,'target', .25));")
    write(joinpath(d, "estimation", "hssmc", "small_hssmc.mod"), txt)
    prev = JDyn.set_octave_exact!(true)
    try
        ws = with_logger(NullLogger()) do
            cd(() -> JDyn.dynare("small_hssmc.mod"; replicate_dynare_bugs=true, random=:octave, mcmc_rng=:octave), joinpath(d, "estimation", "hssmc"))
        end
        hx(x) = reinterpret(UInt64, Float64(x))
        @test hx(ws.oo_.MarginalDensity.hssmc) == 0x407128e2654164b0
        @test hx.(vec(ws.oo_.posterior.metropolis.mean)) == UInt64[0x3fa75ae43f71c777, 0x3fb95cb794968eff, 0x3f5a8f612d76903f, 0x3fa3dea4fee30334,
            0x3fdfa9f4bdd8e641, 0x3fef12b460ecb891, 0x3fd9e09491a05473, 0x405740688bc7e23d, 0x3fa797225f155ad7, 0x3fc33eb264a6ba8e]
        # the frequentist smoother at the posterior mean (dynare_estimation_1.m; no smoother option)
        @test hx(ws.oo_.SmoothedVariables.y[5]) == 0x40014cbbdfd63302
    finally
        JDyn.set_octave_exact!(prev)
    end
end
