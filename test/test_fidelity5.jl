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

@testset "item 3: mh_initialize_from_previous_mcmc (estimation/fs2000_init_from_previous)" begin
    # an AR(1) estimated twice in one file, the second run starting from the first's last draw and generator states
    # (Dynare 7.2 under Octave: posterior means 3fe69a6ae138bdf2 3ff1b60fefa46dd0)
    d = mktempdir()
    write(joinpath(d, "ydata.m"), "y = [0.094708; 1.316320; -0.009954; 0.985409; 0.430632; 0.039931; 1.927677; 1.506911; 1.011914; 1.437838; 2.133341; 1.462495; 1.611740; 0.154494; -0.258645; -0.619176; -1.765707; -2.744509; -3.548069; -2.722301; -2.078036; -1.774963; -1.173346; -2.156928; -1.589315; -0.874422; 0.138947; -0.748960; -0.924143; -2.662077; -2.367104; -3.853664; -4.116951; -1.780354; -3.447877; -1.614952; -0.802570; -0.874138; -0.152553; 0.420674; 1.339893; 0.707555; -0.096931; -0.672467; -1.457169; -1.064941; -1.531217; -0.003258; -1.871704; -2.403937; -2.635931; -3.938015; -0.854332; -3.006371; -2.387749; -2.196636; 0.118274; -1.902624; -0.260004; -0.913417; -0.794616; -1.227201; -0.218565; -1.290638; -0.982345; -0.334226; 1.606300; -1.280869; 0.628516; 1.388030; 0.488033; 0.646553; -0.013417; 1.637337; 1.355726; 0.733453; 0.285355; -0.000128; -0.176708; -1.002679];\n")
    write(joinpath(d, "ifpt.mod"), """
var y; varexo e; parameters rho; rho = 0.5;
model; y = rho*y(-1) + e; end;
shocks; var e; stderr 1; end;
estimated_params; rho, normal_pdf, 0.5, 0.2; stderr e, uniform_pdf, , , 0.1, 3; end;
varobs y;
estimation(datafile=ydata, mh_replic=40, mh_nblocks=1, mh_jscale=0.8, nograph, nodiagnostic);
estimation(datafile=ydata, mh_replic=30, mh_nblocks=1, mh_jscale=0.8, nograph, nodiagnostic, mh_initialize_from_previous_mcmc, mh_initialize_from_previous_mcmc_directory='./ifpt');
""")
    prev = JDyn.set_octave_exact!(true)
    try
        ws = with_logger(NullLogger()) do
            cd(() -> JDyn.dynare("ifpt.mod"; replicate_dynare_bugs=true, random=:octave, mcmc_rng=:octave), d)
        end
        @test isfile(joinpath(d, "ifpt", "prior", "definition.mat"))           # set_prior.m writes it at every estimation
        log = read(joinpath(d, "ifpt", "metropolis", "metropolis.log"), String)
        @test occursin("Loading initial values from previous MH", log)
        @test reinterpret(UInt64, ws.oo_.posterior_mean.parameters.rho) == 0x3fe69a6ae138bdf2
        @test reinterpret(UInt64, ws.oo_.posterior_mean.shocks_std.e) == 0x3ff1b60fefa46dd0
    finally
        JDyn.set_octave_exact!(prev)
    end
end
