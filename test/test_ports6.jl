# ports6 (docs/PORTS6_PROGRESS.md)
include("common.jl")
using Test, Logging

@testset "item 1: mh-init-previous-mcmc-multichain-seeds (posterior_sampler_initialization.m:314-320)" begin
    d = mktempdir()
    write(joinpath(d, "ydata.m"), "y = [0.094708; 1.316320; -0.009954; 0.985409; 0.430632; 0.039931; 1.927677; 1.506911; 1.011914; 1.437838; 2.133341; 1.462495; 1.611740; 0.154494; -0.258645; -0.619176; -1.765707; -2.744509; -3.548069; -2.722301; -2.078036; -1.774963; -1.173346; -2.156928; -1.589315; -0.874422; 0.138947; -0.748960; -0.924143; -2.662077; -2.367104; -3.853664; -4.116951; -1.780354; -3.447877; -1.614952; -0.802570; -0.874138; -0.152553; 0.420674; 1.339893; 0.707555; -0.096931; -0.672467; -1.457169; -1.064941; -1.531217; -0.003258; -1.871704; -2.403937; -2.635931; -3.938015; -0.854332; -3.006371; -2.387749; -2.196636; 0.118274; -1.902624; -0.260004; -0.913417; -0.794616; -1.227201; -0.218565; -1.290638; -0.982345; -0.334226; 1.606300; -1.280869; 0.628516; 1.388030; 0.488033; 0.646553; -0.013417; 1.637337; 1.355726; 0.733453; 0.285355; -0.000128; -0.176708; -1.002679];\n")
    write(joinpath(d, "ifp2.mod"), """
var y; varexo e; parameters rho; rho = 0.5;
model; y = rho*y(-1) + e; end;
shocks; var e; stderr 1; end;
estimated_params; rho, normal_pdf, 0.5, 0.2; stderr e, uniform_pdf, , , 0.1, 3; end;
varobs y;
estimation(datafile=ydata, mh_replic=40, mh_nblocks=2, mh_jscale=0.8, nograph, nodiagnostic);
estimation(datafile=ydata, mh_replic=30, mh_nblocks=2, mh_jscale=0.8, nograph, nodiagnostic, mh_initialize_from_previous_mcmc, mh_initialize_from_previous_mcmc_directory='./ifp2');
""")
    prev = JDyn.set_octave_exact!(true)
    try
        # replicate: Dynare 7.2 (Octave 8.4) stops at record.InitialSeeds.algo = record0.InitialSeeds.algo
        err = try
            with_logger(NullLogger()) do
                cd(() -> JDyn.dynare("ifp2.mod"; replicate_dynare_bugs=true, random=:octave, mcmc_rng=:octave), d)
            end
            nothing
        catch e
            e
        end
        @test err !== nothing
        @test occursin("invalid dot name structure assignment because the structure array is empty", sprint(showerror, err))
        # corrected: per-chain seeds, the run completes with two chains, warns once
        lg = Test.TestLogger(min_level=Logging.Debug)
        ws = with_logger(lg) do
            cd(() -> JDyn.dynare("ifp2.mod"; random=:octave, mcmc_rng=:octave), d)
        end
        ids = String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug]
        @test "mh-init-previous-mcmc-multichain-seeds" in ids
        @test isfinite(ws.oo_.posterior_mean.parameters.rho)
        log = read(joinpath(d, "ifp2", "metropolis", "metropolis.log"), String)
        @test occursin("Loading initial values from previous MH", log)
        @test occursin("chain number 2", log)
    finally
        JDyn.set_octave_exact!(prev)
    end
end
