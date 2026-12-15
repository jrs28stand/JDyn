# ports6 (docs/PORTS6_PROGRESS.md)
include("common.jl")
using Test, Logging, MAT, Statistics, LinearAlgebra, Random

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

@testset "item 2: cvd-me-nodecomposition (compute_moments_varendo.m:168, 260)" begin
    PD = joinpath(@__DIR__, "ref_posterior")
    d = mktempdir()
    for f in readdir(PD)
        (endswith(f, ".m") || endswith(f, ".mod") || endswith(f, ".mat")) && cp(joinpath(PD, f), joinpath(d, f); force=true)
    end
    m = with_logger(NullLogger()) do
        JDyn.load(joinpath(d, "postmom_nk.mod"); extra_args=["-DPM=1"])
    end
    r = matread(joinpath(PD, "postmom_nk_1.mat"))      # nk case 1: measurement errors on the observables
    est = with_logger(NullLogger()) do
        JDyn.Estimation(m; datafile=joinpath(d, "est_nk_data.m"), allow_unsupported=true, mh_conf_sig=Float64(r["mh_conf_sig"]))
    end
    vl = String.(split(r["vartan"], ";"))
    th = Matrix(r["pdraws"])[1:5, :]
    run(rep) = (JDyn.reset_dynare_bug_warnings!(); lg = Test.TestLogger(min_level=Logging.Debug);
                res = try
                    with_logger(lg) do
                        JDyn.posterior_theoretical_moments(est; params=th, var_list=vl, steps=[1, 4], nodecomposition=true, density=false, replicate_dynare_bugs=rep)
                    end
                catch e
                    e
                end; (res, String[x.kwargs[:dynare_bug] for x in lg.logs if x.group == :dynare_bug]))
    res, ids = run(false)
    @test "cvd-me-nodecomposition" in ids
    @test res.variance_decomposition === nothing && res.conditional_variance_decomposition_me !== nothing
    res, ids = run(true)
    @test "cvd-me-nodecomposition" in ids
    @test res isa JDyn.EstimationError && occursin("observable_name_requested_vars", sprint(showerror, res))
end

@testset "item 2: particle filter slips (corrected by default, Dynare's with replicate_dynare_bugs)" begin
    J = JDyn
    NLREF = joinpath(@__DIR__, "ref_nonlinear")
    a2(v) = v isa Number ? fill(Float64(v), 1, 1) : ndims(v) == 1 ? reshape(Float64.(v), :, 1) : Matrix{Float64}(v)
    vec_(v) = Float64.(vec(v))
    L = matread(joinpath(NLREF, "nl_rbc_lik.mat"))
    Rr = L["rf"]
    R = J.NLReducedForm(a2(Rr["ghx"]), a2(Rr["ghu"]), a2(Rr["ghxx"]), a2(Rr["ghuu"]), a2(Rr["ghxu"]), vec_(Rr["ghs2"]), vec_(Rr["steadystate"]),
                        vec_(Rr["constant"]), vec_(Rr["state_variables_steady_state"]), Int.(vec(Rr["mf0"])), Int.(vec(Rr["mf1"])), a2(Rr["Q"]),
                        a2(Rr["H"]), vec_(Rr["StateVectorMean"]), a2(Rr["StateVectorVariance"]))
    Y = Matrix{Float64}(L["data"]')
    function run(alg, N, rep; kw...)
        po = J.ParticleOptions(; filter_algorithm=alg, number_of_particles=N, replicate_dynare_bugs=rep, kw...)
        JDyn.reset_dynare_bug_warnings!()
        lg = Test.TestLogger(min_level=Logging.Debug)
        lik = with_logger(lg) do
            J.NONLINEAR_FILTERS[alg](R, Y, 1, po, J.OctaveStream(0))[2]
        end
        lik, String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug]
    end
    # replicated = Dynare's per-period likelihoods (Octave 8.4 reference of test_nonlinear_estimation.jl); corrected differs and warns
    for (name, alg, N, id, kw) in (("sis_generic_t", "sis", 1000, "particle-resampling-threshold", (resampling="generic", resampling_threshold=19.0)),
                                   ("sis_generic_low", "sis", 1000, "particle-sis-generic-no-resampling", (resampling="generic", resampling_threshold=0.001)),
                                   ("sis_strat", "sis", 1000, "particle-stratified-resampling", (resampling_method="stratified",)),
                                   ("apf", "apf", 1000, "particle-apf-student-weights", NamedTuple()))
        Ld = vec(L["$(name)_lik"][:, 1])
        lr, idr = run(alg, N, true; kw...)
        fin = isfinite.(Ld)
        @test fin == isfinite.(lr)
        @test maximum(abs.(lr[fin] .- Ld[fin])) < 1e-9
        lc, idc = run(alg, N, false; kw...)
        id == "particle-resampling-threshold" && continue        # no period of this sample has the two thresholds decide differently (unit test below)
        @test id in idr
        @test id in idc
        @test !(isfinite.(lc) == fin) || maximum(abs.(lc[fin] .- lr[fin])) > 1e-6
    end
    # the stratified sorted uniforms: element-wise power, then cumprod and reverse (ascending order statistics)
    w = fill(0.25, 4)
    idx, c = zeros(Int, 4), zeros(4)
    @test J.stratified_indices!(idx, c, w, [0.9, 0.5, 0.9, 0.9]; dynare=false) == [3, 3, 4, 4]
    w30 = [fill(1 / 30, 30); zeros(70)]                           # neff 30: below 0.5 * 100 particles, above 0.5 * 50 periods
    @test J.must_resample(J.ParticleOptions(resampling="generic", resampling_threshold=0.5), w30, 50)
    @test !J.must_resample(J.ParticleOptions(resampling="generic", resampling_threshold=0.5, replicate_dynare_bugs=true), w30, 50)
end

@testset "item 2: posterior-measurement-error-cholesky (prior_posterior_statistics_core.m:475)" begin
    mod = """
var y1 y2 x; varexo e; parameters rho;
rho = 0.5;
model; x = rho*x(-1) + e; y1 = x; y2 = x; end;
shocks; var e; stderr 1; var y1; stderr 1; var y2; stderr 1; corr y1, y2 = 0.9; end;
estimated_params; stderr e, uniform_pdf, , , 0.1, 3; end;
varobs y1 y2;
"""
    d = mktempdir()
    write(joinpath(d, "mec.mod"), mod)
    write(joinpath(d, "mec_data.m"), "y1 = [0.1;0.3;-0.1;0.2;0.5;0.0;-0.3;0.1;0.2;0.4;0.0;-0.2];\ny2 = [0.2;0.1;0.0;0.4;0.4;-0.1;-0.2;0.1;0.3;0.2;0.1;-0.1];\n")
    for rep in (false, true)
        m = with_logger(NullLogger()) do
            JDyn.load(joinpath(d, "mec.mod"))
        end
        m.matlab_options["replicate_dynare_bugs"] = rep
        est = with_logger(NullLogger()) do
            JDyn.Estimation(m; datafile=joinpath(d, "mec_data.m"), allow_unsupported=true)
        end
        JDyn.reset_dynare_bug_warnings!()
        lg = Test.TestLogger(min_level=Logging.Debug)
        pf = with_logger(lg) do
            JDyn.posterior_forecast(est; params=reshape([1.0], 1, 1), horizon=4000, rng=JDyn.OctaveRNG(3), mh_conf_sig=0.9, keep_draws=true)
        end
        ids = String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug]
        @test "posterior-measurement-error-cholesky" in ids
        E = pf.me_draws[1, :, :] .- pf.point_draws[1, :, 1:2]         # measurement-error draws of y1, y2 (horizon x variables)
        S = cov(E)
        Hm = [1 0.9; 0.9 1.0]
        U = Matrix(cholesky(Hm).U)
        @test maximum(abs.(S .- (rep ? U * U' : Hm))) < 0.12
    end
end

@testset "item 2: check-calibrated-covariances-no-correlation (set_all_parameters.m)" begin
    d = mktempdir()
    write(joinpath(d, "ccc.mod"), """
var y1 y2; varexo e1 e2; parameters rho;
rho = 0.5;
model; y1 = rho*y1(-1) + e1; y2 = rho*y2(-1) + e2; end;
shocks; var e1; stderr 1; var e2; stderr 1; var e1, e2 = 0.3; end;
estimated_params; stderr e1, uniform_pdf, , , 0.1, 3; end;
varobs y1 y2;
""")
    data = randn(MersenneTwister(1), 20, 2)
    for rep in (false, true)
        m = with_logger(NullLogger()) do
            JDyn.load(joinpath(d, "ccc.mod"))
        end
        m.matlab_options["replicate_dynare_bugs"] = rep
        JDyn.reset_dynare_bug_warnings!()
        lg = Test.TestLogger(min_level=Logging.Debug)
        est = with_logger(lg) do
            JDyn.Estimation(m; data=data, allow_unsupported=true)
        end
        @test ("check-calibrated-covariances-no-correlation" in String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug])
        Q, _ = JDyn.covariances(est, [2.0])
        @test Q[1, 1] == 4.0
        @test Q[1, 2] == (rep ? 0.0 : 0.3) && Q[2, 1] == Q[1, 2]       # Dynare rebuilds Sigma_e from the correlation matrix: the covariance is lost
    end
end

@testset "item 2: dsge-var-sample-size (dsge_var_likelihood.m)" begin
    DV = joinpath(@__DIR__, "ref_dsge_var")
    d = mktempdir()
    for f in readdir(DV)
        (endswith(f, ".m") || endswith(f, ".mod") || endswith(f, ".mat")) && cp(joinpath(DV, f), joinpath(d, f); force=true)
    end
    r = matread(joinpath(DV, "est_dvar_v0.mat"))
    out = Float64[]
    for rep in (false, true)
        m = with_logger(NullLogger()) do
            JDyn.load(joinpath(d, "est_dvar.mod"); extra_args=["-DVARIANT=0"])
        end
        m.matlab_options["replicate_dynare_bugs"] = rep
        est = with_logger(NullLogger()) do
            JDyn.Estimation(m; allow_unsupported=true)
        end
        JDyn.reset_dynare_bug_warnings!()
        lg = Test.TestLogger(min_level=Logging.Debug)
        lp = with_logger(lg) do
            JDyn.log_posterior(est, r["X"][:, 1])
        end
        @test "dsge-var-sample-size" in String[x.kwargs[:dynare_bug] for x in lg.logs if x.group == :dynare_bug]
        rep && @test -lp ≈ r["fval"][1] rtol = 1e-11
        push!(out, lp)
    end
    @test abs(out[1] - out[2]) > 1e-6
end

@testset "item 2: dynare-solve-block-columns (dynare_solve.m, structurally singular Jacobian)" begin
    # pydyn's reference/ur_ss.mod: z = z(-1) + ez makes the static model singular (a continuum of steady states)
    d = mktempdir()
    write(joinpath(d, "ur_ss.mod"), """
var y c k a z;
varexo ea ez;
parameters alpha beta delta rho;
alpha = 0.36; beta = 0.99; delta = 0.025; rho = 0.95;
model;
a = rho*a(-1) + ea;
z = z(-1) + ez;
1/c = beta/c(+1)*(alpha*exp(a(+1))*k^(alpha-1)*exp(z(+1))^(1-alpha) + 1 - delta);
y = exp(a)*k(-1)^alpha*exp(z)^(1-alpha);
k = y - c + (1-delta)*k(-1);
end;
shocks; var ea; stderr 0.01; var ez; stderr 0.005; end;
initval;
z = 0.5; a = 0; k = 40; y = 3; c = 2.5;
end;
steady;
""")
    out = Dict{Bool,Any}()
    for rep in (false, true)
        m = with_logger(NullLogger()) do
            JDyn.load(joinpath(d, "ur_ss.mod"))
        end
        m.matlab_options["replicate_dynare_bugs"] = rep
        JDyn.reset_dynare_bug_warnings!()
        lg = Test.TestLogger(min_level=Logging.Debug)
        out[rep] = try
            with_logger(lg) do
                JDyn._solve_static(m, [3.0, 2.5, 40.0, 0.0, 0.5], zeros(2), m.params; maxit=50, asis=true)
            end
        catch e
            e
        end
        @test "dynare-solve-block-columns" in String[x.kwargs[:dynare_bug] for x in lg.logs if x.group == :dynare_bug]
    end
    # Dynare 7.2 (Octave 8.4, pydyn's reference/clean_ur_ss.mat): k keeps its initval 40, z moves from 0.5 to 0.0516
    @test out[true] isa Vector && out[true][3] == 40.0
    @test !(out[false] isa Vector) || out[false] != out[true]
end

@testset "item 3: check(markowitz=...) is honoured (resol.m's steady state through the bytecode MEX file)" begin
    base = read(joinpath(@__DIR__, "data", "bytecode", "bytecode_static_markowitz.mod"), String)
    function ys_of(opt)
        txt = replace(replace(base, "@#define pre = \"\"\n" => "", "@#define opt = \"\"\n" => "", "@{pre}\n" => ""), "steady(solve_algo=5@{opt});" => "check($opt);")
        d = mktempdir(); write(joinpath(d, "mk.mod"), txt)
        m = with_logger(NullLogger()) do
            JDyn.load(joinpath(d, "mk.mod"))
        end
        JDyn.steady_state(m)[1]
    end
    # Octave 8.4 / Dynare 7.2: evaluate_steady_state after check(solve_algo=5, markowitz=50) and after check(solve_algo=5, markowitz default)
    oct50 = [19.28171806591731, 1.6492973487489928, 0.3195597847169156, 1.2636629874306486, 1, 4.1053665947016125e-48, 0.93239973489245853]
    oct05 = [19.281718065917435, 1.6492973487489977, 0.31955978471691654, 1.2636629874306473, 1, 4.1053665947016125e-48, 0.93239973489246031]
    y50, y05 = ys_of("solve_algo=5, markowitz=50"), ys_of("solve_algo=5")
    @test y50 ≈ oct50 rtol = 1e-11
    @test y05 ≈ oct05 rtol = 1e-11
    @test y50 != y05                                   # the value is read (Octave: 1.2e-13 apart)
end
