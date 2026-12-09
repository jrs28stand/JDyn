# fidelity4 (docs/FIDELITY4_PROGRESS.md): first-divergence traces of round 4.
include("common.jl")

const FID4_TESTS = joinpath(get(ENV, "DYNARE_ROOT", "/root/ref/dynare-7.2"), "tests")

@testset "item 1: stoch_simul function form raises print_info's MATLAB error (decision_rules/ar_qz_test)" begin
    d = mktempdir()
    cp(joinpath(FID4_TESTS, "decision_rules", "ar_qz_test.mod"), joinpath(d, "ar_qz_test.mod"))
    ws = with_logger(NullLogger()) do; cd(() -> JDyn.dynare("ar_qz_test.mod"), d); end
    # Dynare 7.2's log: ar1(-1) -> ar1 1, e -> white_noise 1, ar1 1 (the unit root is stable at qz_criterium 1+1e-6)
    @test vec(ws.oo_.dr.ghx) == [0.0, 1.0, 0.0]
    # the second call (qz_criterium 1-1e-6) fails inside the file's try; an [info, ...] = stoch_simul(M_, options_, oo_, var_list)
    # with noprint returns Dynare's info code instead
    write(joinpath(d, "t.mod"), """
var white_noise ar1 junk; varexo e; parameters phi; phi = 1;
model; white_noise = e; ar1 = phi*ar1(-1) + e; junk = 0.9*junk(+1); end;
steady_state_model; white_noise = 0; ar1 = 0; junk = 0; end;
shocks; var e = 1; end;
stoch_simul(order=1, noprint, irf=0);
options_.qz_criterium = 1-1e-6;
[info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list_);
if info(1) ~= 3
    error('expected info 3');
end
caught = 0;
options_.noprint = 0;
try
    [info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list_);
catch
    caught = 1;
end
if ~caught
    error('print_info did not raise');
end
""")
    @test with_logger(NullLogger()) do; cd(() -> JDyn.dynare("t.mod"), d); end !== nothing
end

@testset "item 2: <fname>_prior_restrictions.m in the objective, statistics-package normpdf (Gali_2015)" begin
    # normpdf as the statistics package 1.6.3 computes it (Octave: num2hex(normpdf(kappa, 0.03, 0.02)) = 401ae52e0b4ab1e6)
    kappa = reinterpret(Float64, 0x3fae761a8b3fa7fe)
    r = JDyn.JDynCore.BUILTINS["normpdf"](nothing, Any[kappa, 0.03, 0.02], 1)
    @test reinterpret(UInt64, only(JDyn.JDynCore.farr(r))) == 0x401ae52e0b4ab1e6
    src = joinpath(FID4_TESTS, "estimation", "system_prior_restriction")
    d = mktempdir()
    for f in ("Gali_2015_prior_restrictions.m", "Gali_2015_PC_slope.m")
        cp(joinpath(src, f), joinpath(d, f))
    end
    txt = read(joinpath(src, "Gali_2015.mod"), String)
    txt = txt[1:findfirst("hh_fig=figure", txt)[1]-1] *
          "estimation(datafile='sim_data',mode_compute=0,diffuse_filter,nobs=100,smoother);\n"
    write(joinpath(d, "Gali_2015.mod"), txt)
    prev = JDyn.set_octave_exact!(true)
    try
        ws = with_logger(NullLogger()) do
            cd(() -> JDyn.dynare("Gali_2015.mod"; replicate_dynare_bugs=true, random=:octave), d)
        end
        est = ws.state[:est_last].est
        @test est.prior_restrictions !== nothing
        # Dynare 7.2 under Octave (traced dsge_likelihood, the second estimation's first call): fval at the initial values
        fv = JDyn.JDynCore._dsge_likelihood(est, est.x0)[1]
        @test reinterpret(UInt64, fv) == 0xc07be82f41a28c8c
    finally
        JDyn.set_octave_exact!(prev)
    end
end

@testset "item 3: consider_only_observed selects the observed variables; an empty list is no list" begin
    d = mktempdir()
    write(joinpath(d, "co.mod"), """
var y x; varexo e u; parameters rho;
rho = 0.5;
model; x = rho*x(-1) + u; y = x + e; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
varobs y;
estimated_params; rho, beta_pdf, 0.5, 0.1; end;
estimation(datafile=codata, mode_compute=0, consider_only_observed);
""")
    write(joinpath(d, "codata.m"), "y = [" * join(string.(0.1 .* sin.(1:30)), "; ") * "];\n")
    m = with_logger(NullLogger()) do; JDyn.load(joinpath(d, "co.mod")); end
    est = with_logger(NullLogger()) do; cd(() -> JDyn.Estimation(m), d); end
    @test JDyn.JDynCore.moment_variable_list(est) == ["y"]
    @test JDyn.JDynCore.moment_variable_list(est; var_list=String[]) == ["y"]     # dynare()'s statement without a list
    @test JDyn.JDynCore.moment_variable_list(est; var_list=["x"]) == ["x"]
end

@testset "item 3: prior_posterior_statistics('prior', ...) with the smoother from the .mod file's MATLAB lines" begin
    d = mktempdir()
    write(joinpath(d, "ppdata.m"), "y = [0.03464747365076739; 0.13893825701508647; -0.03144451228824713; -0.03348755159416822; -0.13387682310925492; 0.00507428559231142; 0.03831219686066549; 0.12014477502918804; 0.026604908087483854; -0.046689538594557774; -0.10066285801622332; -0.060055476281413736; 0.05534885030066096; 0.07906146982006948; 0.09129488345659817; -0.06079754863996652; -0.05903203934726656; -0.11656421632032513; 0.059981062314754925; 0.04367387605200495; 0.1329603929327331; -0.05086750372735789; -0.03495252143140349; -0.1389203656143565; 0.03285238847646016; 0.03336569038571088; 0.13447189194153186; -0.006910595948580036; -0.03787587170803115; -0.1212068432157447; -0.024532329456321424; 0.046121145659614865; 0.10198223003038366; 0.05798755379683346; -0.05486621941142517; -0.08040240545596097; -0.08948102929296921; 0.06061288849889902; 0.060174678793385096; 0.11522036457426298; -0.06026071221506368; -0.044452947833947674; -0.13223275039532922; 0.05169969613254092; 0.03528596069635259; 0.13886127941735682; -0.034228805812653605; -0.03326809608074951; -0.13503208623427113; 0.008725054953525883; 0.03745443337712123; 0.12224537388211548; 0.02246777606238807; -0.045554793418271074; -0.10329236415264317; -0.05591190475360885; 0.054371738962889556; 0.08174880914799719; 0.08764441628742989; -0.060404065563114576];\n")
    write(joinpath(d, "pp3.mod"), """
var y x; varexo e u; parameters rho;
rho = 0.5;
model; x = rho*x(-1) + u; y = x + e; end;
shocks; var e; stderr 0.1; var u; stderr 0.1; end;
varobs y;
estimated_params; rho, normal_pdf, 0.5, 0.1; end;
estimation(datafile=ppdata, mh_replic=0, smoother, mode_compute=4) y x;
options_.prior_draws=5;
oo_=prior_posterior_statistics('prior',dataset_,dataset_info,M_,oo_,options_,estim_params_,bayestopt_);
""")
    prev = JDyn.set_octave_exact!(true)
    try
        ws = with_logger(NullLogger()) do; cd(() -> JDyn.dynare("pp3.mod"; random=:octave, replicate_dynare_bugs=true), d); end
        # Dynare 7.2 under Octave 8.4 (same file; the 5 prior draws are seeded randn draws)
        @test isapprox(ws.oo_.SmoothedShocks.Mean.e[1:3], [0.00020189375234919599, 0.070923301398752761, -0.025672642058283991]; rtol=1e-12)
        @test isapprox(ws.oo_.SmoothedVariables.Mean.x[1:3], [0.034445579898418198, 0.068014955616333694, -0.0057718702299631285]; rtol=1e-12)
        @test isapprox(ws.oo_.SmoothedShocks.Var.u[1:2], [4.5281917031957209e-07, 2.2196807636152823e-05]; rtol=1e-12)
    finally
        JDyn.set_octave_exact!(prev)
    end
end

@testset "item 5: exist(name, 'file') of the Octave functions JDyn ports (optimizers/fs2000_7, fs2000_3)" begin
    d = mktempdir()
    write(joinpath(d, "ex.mod"), """
var y; varexo e; parameters rho; rho = 0.5;
model; y = rho*y(-1) + e; end;
a = exist('fminsearch','file'); b = exist('fminunc','file'); c = exist('simulannealbnd','file');
if a ~= 2 || b ~= 2 || c ~= 0
    error('exist values differ from Octave 8.4');
end
""")
    @test with_logger(NullLogger()) do; cd(() -> JDyn.dynare("ex.mod"), d); end !== nothing
end

@testset "item 5: observation trends: Y = data - (constant + trend) as dsge_likelihood.m (kalman_filter_smoother/fs2000a)" begin
    src = joinpath(FID4_TESTS, "kalman_filter_smoother")
    d = mktempdir()
    cp(joinpath(src, "fsdat_simul.m"), joinpath(d, "fsdat_simul.m"))
    txt = read(joinpath(src, "fs2000a.mod"), String)
    txt = replace(txt, "mode_compute=4" => "mode_compute=0")
    write(joinpath(d, "fs2000a.mod"), txt)
    prev = JDyn.set_octave_exact!(true)
    try
        ws = with_logger(NullLogger()) do; cd(() -> JDyn.dynare("fs2000a.mod"; replicate_dynare_bugs=true), d); end
        est = ws.state[:est_last].est
        # Dynare 7.2 under Octave (traced dsge_likelihood, first call): 0xc09192c24a0ea202
        @test reinterpret(UInt64, JDyn.JDynCore._dsge_likelihood(est, est.x0)[1]) == 0xc09192c24a0ea202
    finally
        JDyn.set_octave_exact!(prev)
    end
end

@testset "item 8: modified harmonic mean with Dynare's recursive covariance (Octave mode): failed chol gives NaN" begin
    # draws that do not move: compute_mh_covariance_matrix.m's covariance is 0, chol fails, marginal_density.m carries on with
    # logdetSIGMA = NaN and the estimate is NaN (observation_trends_and_prefiltering/MCMC/Trend_prefilter_MC under Octave 8.4)
    # identical draws: covariance 0, inv all Inf, every deviation NaN, no draw selected, +Inf for every p
    x = repeat([0.3 0.7 1.1], 50, 1)
    lp = fill(-10.0, 50)
    # draws moving in the last bits: recursive_moments.m's covariance is not positive definite to Octave's chol (checked in Octave
    # 8.4: chol fails), logdet NaN, estimate NaN
    x2 = [0.3 0.7 1.1] .+ [((i % 3) - 1) * 1e-16 for i in 1:50, j in 1:3] .* [1 2 3]
    prev = JDyn.set_octave_exact!(true)
    try
        @test isinf(JDyn.JDynCore._marginal_density_mhm_octave(x, lp, -10.0, 3))
        @test isnan(JDyn.JDynCore._marginal_density_mhm_octave(x2, lp, -10.0, 3))
    finally
        JDyn.set_octave_exact!(prev)
    end
end

@testset "item 5: heteroskedastic filter's R*Qvec*R' in Octave's products (fs2000_het_sample_restriction)" begin
    src = joinpath(FID4_TESTS, "estimation")
    root = mktempdir()
    d = joinpath(root, "heteroskedastic_shocks"); mkpath(d)
    cp(joinpath(src, "fsdat_simul.m"), joinpath(root, "fsdat_simul.m"))
    for f in readdir(joinpath(src, "heteroskedastic_shocks"))
        endswith(f, ".inc") && cp(joinpath(src, "heteroskedastic_shocks", f), joinpath(d, f))
    end
    txt = read(joinpath(src, "heteroskedastic_shocks", "fs2000_het_sample_restriction.mod"), String)
    txt = replace(txt, "mode_compute=5" => "mode_compute=0")
    txt = txt[1:findfirst("heteroskedastic_filter);", txt)[end]] * "\n"
    write(joinpath(d, "fs2000_het_sample_restriction.mod"), txt)
    prev = JDyn.set_octave_exact!(true)
    try
        ws = with_logger(NullLogger()) do; cd(() -> JDyn.dynare("fs2000_het_sample_restriction.mod"; replicate_dynare_bugs=true), d); end
        est = ws.state[:est_last].est
        # Dynare 7.2 under Octave (traced dsge_likelihood, first call): 0xc08a0d89f38ff8af
        @test reinterpret(UInt64, JDyn.JDynCore._dsge_likelihood(est, est.x0)[1]) == 0xc08a0d89f38ff8af
    finally
        JDyn.set_octave_exact!(prev)
    end
end
