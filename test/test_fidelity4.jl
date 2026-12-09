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
