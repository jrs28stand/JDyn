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
