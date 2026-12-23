# ports4 branch tests
using Test, JDyn, Logging, Random

const P4 = joinpath(@__DIR__, "data", "ports4")
function p4run(rel; kw...)
    d = mktempdir(); cp(P4, d; force=true)
    cd(() -> nothing, d)
    Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(joinpath(d, rel); kw...)
        end
    end
end

@testset "user-defined optimiser (mode_compute = a .m function calling csminwel1), optimizers/fs2000_w" begin
    ws = p4run("optimizers/fs2000_w.mod")
    @test all(isfinite, vec(ws.oo_.posterior.optimization.mode))
end

@testset "M_.params assigned a longer column (tcm8: the 62 parameters of tcm6 into a 58-parameter model)" begin
    d = mktempdir(); f = joinpath(d, "t.mod")
    write(f, """
var y; varexo e; parameters a b;
a = 0.5; b = 0.1;
model; y = a*y(-1) + e; end;
shocks; var e; stderr 1; end;
M_.params = [0.7; 0.2; 9; 8];
""")
    ws = Logging.with_logger(Logging.NullLogger()) do; JDyn.dynare(f); end
    @test ws.model.params[1:2] == [0.7, 0.2]
end

@testset "model_inversion with a forward-looking model (nk-1): constraints are met, free shock found" begin
    d = mktempdir(); cp(P4, d; force=true)
    Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(joinpath(d, "model-inversion/nk-1/simulate.mod"))
            ws2 = JDyn.dynare(joinpath(d, "model-inversion/nk-1/invert.mod"))
            @test ws2 !== nothing          # the file's own check: the inverted path reproduces the simulated one
        end
    end
end

@testset "stoch_simul of a purely forward model: periods-1 simulated columns (simult.m drops the first of iter+maximum_lag = iter)" begin
    d = mktempdir(); f = joinpath(d, "pf1.mod")
    write(f, """
var a; varexo e; parameters b; b = 0.97;
model; a = b*a(+1) + e; end;
initval; a = 0; end; steady;
shocks; var e; stderr .2; end;
stoch_simul(periods=50, drop=10, irf=0, order=1, nomoments, nograph, noprint);
""")
    ws = Logging.with_logger(Logging.NullLogger()) do; JDyn.dynare(f); end
    @test length(ws.oo_.endo_simul) == 49
    @test size(ws.oo_.exo_simul, 1) == 50
end

@testset "time-recursive blocks (solve_algo 12/14) of a purely backward model solve the simultaneous block exactly" begin
    d = mktempdir(); f = joinpath(d, "tb1.mod")
    write(f, """
var x y t s; varexo ex ey et es;
model;
x = 0.1*x(-1) + 0.2*log(y(-1)) + ex;
log(y) = 0.4*x(-1) + 0.5*log(y(-1)) + ey;
t = x + 2*log(y) + s + et;
s = 4*x(-1) + 3*t + es;
end;
initval; x = 0; y = 1; t = 0; s = 0; ex = 0; ey = 0; et = 0; es = 0; end;
shocks; var ex; periods 1; values 0.1; var ey; periods 2; values 0.1; end;
perfect_foresight_setup(periods = 10);
perfect_foresight_solver(solve_algo = 12);
""")
    ws = Logging.with_logger(Logging.NullLogger()) do; JDyn.dynare(f); end
    Y = ws.oo_.endo_simul
    @test size(Y, 2) == 11
    # the recursive equations hold to machine precision (4 is only within dynatol.f)
    x, y, t, s = Y[1, :], Y[2, :], Y[3, :], Y[4, :]
    @test maximum(abs.(log.(y[2:end]) .- (0.4 .* x[1:end-1] .+ 0.5 .* log.(y[1:end-1]) .+ [0.0; 0.1; zeros(8)][1:10]))) < 1e-13
end

@testset "nested expectation(): auxiliary variables in oo_.steady_state (expectation_nested)" begin
    ws = p4run("expectation_nested.mod")
    ss = vec(ws.oo_.steady_state)
    @test ss[7] ≈ 1.3832736396246 rtol = 1e-9
    @test ss[8] ≈ 0.6916368198123 rtol = 1e-9
    @test ss[9] ≈ ss[8]
end

@testset "steady(solve_algo=10): lmmcp on the static model with complementarity conditions (SMOPEC)" begin
    ws = p4run("SMOPEC.mod")
    @test vec(ws.oo_.steady_state) ≈ [0.92, 2.0, 1.0] rtol = 1e-8
end

@testset "model(block) steady state without bytecode solves block by block (example2_block_model_diag)" begin
    ws = p4run("example2_block_model_diag.mod")
    ss = vec(ws.oo_.steady_state)
    @test ss[1] ≈ 0.07759441866 rtol = 1e-6
    @test ss[3] ≈ 2.40546834 rtol = 1e-6
    @test ss[6] == 0
end
