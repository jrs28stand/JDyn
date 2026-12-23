# The review's findings on estimation, smoother and forecasts (test/review/est) that have no reference from Dynare under Octave: Dynare is wrong,
# stops for want of a graphics toolkit, or cannot read the file. The others: test_dynare_review.jl (test/review/est/refs.mat).
using JDyn, Test, Logging
import JDyn.JDynCore

const EST_DIR = joinpath(@__DIR__, "review", "est")
function est_copy(name)
    work = mktempdir()
    foreach(f -> cp(joinpath(EST_DIR, f), joinpath(work, f)), filter(f -> !endswith(f, ".mat") && (!endswith(f, ".mod") || f == name * ".mod"), readdir(EST_DIR)))
    work
end
function est_run(name; kw...)
    work = est_copy(name)
    ws = with_logger(NullLogger()) do
        redirect_stdout(devnull) do
            cd(() -> JDyn.dynare(name * ".mod"; plots=false, kw...), work)
        end
    end
    ws, work
end

@testset "L1: correlated measurement errors after a singular diffuse stage" begin
    m = with_logger(() -> JDyn.load(joinpath(est_copy("l01_rw_corr_me0"), "l01_rw_corr_me0.mod")), NullLogger())
    ll = map((0, 3, 4)) do algo
        e = JDynCore.Estimation(m; statement=1, kalman_algo=algo)
        JDynCore.log_likelihood(e, e.x0)
    end
    @test ll[1] ≈ ll[3] rtol = 1e-12
    @test ll[2] ≈ ll[3] rtol = 1e-12
end

@testset "L23: data(file=x.xlsx, xls_sheet=, xls_range=)" begin
    ws, _ = est_run("l23_xls")
    @test size(ws.oo_.SmoothedVariables.yo, 1) == 70
    d = JDynCore.read_m_data(joinpath(EST_DIR, "d.m"))
    @test vec(ws.oo_.SmoothedVariables.yo) ≈ d["yo"][1:70] rtol = 1e-8
end

@testset "P44, P26: recursive estimation with a forecast and an auxiliary variable" begin
    ws, work = est_run("p44_recursive_aux")
    F = ws.oo_.RecursiveForecast.Mean
    @test sort(collect(keys(F))) == ["p", "x", "y"]
    @test size(F.x) == (2, 4)
    @test F.y[2, :] ≈ vec(ws.oo_.forecast.Mean.y)
    @test all(n -> isfile(joinpath(work, "p44_recursive_aux_$n", "Output", "p44_recursive_aux_mode.mat")), (60, 80))
    c = ws.vars["oo_recursive_"]
    @test c.shape == (1, 80) && haskey(c.items[60], "posterior_mode")
end
