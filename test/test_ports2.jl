# ports2 branch tests
using Test, JDyn, Random, Logging

@testset "dynare_solve redraw rule shared with the backward routines (steady.jl)" begin
    # f(x) = [log(x1) - 1, x2 - 3]: NaN at x1 = 0 (the default), so the guess is repaired.
    fun(x) = [log(x[1]) - 1.0, x[2] - 3.0]
    jac(x) = [1 / x[1] 0.0; 0.0 1.0]
    x0 = [0.0, 2.0]
    xc, okc = JDyn._dynare_solve(fun, jac, x0; tolf=1e-10, tolx=1e-12, maxit=50, rng=MersenneTwister(1), bugs=false)[1:2]
    @test okc && xc ≈ [exp(1.0), 3.0]                     # corrected: the 0 entry is redrawn
    okr = JDyn._dynare_solve(fun, jac, x0; tolf=1e-10, tolx=1e-12, maxit=50, rng=MersenneTwister(1), bugs=true)[2]
    @test !okr                                            # Dynare's find(x) redraws x2 and keeps x1 = 0
end

@testset "korder-varexo-det: order 3 with varexo_det" begin
    src = read(joinpath(@__DIR__, "ref_parity", "xdet", "xdet_o2.mod"), String)
    src = replace(src, r"stoch_simul\([^)]*\)[^;]*;" => "stoch_simul(order=3, nograph, noprint);")
    d = mktempdir(); f = joinpath(d, "xdet3.mod"); write(f, src)
    ws = Logging.with_logger(Logging.NullLogger()) do
        JDyn.dynare(f; output="third")
    end
    @test size(ws.oo_.dr.ghx, 1) > 0                       # corrected: solved with varexo_det at its steady state
    err = try Logging.with_logger(Logging.NullLogger()) do; JDyn.dynare(f; output="third", replicate_dynare_bugs=true); end; nothing catch e; e end
    @test err !== nothing && occursin("out of bound", sprint(showerror, err))
end

@testset "options_.simul.* assigned by the file after a pfwee command (pfwee_marginal_linearization)" begin
    # the command's homotopy_max_completion_share = 0.8 / homotopy_marginal_linearization_fallback were kept (the file's own resets
    # were dropped), so the file's hand simulations extrapolated and its own check failed (max abs diff 1.96 against 1e-3)
    d = mktempdir(); f = joinpath(d, "pfwee_marginal_linearization.mod")
    cp(joinpath(@__DIR__, "data", "pfwee_marginal_linearization.mod"), f)
    ws = Logging.with_logger(Logging.NullLogger()) do
        JDyn.dynare(f)
    end
    @test ws.vars["endo_abs_diff"] < 1e-3                    # Octave: 5.34496e-4
    @test ws.vars["exo_abs_diff"] <= 1e-15
end
