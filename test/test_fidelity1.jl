# fidelity1 (docs/FIDELITY1_PROGRESS.md): Octave mode (JDyn.set_octave_exact!(true); src/reflapack.jl, src/octave_mode.jl) replays
# Dynare 7.2 under Octave 8.4 call for call; and the Octave semantics fixed in both modes.
include("common.jl")
using Random

const FIDD = joinpath(@__DIR__, "fidelity")
const OPTD1 = joinpath(@__DIR__, "optim")

function fid_est_load(mod, data, mc)
    d = mktempdir()
    for f in (mod * ".mod", "fs2000.common.inc"); isfile(joinpath(OPTD1, f)) && cp(joinpath(OPTD1, f), joinpath(d, f)); end
    cp(data, joinpath(d, basename(data)))
    with_logger(NullLogger()) do
        JDyn.load(joinpath(d, mod * ".mod"); extra_args=["-DMC=$mc"])
    end
end

@testset "reference BLAS/LAPACK and Octave's operators" begin
    @test JDyn.ref_available()
    A = [sin(1.3i + 0.7j) for i in 1:23, j in 1:9]
    seq = [sum(A[l, i] * A[l, j] for l in 1:23) for i in 1:9, j in 1:9]       # dsyrk 'U','T': sequential sums
    @test JDyn.omtimes(A, A; ta=true, same=true) == seq
    r = matread(joinpath(FIDD, "octave_ops.mat"))
    h = vec(r["h1"])
    # Octave's hh_mat\A for newrat's (symmetric, rcond 5e-23) outer-product Hessian of algoH1: the LU solution (fsolve's Cholesky
    # branch falls back to LU when rcond + 1 == 1)
    @test JDyn.omldivide(r["hh_mat"], Matrix(Diagonal(2 .* h))) == r["X"]
    @test (2 .* h) .* JDyn.omldivide(r["hh_mat"], Matrix(Diagonal(2 .* h))) == r["ihh"]
    # Octave 8's linspace (symmetric construction)
    for k in 1:5
        a = 10.0^(k - 3) * (-1)^k * pi
        @test JDyn._olinspace(a / 2, a * 3 / 2, 7) == vec(r["L"][k, :])
    end
end

@testset "Weibull prior hyper-parameters by Octave's fminbnd and fzero (est_opt_nk's sig)" begin
    # Octave 8.4 / Dynare 7.2 bayestopt_.p6, p7 for weibull_pdf with mean 1.5, std 0.5
    @test JDyn.weibull_specification(1.5, JDyn._opow2(0.5), 0.0) == (3.303524836756299, 1.67212247206969)
end

@testset "Octave mode: fminunc replays Dynare's runs call for call (test/optim/exact_fs3.mat, exact_nk3.mat)" begin
    prev = JDyn.set_octave_exact!(true)
    try
        for (name, mod, data) in (("fs3", "fs_opt", joinpath(@__DIR__, "ref_parity5", "fsdat_simul.m")), ("nk3", "est_opt_nk", joinpath(REF, "est_nk_data.m")))
            ref = matread(joinpath(OPTD1, "exact_$name.mat"))
            est = JDyn.Estimation(fid_est_load(mod, data, 3))
            calls = Vector{Vector{Float64}}(); fs = Float64[]
            fc(th) = (push!(calls, copy(th)); f = JDyn._dsge_likelihood(est, th)[1]; push!(fs, f); f)
            x, f, info, out = JDyn.fminunc_octave(fc, est.x0; tolf=1e-8, tolx=1e-6, maxfev=100000)
            R = ref["x"]; F = vec(ref["f"])
            println("  $name (Octave mode): $(length(calls)) calls (Octave $(size(R, 1))), exitflag $info (Octave $(Int(ref["exitflag"])))")
            @test length(calls) == size(R, 1)
            @test all(i -> calls[i] == R[i, :] && fs[i] == F[i], 1:size(R, 1))
            @test info == Int(ref["exitflag"])
            @test x == vec(ref["mode"])
        end
    finally
        JDyn.set_octave_exact!(prev)
    end
end

@testset "Octave mode: fs2000_ML's newrat ends at Dynare's mode to the last bit" begin
    prev = JDyn.set_octave_exact!(true)
    try
        d = mktempdir()
        for f in ("fs2000_ML.mod", "fsdat_simul_logged.m"); cp(joinpath(FIDD, f), joinpath(d, f)); end
        ws = with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "fs2000_ML.mod"); display=false); end
        o = ws.oo_.posterior.optimization
        # Dynare 7.2 under Octave 8.4 (the acceptance reference store): 8 iterations, 1396 calls
        @test o["log_density"] == 1203.837021899198
        @test o["optimization_info"]["funcCount"] == 1396 && o["optimization_info"]["iterations"] == 8
        @test vec(o["mode"]) == [0.03988234921413111, 0.005088748446260447, 0.7260919213178331, 0.003054244047118788, 1.012666227395334,
                                 0.7299350623548414, 0.9999990887921287, 0.03402321268592586]
    finally
        JDyn.set_octave_exact!(prev)
    end
end

@testset "univariate filter: dsge_likelihood's contributions are the (period x observable) terms; Fi < 0 skipped in the steady phase" begin
    T = [0.9 0.1; 0.0 0.5]; QQ = [0.2 0.05; 0.05 0.1]; Z = [1.0 0.0; 0.0 1.0]
    Y = [0.1 -0.2 0.3 0.05 0.0; 0.2 0.1 -0.1 0.0 0.3]
    P = JDyn.lyapunov_symm(T, QQ)[1]
    LIK, likt, likm = JDyn.univariate_kalman_filter(Y, zeros(2), P, T, QQ, zeros(2), Z)
    @test size(likm) == (5, 2) && likt ≈ vec(sum(likm; dims=2)) && LIK ≈ sum(likm)
end
