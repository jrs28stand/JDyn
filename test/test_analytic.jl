# analytic_derivation (docs/ANALYTIC_PROGRESS.md): Dynare 7.2's analytic score and analytic Hessian (src/analytic_derivation.jl)
# against Dynare 7.2 under Octave 8.4.
#
# test/data/analytic/octave_reference.mat is pydyn's tests/data/ad/octave_reference.npz (converted): for each case five parameter
# vectors visited by Dynare's csminwel run with analytic_derivation (X, minus the log posterior kernel F and dsge_likelihood's
# analytic gradient G) and the analytic Hessian analytic_Hessian='full' (H) Dynare computes at the end point Hx. The cases are
# fs2000 without and with measurement errors, estimated standard deviations and correlations of the errors and of the shocks,
# the multivariate and the univariate (augmented state for correlated errors) filters, and lik_init=2 with presample.
include("common.jl")

const AD_DATA = joinpath(@__DIR__, "data", "analytic")
const AD_REF = MAT.matread(joinpath(AD_DATA, "octave_reference.mat"))
const J = JDyn.JDynCore

function ad_est(mod; bugs=false, opts...)
    d = mktempdir()
    for f in readdir(AD_DATA)
        (endswith(f, ".mod") || endswith(f, ".m")) && cp(joinpath(AD_DATA, f), joinpath(d, f))
    end
    m = with_logger(NullLogger()) do; JDyn.load(joinpath(d, "$mod.mod")); end
    bugs && (m.matlab_options["replicate_dynare_bugs"] = true)
    with_logger(NullLogger()) do; J.Estimation(m; analytic_derivation=true, opts...); end
end

const AD_CASES = [  # key, mod, options, replicate Dynare's mistakes
    ("fs2000", "ad_fs2000", (;), false),
    ("harvey", "ad_me_fixed", (lik_init=2, presample=2), false),
    ("me_diag", "ad_me_diag", (kalman_algo=1,), false),
    ("me", "ad_me", (kalman_algo=1,), false),
    ("me_uni", "ad_me", (kalman_algo=2,), true),             # an estimated correlation of the errors equal to 0 (ad-univariate-correlation)
    ("me_cal", "ad_me_cal", (kalman_algo=1,), true),         # calibrated covariance of the errors (ad-measurement-error-score)
    ("me_diag_uni", "ad_me_cal", (kalman_algo=2,), true),
]
ad_rows(A) = [A[i, :] for i in axes(A, 1)]

@testset "analytic score and Hessian: Dynare's to the last bit in Octave mode" begin
    if !J.ref_available()
        @test_skip "Octave mode needs the reference BLAS/LAPACK"
    else
        prev = J.set_octave_exact!(true)
        try
            for (key, mod, opts, bugs) in AD_CASES
                est = ad_est(mod; bugs=bugs, opts...)
                for (x, f, g) in zip(ad_rows(AD_REF[key*"_X"]), vec(AD_REF[key*"_F"]), ad_rows(AD_REF[key*"_G"]))
                    fval, code, _, grad, _ = J.objective_score(est, x)
                    @test code == 0
                    @test fval == f
                    @test grad == g
                end
                H = J.analytic_hessian_full(est, vec(AD_REF[key*"_Hx"]))
                @test H == AD_REF[key*"_H"]
            end
        finally
            J.set_octave_exact!(prev)
        end
    end
end

@testset "analytic score and Hessian: default mode, against Dynare and against differences" begin
    prev = J.set_octave_exact!(false)
    try
        for (key, mod, opts, bugs) in AD_CASES
            est = ad_est(mod; bugs=bugs, opts...)
            for (x, f, g) in zip(ad_rows(AD_REF[key*"_X"]), vec(AD_REF[key*"_F"]), ad_rows(AD_REF[key*"_G"]))
                fval, code, _, grad, _ = J.objective_score(est, x)
                @test code == 0
                @test isapprox(fval, f; rtol=1e-11)
                @test maximum(abs.(grad - g)) <= 1e-9 * max(1.0, maximum(abs.(g))) + 1e-7
            end
            HO = AD_REF[key*"_H"]
            H = J.analytic_hessian_full(est, vec(AD_REF[key*"_Hx"]))
            @test maximum(abs.(H - HO)) <= 1e-8 * maximum(abs.(HO))
        end
        # the score is the gradient of the objective (corrected Dynare: presample periods left out in the steady-state filter too)
        est = ad_est("ad_me_fixed"; lik_init=2, presample=2)
        x = vec(AD_REF["harvey_Hx"])
        f(z) = J._dsge_likelihood(est, z)[1]
        g = J.objective_score(est, x)[4]
        for i in (1, 5, 9)
            h = 1e-6 * max(abs(x[i]), 1e-2)
            e = zeros(length(x)); e[i] = h
            @test isapprox((f(x + e) - f(x - e)) / (2h), g[i]; rtol=1e-5, atol=1e-3)
        end
        # and the analytic Hessian the derivative of the score
        H = J.analytic_hessian_full(est, x)
        for i in (1, 9)
            h = 1e-5 * max(abs(x[i]), 1e-2)
            e = zeros(length(x)); e[i] = h
            col = (J.objective_score(est, x + e)[4] - J.objective_score(est, x - e)[4]) / (2h)
            @test maximum(abs.(col - H[:, i])) <= 1e-4 * maximum(abs.(H[:, i]))
        end
    finally
        J.set_octave_exact!(prev)
    end
end

@testset "analytic_derivation: params-derivs files, qz, priors" begin
    # Octave 8's qz: Q*A*Z = AA, Q*B*Z = BB (orthogonal Q, Z; BB upper triangular)
    if J.ref_available()
        A = [1.0 2 0.5; 0.3 -1 2; 0.7 0.1 0.4]; B = [2.0 0.1 0.3; 0 1.5 0.2; 0.4 0 1.1]
        AA, BB, Q, Z = J.qz_octave8(A, B)
        @test Q * A * Z ≈ AA
        @test Q * B * Z ≈ BB
        @test all(abs(BB[i, j]) < 1e-14 for i in 1:3 for j in 1:i-1)
    end
    # priordens derivatives: two inverse-gamma-1 priors make x.^3 Octave's x.*x.*x; one makes it the C library's pow
    p2 = J.Prior([4, 4], [0.03, 0.02], [Inf, Inf])
    x = [0.0123456789, 0.0234567891]
    d1, _ = J._ad_dlogprior(p2, x)
    @test d1[1] == -(p2.p7[1] + 1) / x[1] + p2.p6[1] / (x[1] * x[1] * x[1])
    p1 = J.Prior([4], [0.03], [Inf])
    d1s, _ = J._ad_dlogprior(p1, x[1:1])
    @test d1s[1] == -(p1.p7[1] + 1) / x[1] + p1.p6[1] / J._gpow(x[1], 3.0)
    # the derivatives against differences of logpdf, all shapes
    pr = J.Prior([1, 2, 3, 4, 5, 6, 8], [0.4, 0.5, 0.1, 0.03, 0.5, 0.03, 0.6], [0.1, 0.2, 0.2, 0.01, 0.2, 0.01, 0.2])
    xs = [0.35, 0.45, 0.3, 0.025, 0.55, 0.028, 0.7]
    d1, d2 = J._ad_dlogprior(pr, xs; second=true)
    for i in eachindex(xs)
        i == 5 && (@test d1[i] == 0 && d2[i] == 0; continue)
        h = 1e-6 * xs[i]
        e = zeros(length(xs)); e[i] = h
        lp(z) = J.logpdf_each(pr, z)[i]
        @test isapprox((lp(xs + e) - lp(xs - e)) / (2h), d1[i]; rtol=1e-6)
        @test isapprox((lp(xs + e) - 2lp(xs) + lp(xs - e)) / h^2, d2[i]; rtol=1e-3)
    end
    # Dynare's refusals
    est = ad_est("ad_fs2000")
    est.options["lik_init"] = 3
    @test_throws J.EstimationError J._ad_check_options(est)
end

@testset "analytic_derivation: the Dynare bugs (corrected by default, reproduced with replicate_dynare_bugs)" begin
    prev = J.set_octave_exact!(false)
    try
        # ad-univariate-correlation: an estimated correlation of the errors at exactly 0 keeps its score in the univariate filter
        x = vec(AD_REF["me_uni_X"][1, :])
        e1 = ad_est("ad_me"; bugs=true, kalman_algo=2)
        e0 = ad_est("ad_me"; bugs=false, kalman_algo=2)
        k = findfirst(==("corr gp_obs, gy_obs"), e0.names)
        if k !== nothing && x[k] == 0
            g1 = J.objective_score(e1, x)[4]; g0 = J.objective_score(e0, x)[4]
            @test g1[k] == 0
            @test g0[k] != 0
            f(z) = J._dsge_likelihood(e0, z)[1]
            h = 1e-6; ee = zeros(length(x)); ee[k] = h
            @test isapprox((f(x + ee) - f(x - ee)) / (2h), g0[k]; rtol=1e-4, atol=1e-4)
        end
        # ad-measurement-error-score: with calibrated covariances of the errors the corrected score is the gradient
        x = vec(AD_REF["me_cal_X"][1, :])
        e0 = ad_est("ad_me_cal"; kalman_algo=1)
        g0 = J.objective_score(e0, x)[4]
        f0(z) = J._dsge_likelihood(e0, z)[1]
        for i in 3:4
            h = 1e-6 * abs(x[i]); ee = zeros(length(x)); ee[i] = h
            @test isapprox((f0(x + ee) - f0(x - ee)) / (2h), g0[i]; rtol=1e-5)
        end
        g1 = J.objective_score(ad_est("ad_me_cal"; bugs=true, kalman_algo=1), x)[4]
        @test g1[3] != g0[3]
    finally
        J.set_octave_exact!(prev)
    end
end
