# identification(order=2) and (order=3): Jacobians and ranks against Dynare 7.2 under Octave 8.4 (An and Schorfheide model of Dynare's
# identification/as2007/as2007_order_1_2_3.mod; references of pydyn's tests/data/identification_order), the corrected branches against numerical
# derivatives (analytic_derivation_mode=-1, which is right in Dynare too), and the derivatives of the solution against the true ones of Dynare's
# analytic_derivatives/BrockMirman_PertParamsDerivs.mod.
using Test; include("common.jl")
using LinearAlgebra, Logging, MAT, SparseArrays
const JC = JDyn.JDynCore
const RIO = joinpath(@__DIR__, "ref_identification_order")

ido_dense(x) = Matrix{Float64}(x isa Number ? fill(Float64(x), 1, 1) : x)
"The Jacobians and ranks that an identification run saved; the long ones as two rows of weighted sums."
function ido_run(case; text=nothing, exact=false, replicate=false, kw...)
    d = mktempdir()
    write(joinpath(d, case * ".mod"), text === nothing ? read(joinpath(RIO, case * ".mod"), String) : text)
    before = JC.octave_exact()
    JC.set_octave_exact!(exact)
    try
        with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, case * ".mod"); plots=false, replicate_dynare_bugs=replicate, kw...)
        end
    finally
        JC.set_octave_exact!(before)
    end
    f = matread(joinpath(d, case, "identification", case * "_identif.mat"))
    M, S, R, Y, N = (f[k] for k in ("ide_moments_point", "ide_spectrum_point", "ide_reducedform_point", "ide_dynamic_point", "ide_minimal_point"))
    out = Dict{String,Matrix{Float64}}("dMOMENTS" => ido_dense(M["dMOMENTS"]), "dSPECTRUM_NO_MEAN" => ido_dense(S["dSPECTRUM_NO_MEAN"]),
        "ranks" => reshape([Float64(q["rank"]) for q in (M, S, R, Y, N)], 1, :))
    for (n, x) in (("dREDUCEDFORM", R["dREDUCEDFORM"]), ("dDYNAMIC", Y["dDYNAMIC"]), ("dMINIMAL", N["dMINIMAL"]))
        x = ido_dense(x)
        out[n] = vcat(cos.(1:size(x, 1))' * x, sum(abs2, x; dims=1))
    end
    out
end
const IDO_JAC = ("dMOMENTS", "dSPECTRUM_NO_MEAN", "dREDUCEDFORM", "dDYNAMIC")
ido_gap(a, b) = maximum(maximum(abs, a .- b; dims=1) ./ max.(maximum(abs, b; dims=1), 1e-6 * maximum(abs, b)))

@testset "identification at orders 2 and 3" begin
    ref = matread(joinpath(RIO, "octave.mat"))
    @testset "$case, octave_exact=$exact" for case in ("id3", "id2k0", "id2m2", "id3ac"), exact in (true, false)
        r = ido_run(case; exact=exact, replicate=true)
        for (k, v) in r
            a = ido_dense(ref["$(case)_$k"])
            if k == "ranks"
                @test vec(v) == vec(a)
                continue
            end
            @test size(v) == size(a)
            size(v) == size(a) && @test maximum(maximum(abs, v .- a; dims=1) ./ max.(maximum(abs, a; dims=1), 1e-300)) < 2e-6
        end
    end
    text = read(joinpath(RIO, "id3.mod"), String)
    num = ido_run("id3"; text=replace(text, "grid_nbr=10" => "grid_nbr=10, analytic_derivation_mode=-1"))
    good = ido_run("id3")
    dynare_ = ido_run("id3"; replicate=true)
    # each bug makes its own Jacobians wrong; corrected, all of them agree with the numerical ones
    @testset "corrected: $k" for k in IDO_JAC
        @test ido_gap(good[k], num[k]) < 1e-5
        @test ido_gap(dynare_[k], num[k]) > 1e-4
    end
end

@testset "one bug alone" begin
    # the pieces that take the bug as an argument, at the model's calibration: only the named quantity moves
    d = mktempdir(); write(joinpath(d, "id3.mod"), read(joinpath(RIO, "id3.mod"), String))
    m = with_logger(() -> JC.load(joinpath(d, "id3.mod")), NullLogger())
    c = with_logger(() -> JC._id_context(m, Dict{String,Any}("order" => 3, "grid_nbr" => 10, "parameter_set" => "calibration")), NullLogger())
    theta, _ = JC._id_point(c)
    pvec, Sigma = JC._id_params_sigma(c, theta)
    ys, pp = JC.steady_state(m; params=pvec)
    dr = JC._id_higher_rules(c, ys, pp, Sigma)
    der(rep) = JC.solution_derivatives(m, dr, Sigma, ys, pp, c.indpmodel, c.indpstderr, c.indpcorr; order=3, replicate=rep)
    a, b = with_logger(() -> (der(false), der(true)), NullLogger())
    @test [k for k in (:dghxxx, :dghxxu, :dghxuu, :dghuuu, :dghxss, :dghuss, :dghs2) if a[k] != b[k]] == [:dghuss]
end

@testset "the derivatives of the spectrum below each other (rank of the spectrum criterion)" begin
    d = mktempdir(); write(joinpath(d, "id3.mod"), read(joinpath(RIO, "id3.mod"), String))
    m = with_logger(() -> JC.load(joinpath(d, "id3.mod")), NullLogger())
    for order in (2, 3)
        c = with_logger(() -> JC._id_context(m, Dict{String,Any}("order" => order, "grid_nbr" => 10, "parameter_set" => "calibration")), NullLogger())
        J = with_logger(NullLogger()) do
            sol = JC._id_solve(c, JC._id_point(c)[1]); q = sol[:derivs]
            JC._id_get_jacobians(m, q[:ghx], q[:ghu], sol[:ys], sol[:pp], sol[:Sigma], q, c.indvobs, c.nstatic, c.nspred, c.nsc, c.opts; fd=JC._id_fd_for(c, sol))
        end
        K, rows = J[:SPECTRUM_STACK]
        n = length(m.varobs)
        @test rows == 2 * n^2 * 6 + n
        @test K' * K ≈ J[:dSPECTRUM] rtol = 1e-10
    end
end

@testset "derivatives of the solution against the true ones" begin
    d = mktempdir()
    src = joinpath(get(ENV, "JDYN_DYNARE_SRC", "/root/ref/dynare-7.2"), "tests", "analytic_derivatives")
    if isdir(src)
        s = read(joinpath(src, "BrockMirman_PertParamsDerivs.mod"), String)
        s = s[1:first(findfirst("%save calibration parameters", s))-1] * "\nstoch_simul(order=3,nograph,irf=0,periods=0);\nidentification(order=3,nograph,no_identification_strength);\n"
        write(joinpath(d, "bm.mod"), s)
        m = with_logger(() -> JC.load(joinpath(d, "bm.mod")), NullLogger())
        true_ = matread(joinpath(src, "nBrockMirmanSYM.mat"))["nSYMcalib"]
        S, p = copy(m.Sigma_e), copy(m.params)
        est = [m.ip[q] for q in split("rhoA betta alph sigA sigX Xss dumepsX dumK dumepsA dumA")]
        rules(p, S) = (r = JC.steady_state(m; params=p); JC.solve_decision_rule(m, 3; ys=r[1], params=r[2], pruning=false, loglinear=false, Sigma_e=S))
        dr = rules(p, S)
        for (mode, tol) in ((0, 1e-12), (-1, 1e-6), (-2, 1e-6))
            D = with_logger(() -> JC.solution_derivatives(m, dr, S, dr["ys"], p, est, [1, 2, 3], [(1, 2)]; order=3, mode=mode, rules=rules), NullLogger())
            for k in ("dYss", "dSigma_e", "dghx", "dghu", "dghxx", "dghxu", "dghuu", "dghs2", "dghxxx", "dghxxu", "dghxuu", "dghuuu", "dghxss", "dghuss", "dOm")
                a = Array{Float64}(true_[k])
                @test maximum(abs, vec(a) .- vec(D[Symbol(k)])) <= tol * max(1.0, maximum(abs, a))
            end
        end
    end
end

@testset "MATLAB lines: Dynare's own checks of get_perturbation_params_derivs" begin
    src = joinpath(get(ENV, "JDYN_DYNARE_SRC", "/root/ref/dynare-7.2"), "tests", "analytic_derivatives")
    # each file compares the derivatives of all orders, in the four modes, with the true ones and stops where they are off
    if isdir(src)
        for f in ("BrockMirman_PertParamsDerivs", "burnside_3_order_PertParamsDerivs")
            d = mktempdir()
            write(joinpath(d, f * ".mod"), read(joinpath(src, f * ".mod"), String))
            write(joinpath(d, "nBrockMirmanSYM.mat"), read(joinpath(src, "nBrockMirmanSYM.mat")))
            ws = with_logger(() -> redirect_stdout(() -> JDyn.dynare(joinpath(d, f * ".mod"); replicate_dynare_bugs=true), devnull), NullLogger())
            @test haskey(ws.oo_.dr, "ghxxx") && isempty(ws.model.matlab_skipped)
        end
    end
end

@testset "figures" begin
    d = mktempdir()
    s = replace(read(joinpath(RIO, "id2k0.mod"), String), r"identification\([^;]*\);" => "options_.TeX=1;\nidentification(order=2,parameter_set=calibration,grid_nbr=10,advanced=1);")
    write(joinpath(d, "a.mod"), s)
    ws = with_logger(() -> JDyn.dynare(joinpath(d, "a.mod"); plots=true), NullLogger())
    fs = sort(basename.(ws.state[:figure_files]))
    @test fs == ["a_$x.svg" for x in ("ident_collinearity_calibration_1", "ident_collinearity_calibration_2", "ident_pattern_calibration_1", "ident_pattern_calibration_2",
                                      "ident_strength_calibration", "sensitivity_calibration")]
    @test all(f -> occursin(joinpath("a", "identification"), f), ws.state[:figure_files])
    write(joinpath(d, "a.mod"), replace(s, "advanced=1" => "advanced=1,nograph"))
    ws = with_logger(() -> JDyn.dynare(joinpath(d, "a.mod"); plots=true), NullLogger())
    @test isempty(get(ws.state, :figure_files, String[]))
end
