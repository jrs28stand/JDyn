# parity6: bugs pydyn had that JDyn may share (docs/PARITY6_PROGRESS.md), each against Dynare 7.2 under Octave 8.4 or Dynare's semantics.
include("common.jl")

const P6D = joinpath(@__DIR__, "ref_parity6")

function p6_load(modfile; defs=String[], extra_files=String[])
    d = mktempdir()
    cp(joinpath(P6D, modfile), joinpath(d, modfile))
    for f in extra_files; cp(f, joinpath(d, basename(f))); end
    with_logger(NullLogger()) do
        JDyn.load(joinpath(d, modfile); extra_args=defs)
    end
end

@testset "skew in estimated_params is not read as stderr, and needs kalman_algo=5" begin
    d = mktempdir()
    txt = read(joinpath(@__DIR__, "optim", "est_opt_nk.mod"), String)
    write(joinpath(d, "est_opt_nk.mod"), replace(txt, "stderr ea, inv_gamma_pdf, 0.5, 2;" => "stderr ea, inv_gamma_pdf, 0.5, 2;\nskew eu, normal_pdf, 0, 0.5;"))
    cp(joinpath(@__DIR__, "optim", "fs2000.common.inc"), joinpath(d, "fs2000.common.inc"))
    cp(joinpath(REF, "est_nk_data.m"), joinpath(d, "est_nk_data.m"))
    m = with_logger(NullLogger()) do; JDyn.load(joinpath(d, "est_opt_nk.mod"); extra_args=["-DMC=4"]); end
    err = try; JDyn.Estimation(m); nothing; catch e; e; end
    @test err isa JDyn.EstimationError && occursin("Skewness parameters have been declared", err.msg)
end

@testset "filter_initial_state enters the likelihood (set_Kalman_starting_values.m): Dynare's log posterior at the initial values" begin
    files = [joinpath(@__DIR__, "optim", "fs2000.common.inc"), joinpath(@__DIR__, "ref_parity5", "fsdat_simul.m")]
    # Octave 8.4 / Dynare 7.2 (test/ref_parity6/README.md); printed to four decimals
    refs = [("FIS", ["-DFIS"], 1, 396.4723), ("none", String[], 1, 987.5396), ("FIS", ["-DFIS"], 2, 955.2318), ("none", String[], 2, 971.1550)]
    for (nm, defs, li, lref) in refs
        est = JDyn.Estimation(p6_load("fis.mod"; defs=defs, extra_files=files))
        est.options["lik_init"] = li
        lp = -JDyn._dsge_likelihood(est, est.x0)[1]
        @test abs(lp - lref) < 6e-5
    end
    # the diffuse filter takes it too (numbers: test_dynare_review.jl)
    est = JDyn.Estimation(p6_load("fis.mod"; defs=["-DFIS"], extra_files=files))
    est.options["lik_init"] = 3
    @test isfinite(JDyn._dsge_likelihood(est, est.x0)[1])
end

@testset "interpreter: c{:} arguments, cov, fataltest, fopen/fprintf/fclose" begin
    g = JDyn.mrun("c = {1,2,3}; r = max(c{1:2}); d2 = {[1 2],[3 4]}; h = horzcat(d2{:}); s = [c{:}];")
    @test g["r"] == 2.0
    @test vec(g["s"]) == [1.0, 2.0, 3.0]
    @test vec(g["h"]) == [1.0, 2.0, 3.0, 4.0]
    g = JDyn.mrun("r = cov([1 2 3 4], [2 4 5 9]);")
    @test g["r"] ≈ [5/3 11/3; 11/3 26/3]
    g = JDyn.mrun("r = cov([1 2; 2 5; 3 7; 4 11]);")
    @test g["r"][2, 2] ≈ 14.25
    g = JDyn.mrun("r = 1; try; fataltest([1 2],[1 2.1],7); catch; r = 2; end; fataltest([1 2],[1 2],7);")
    @test g["r"] == 2.0
    d = mktempdir()
    old = pwd(); cd(d)
    try
        JDyn.ALLOW_RANDOM[] = true
        g = JDyn.mrun("fid = fopen('o.txt','w'); fprintf(fid, 'a%d\\n', 5); st = fclose(fid);")
        @test g["fid"] == 3.0 && g["st"] == 0.0
        @test read("o.txt", String) == "a5\n"
        JDyn.ALLOW_RANDOM[] = false
        @test_throws JDyn.Unsupported JDyn.mrun("fid = fopen('p.txt','w');")
        @test !isfile("p.txt")
    finally
        JDyn.ALLOW_RANDOM[] = false
        cd(old)
    end
end

@testset "marginal_density_mhm with fewer kept draws than parameters is +Inf (Octave 8.4, marginal_density.m)" begin
    # 2 kept draws of 3 parameters: SIGMA is singular; Octave's inv gives Inf, no draw passes the critical value,
    # marginal = lpost_mode - log(0) = +Inf for every p, and Dynare's ModifiedHarmonicMean is +Inf (checked by the Python port)
    draws = reshape([0.1 0.2 0.3; 0.15 0.25 0.31], 1, 2, 3)
    mc = JDyn.MCMCResult(draws, [1.0 1.2], [1.0], ["a", "b", "c"], zeros(1, 3), 0.0, trues(1, 2))
    @test JDyn.marginal_density_mhm(mc) == Inf
end
