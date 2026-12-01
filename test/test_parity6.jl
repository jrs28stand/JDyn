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

@testset "skew in estimated_params is refused, not read as stderr" begin
    d = mktempdir()
    txt = read(joinpath(@__DIR__, "optim", "est_opt_nk.mod"), String)
    write(joinpath(d, "est_opt_nk.mod"), replace(txt, "stderr ea, inv_gamma_pdf, 0.5, 2;" => "stderr ea, inv_gamma_pdf, 0.5, 2;\nskew eu, normal_pdf, 0, 0.5;"))
    cp(joinpath(@__DIR__, "optim", "fs2000.common.inc"), joinpath(d, "fs2000.common.inc"))
    cp(joinpath(REF, "est_nk_data.m"), joinpath(d, "est_nk_data.m"))
    m = with_logger(NullLogger()) do; JDyn.load(joinpath(d, "est_opt_nk.mod"); extra_args=["-DMC=4"]); end
    err = try; JDyn.Estimation(m); nothing; catch e; e; end
    @test err isa JDyn.EstimationError && occursin("skew", err.msg)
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
    # the diffuse filter does not take the prescribed state (Dynare 7.2 applies T twice there): refused
    est = JDyn.Estimation(p6_load("fis.mod"; defs=["-DFIS"], extra_files=files))
    est.options["lik_init"] = 3
    @test_throws JDyn.EstimationError JDyn._dsge_likelihood(est, est.x0)
end
