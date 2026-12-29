# method_of_moments (GMM, SMM, IRF matching) against Dynare 7.2 under Octave 8.4: test/ref_mom/*.mod are small cases, one per option that changes
# numbers (pydyn's tests/data/mom); octave.mat holds Octave's oo_.mom. For the cases with order=3 (g3, g3n, s3, s4) Dynare needed one more field in its
# options (options_.verbosity = 0): as shipped it stops there (`mom-order-3-stops`).
using Test; include("common.jl")
using LinearAlgebra, Logging, MAT
const JC = JDyn.JDynCore
const RMO = joinpath(@__DIR__, "ref_mom")
const MOM_REF = matread(joinpath(RMO, "octave.mat"))

"Runs a case; `corrected`: ids of bugs corrected although `replicate`."
function mom_run(text, name="case"; exact=false, replicate=false, corrected=String[], files=String[], logger=NullLogger(), dir=mktempdir(), kw...)
    cp(joinpath(RMO, "shift_irf.m"), joinpath(dir, "shift_irf.m"); force=true)
    write(joinpath(dir, name * ".mod"), text)
    before = JC.octave_exact()
    JC.set_octave_exact!(exact)
    union!(JC.CORRECTED_BUGS, corrected)
    try
        with_logger(logger) do
            JDyn.dynare(joinpath(dir, name * ".mod"); replicate_dynare_bugs=replicate, random=:octave, kw...)
        end
    finally
        JC.set_octave_exact!(before)
        empty!(JC.CORRECTED_BUGS)
    end
end
mom_text(case) = read(joinpath(RMO, case * ".mod"), String)
mom_flat(x, p="", out=Dict{String,Any}()) = (x isa JDyn.MStruct ? foreach(k -> mom_flat(x[k], isempty(p) ? k : "$p.$k", out), keys(x)) : (out[p] = x); out)
mom_vec(x) = x isa Number ? [x] : vec(collect(x))
"(equal to the last bit, largest relative difference) over Octave's fields of a case"
function mom_compare(ws, case; skip=())
    mine = mom_flat(ws.oo_["mom"])
    same, worst = true, 0.0
    for (k, v) in zip(vec(MOM_REF[case]["names"]), vec(MOM_REF[case]["values"]))
        any(startswith(k, s) for s in skip) && continue
        a, b = mom_vec(mine[k]), mom_vec(v)
        length(a) == length(b) || return false, Inf
        isequal(a .+ 0.0, b .+ 0.0) && continue
        same = false
        worst = max(worst, maximum(isequal(x, y) ? 0.0 : abs(x - y) / max(abs(y), 1e-300) for (x, y) in zip(a, b)))
    end
    same, worst
end
const MOM_EXACT = JC.ref_available() && JC.mex_available()             # Octave's LAPACK and Dynare's MEX files are there: to the last bit

@testset "Octave mode: Dynare's numbers" begin
    for case in ("g1", "g2", "g3n", "g4", "g5a", "g6a", "g6b", "g6c", "g6d", "g6e", "g7n", "i1", "i2", "i3", "i4", "i5", "i6", "s1", "s2", "s5")
        same, worst = mom_compare(mom_run(mom_text(case), case; exact=true, replicate=true, corrected=["mom-order-3-stops"]), case)
        @test MOM_EXACT ? same : worst < 1e-6
    end
    # g3: the pruned system's derivatives at order 3 are summed in another order; s3, s4: Dynare's k-order library adds in the order of its threads, two
    # runs in Octave differ as much
    for (case, tol) in (("g3", 1e-10), ("s4", 1e-8), ("s3", 1e-3))
        ws = mom_run(mom_text(case), case; exact=true, replicate=true, corrected=["mom-order-3-stops"])
        @test mom_compare(ws, case; skip=case == "s3" ? ("weighting_info.Sw",) : ())[2] < tol
    end
end

@testset "default mode" begin
    singular = ("weighting_info", "Q", "J_test", "gmm_std_at_mode")          # three observed variables, two shocks: no digits to compare in the inverse
    for (case, tol, skip) in (("g2", 1e-4, ()), ("s5", 1e-5, ()), ("i1", 1e-3, ()), ("g3n", 1e-5, singular), ("g7n", 1e-5, singular),
                              ("i6", 1e-3, ("irf_matching_", "model_moments")))
        ws = mom_run(mom_text(case), case; replicate=true, corrected=["mom-order-3-stops"])
        @test mom_compare(ws, case; skip)[2] < tol
    end
end

@testset "analytic derivatives" begin
    # order 3: Dynare's analytic standard errors are a little wrong (bugs ident-*, whose derivatives they use); the corrected ones agree with the numerical ones
    # (Octave's numbers have the autocovariances of pruned-order3-autocovariances: that bug alone is left in for the comparison)
    std_errors(case; kw...) = mom_flat(mom_run(mom_text(case), case; exact=true, kw...).oo_["mom"])
    a = std_errors("g3"; replicate=true, corrected=setdiff(JC.dynare_bug_ids(), ["pruned-order3-autocovariances"]))
    n = Dict(zip(vec(MOM_REF["g3n"]["names"]), vec(MOM_REF["g3n"]["values"])))
    d = Dict(zip(vec(MOM_REF["g3"]["names"]), vec(MOM_REF["g3"]["values"])))
    ks = filter(startswith("gmm_std_at_mode"), collect(keys(n)))
    @test length(ks) == 5 && all(k -> isapprox(a[k], n[k]; rtol=6e-6), ks)
    c, cn = std_errors("g3"), std_errors("g3n")                             # everything corrected: analytic against numerical derivatives
    @test all(k -> isapprox(c[k], cn[k]; rtol=6e-6), ks) && any(k -> !isapprox(c[k], a[k]; rtol=1e-4), ks)
    @test abs(d["gmm_std_at_mode.shocks_std.eb"] / n["gmm_std_at_mode.shocks_std.eb"] - 1) > 2e-5
    # the gradient of the objective (order 2, penalised, STEADY_STATE()) against central differences, in both modes
    for exact in (false, true)
        ws = mom_run(replace(mom_text("g4"), r"mode_compute\s*=\s*\d+" => "mode_compute=0"), "g4"; exact)
        s = ws.state[:mom_last]
        JC.set_octave_exact!(exact)
        s.problem.compute_derivs = false
        J = JC.mom_residuals_jacobian(s.est, s.problem, s.theta)
        F = similar(J)
        for i in eachindex(s.theta)
            h = 1e-4 * max(abs(s.theta[i]), 1e-2)
            up, lo = copy(s.theta), copy(s.theta)
            up[i] += h; lo[i] -= h
            F[:, i] = (JC.mom_residuals(s.est, s.problem, up) .- JC.mom_residuals(s.est, s.problem, lo)) ./ 2h
        end
        JC.set_octave_exact!(false)
        @test all(i -> maximum(abs, J[:, i] - F[:, i]) < 1e-5 * maximum(abs, F[:, i]), axes(J, 2))
    end
end

@testset "rules kept while only the shocks' parameters move" begin
    s = mom_run(replace(mom_text("g2"), "mode_compute=4, additional_optimizer_steps=[4]" => "mode_compute=0"), "g2").state[:mom_last]
    est, P = s.est, s.problem
    y = copy(s.theta); y[1] *= 1.1                                  # the standard deviation of ez
    empty!(P.rules_kept)
    JC._mom_solution(est, P, s.theta, JC.covariances(est, s.theta)[1])
    a = JC._mom_solution(est, P, y, JC.covariances(est, y)[1])[3]
    @test length(P.rules_kept) == 1                                 # one solution for the two points
    empty!(P.rules_kept)
    b = JC._mom_solution(est, P, y, JC.covariances(est, y)[1])[3]
    @test all(k -> a[k] == b[k], ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2"))
end

@testset "a Julia irf_matching_file, the command from Julia, results and files" begin
    m = mom_run(mom_text("i6"), "i6m")
    shift(irfs, M) = begin
        y = copy(irfs); j = findfirst(==("n"), M.endo_names)
        y[2:end, j, :] = irfs[1:end-1, j, :]; y[1, j, :] .= 0
        y[:, j, :] .*= 100 / M.ys[j] / M.params[findfirst(==("gam"), M.param_names)]
        y
    end
    r = mom_run(mom_text("i6"), "i6"; functions=Dict("shift_irf" => shift))
    @test r.oo_["mom"]["Q"] ≈ m.oo_["mom"]["Q"] rtol = 1e-10
    @test r.oo_["mom"]["model_moments"] ≈ m.oo_["mom"]["model_moments"] rtol = 1e-8
    text = mom_text("i1")
    dir = mktempdir()
    ws = mom_run(text[1:first(findfirst("method_of_moments(", text))-1], "i1"; dir)
    with_logger(() -> JDyn.method_of_moments!(ws; mom_method="irf_matching", mode_compute=4, nograph=true), NullLogger())
    @test mom_compare(ws, "i1")[2] < 1e-3
    t = JDyn.matched_irfs_table(ws)
    @test [x.endogenous for x in t] == [fill("c", 5); fill("n", 3); fill("inv", 2)] && t[5].period == 6 && t[5].data == 0.003
    @test all(x -> x.shock == "ez", t[1:8]) && t[end].shock == "eb"
    @test occursin("COMPARISON OF MATCHED DATA IRFS AND MODEL IRFS", JDyn.mom_report(ws)) && occursin("FREQUENTIST", uppercase(JDyn.mom_report(ws)))
    @test ws.vars["options_mom_"]["mom"]["mom_method"] == "IRF_MATCHING"
    f = matread(joinpath(dir, "i1", "method_of_moments", "i1_mom_results.mat"))
    @test f["oo_"]["mom"]["Q"] == ws.oo_["mom"]["Q"] && f["bayestopt_"]["name"][1] == "stderr ez"
    @test vec(matread(joinpath(dir, "i1", "method_of_moments", "i1_mode.mat"))["xparam1"]) == ws.state[:mom_last].theta
    @test_throws ArgumentError JDyn.method_of_moments!(ws; mom_method="GMM", nonsense=1)
end

@testset "options" begin
    # options_.csminwel.maxiter = 1 before the command counts, the optim option overrides it
    text = mom_text("i1")
    line = replace(text, "method_of_moments(" => "options_.csminwel.maxiter = 1;\nmethod_of_moments(")
    q = [mom_run(t, "a$k").oo_["mom"]["Q"] for (k, t) in enumerate((line, replace(text, "mode_compute=4" => "mode_compute=4, optim=('MaxIter',1)"),
                                                                    replace(line, "mode_compute=4" => "mode_compute=4, optim=('MaxIter',1000)")))]
    @test q[1] == q[2] > q[3]
    msg(f) = try f(); "" catch e; sprint(showerror, e) end
    for (case, old, new, message) in (("g1", "matched_moments;", "matched_moments; k*k;", "it is not a varobs"),
                                      ("g6a", "order=1", "order=1, hp_filter=1600", "only supported for SMM"),
                                      ("g1", "c; n; inv; c*c; c*n; c*inv; n*n; n*inv; inv*inv; c*c(-1); n*n(-1); inv*inv(-1); c*n(-2);", "c; n;", "at least as many moments as parameters"),
                                      ("i1", "mode_compute=4", "mode_compute=13", "not yet supported for IRF matching"),
                                      ("i1", "mode_compute=4", "mode_compute=12", "Global Optimization Toolbox"),
                                      ("i1", "weights 10, 20;", "weights 10, 0;", "inv(W)"),
                                      ("i6", "irf_matching_file=shift_irf", "irf_matching_file=nofile", "Could not find"))
        t = mom_text(case)
        @test occursin(old, t) && occursin(message, msg(() -> mom_run(replace(t, old => new), "bad")))
    end
    # what Dynare stops on for want of a field that it does not hand over
    @test occursin("verbosity", msg(() -> mom_run(mom_text("g3n"), "g3n"; exact=true, replicate=true)))
    @test occursin("dynatol", msg(() -> mom_run(replace(mom_text("g7n"), "nograph" => "analytic_standard_errors, nograph"), "g7"; exact=true, replicate=true)))
end

@testset "figures and TeX" begin
    dir = mktempdir()
    text = replace(mom_text("fl"), "mh_replic=2100, raftery_lewis_diagnostics" => "mh_replic=200, nodiagnostic")
    ws = mom_run(text, "fl"; dir, exact=true, replicate=true, plots=true, plots_backend=:svg)
    lines(p) = [replace(x, r"^% *\d\d-\w{3}-\d{4} [\d:]+" => "%") for x in readlines(p)]
    @test lines(joinpath(dir, "fl", "latex", "fl_irf_matching_plot.tex")) == lines(joinpath(RMO, "tex", "fl_irf_matching_plot.tex"))
    @test isfile(joinpath(dir, "fl", "latex", "fl_comparison_moments_IRF_MATCHING.tex"))
    files = readdir(joinpath(dir, "fl", "graphs"))
    @test all(f -> any(startswith(f), files), ("fl_matched_irf_ez1", "fl_matched_irf_eb1", "fl_CheckPlots", "fl_Priors", "fl_PriorsAndPosteriors", "fl_check_plot_data.mat"))
    @test haskey(ws.oo_["mom"], "prior_density") && !isempty(ws.oo_["mom"]["posterior_mean"]["parameters"]["rho"])
end

@testset "importdata, mom.* from MATLAB lines" begin
    dir = mktempdir()
    write(joinpath(dir, "d.csv"), "a,b\n1,2\n3,4.5\n")
    text = mom_text("i1")
    i = first(findfirst("method_of_moments(", text))
    ws = mom_run(text[1:i-1] * "D = importdata('d.csv');\n[dd, WW, ii, TT] = mom.matched_irfs_blocks(M_.matched_irfs, {}, options_.varobs_id, length(options_.varobs), M_.exo_nbr, M_.endo_names, M_.exo_names);\n" *
                 text[i:end], "l"; dir)
    @test ws.vars["D"]["data"] == [1 2; 3 4.5] && vec(ws.vars["D"]["colheaders"].items) == ["a", "b"]
    @test vec(ws.vars["dd"]) == vec(ws.oo_["mom"]["data_moments"]) && ws.vars["TT"] == 6
    @test ws.vars["WW"] == ws.oo_["mom"]["weighting_info"]["W"]
end
