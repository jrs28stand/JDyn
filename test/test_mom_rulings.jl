# The believed Dynare 7.2 bugs of method_of_moments (`mom-*` of dynare_bugs.jl): both settings, the corrected one against an independent value
# (after pydyn's tests/test_rulings_mom.py).
using Test; include("common.jl")
using LinearAlgebra, Logging
const JC = JDyn.JDynCore

const MR_BASE = """var y x; varexo e u; parameters rho a; rho=0.8; a=0.5;
model; y=rho*y(-1)+e; x=a*y+0.3*x(-1)+u; end;
steady_state_model; y=0; x=0; end;
shocks; var e; stderr 0.1; var u; stderr 0.05; end;
varobs y x;
stoch_simul(order=1,periods=300,irf=0,nomoments,noprint);
send_endogenous_variables_to_workspace;
save('dat.mat', options_.varobs{:});
matched_moments; y*y; x*x; y*x; y*y(-1); x*x(-1); end;
"""
const MR_EST = "estimated_params; rho,0.7,0,0.99; a,0.4,0,2; end;\n"
const MR_IRFS = "matched_irfs; var y; varexo e; periods 1 2 3; values 0.1 0.07 0.05; end;\n"
# nonlinear, so that IRF matching at order 2 draws shocks
const MR_RBC = """var c k z; varexo e; parameters rho a be de; rho=0.8; a=0.36; be=0.98; de=0.1;
model; 1/c=be/c(+1)*(a*exp(z(+1))*k^(a-1)+1-de); c+k=exp(z)*k(-1)^a+(1-de)*k(-1); z=rho*z(-1)+e; end;
steady_state_model; z=0; k=((1/be-1+de)/a)^(1/(a-1)); c=k^a-de*k; end;
shocks; var e; stderr 0.05; end;
varobs c;
estimated_params; rho,0.7,0,0.99; a,0.35,0.1,0.6; end;
matched_irfs; var c; varexo e; periods 1 2 3; values 0.02 0.022 0.023; weights 1e6, 1e6, 1e6; end;
"""

"The workspace, the ids of the bugs reached and every message."
function mr_run(text; name="case", replicate=false, exact=false, dir=mktempdir(), kw...)
    write(joinpath(dir, name * ".mod"), text)
    lg = Test.TestLogger()
    before = JC.octave_exact()
    JC.set_octave_exact!(exact)
    ws = try
        with_logger(() -> JDyn.dynare(joinpath(dir, name * ".mod"); replicate_dynare_bugs=replicate, kw...), lg)
    finally
        JC.set_octave_exact!(before)
    end
    (ws=ws, mom=get(ws.oo_, "mom", nothing), bugs=Set(String(r.kwargs[:dynare_bug]) for r in lg.logs if haskey(r.kwargs, :dynare_bug)), said=join((r.message for r in lg.logs), "\n"), dir=dir)
end
"(corrected, as Dynare); both runs warn"
function mr_both(text, bug; kw...)
    a, b = mr_run(text; kw...), mr_run(text; replicate=true, kw...)
    @test bug in a.bugs && bug in b.bugs
    a, b
end
mr_fails(f) = try f(); "" catch e; sprint(showerror, e) end

@testset "mom-j-test-includes-penalty" begin
    a, b = mr_both(MR_BASE * "estimated_params; rho,0.7,0,0.99,normal_pdf,0.2,0.2; a,0.4,0,2,normal_pdf,0.5,0.1; end;\n" *
                   "method_of_moments(mom_method=GMM, datafile='dat.mat', order=1, penalized_estimator, mode_compute=0, weighting_matrix=['identity_matrix'], nograph);\n",
                   "mom-j-test-includes-penalty")
    # the Newey-West covariance written out
    h = a.mom["m_data"] .- a.mom["model_moments"]'
    n, q = 300, 20
    S = h' * h / n
    for i in 1:q; g = h[1:n-i, :]' * h[1+i:n, :] / n; S += (1 - i / (q + 1)) * (g + g'); end
    d = vec(a.mom["data_moments"] - a.mom["model_moments"])
    distance = n * dot(d, S \ d)
    penalty = n * (((0.7 - 0.2) / 0.2)^2 + ((0.4 - 0.5) / 0.1)^2)
    @test a.mom["J_test"]["j_stat"] ≈ distance rtol = 1e-8
    @test b.mom["J_test"]["j_stat"] ≈ distance + penalty rtol = 1e-8
end

@testset "mom-smm-variance-factor" begin
    # tau = 4: Dynare's standard errors are too small by sqrt(1.25), its J statistic is too large by 1.25^2
    a, b = mr_both(MR_BASE * MR_EST * "method_of_moments(mom_method=SMM, datafile='dat.mat', order=1, simulation_multiple=4, mode_compute=4, nograph);\n", "mom-smm-variance-factor")
    for k in ("rho", "a")
        @test a.mom["smm_std_at_mode"]["parameters"][k] ≈ b.mom["smm_std_at_mode"]["parameters"][k] * sqrt(1.25) rtol = 1e-8
    end
    @test a.mom["J_test"]["j_stat"] ≈ b.mom["J_test"]["j_stat"] / 1.25^2 rtol = 1e-8
    @test a.mom["J_test"]["j_stat"] ≈ 300 / 1.25 * a.mom["Q"] rtol = 1e-8
end

@testset "mom-bounded-support-measurement-errors" begin
    a, b = mr_both(MR_BASE * replace(MR_EST, "end;" => "stderr e,0.1,0,1; stderr y,0.01,0,1; end;") *
                   "method_of_moments(mom_method=SMM, datafile='dat.mat', order=1, bounded_shock_support, mode_compute=0, simulation_multiple=5, burnin=50, " *
                   "weighting_matrix=['optimal'], nograph);\n", "mom-bounded-support-measurement-errors")
    A, B = (r.ws.vars["options_mom_"]["mom"]["ME_shock_series"] for r in (a, b))
    @test extrema(A) == (-2, 2) && maximum(B) > 2 && minimum(B) == -2 && A == min.(B, 2)
end

@testset "mom-duplicate-irf-periods" begin
    text = MR_BASE * MR_EST * "matched_irfs; var y; varexo e; periods 1:2, 2:3, 4; values 0.1, 0.07, 0.05; end;\nmethod_of_moments(mom_method=irf_matching, mode_compute=0, nograph);\n"
    @test occursin("duplicate 'periods'", mr_fails(() -> mr_run(text)))
    b = mr_run(text; replicate=true)
    @test "mom-duplicate-irf-periods" in b.bugs && vec(b.mom["data_moments"]) == [0.1, 0.07, 0.07, 0.05]
end

@testset "mom-irf-new-shocks-each-evaluation" begin
    text = MR_RBC * "method_of_moments(mom_method=irf_matching, order=2, mode_compute=4, nograph, replic=20, drop=20);\n"
    a, b = mr_both(text, "mom-irf-new-shocks-each-evaluation")
    for (r, same) in ((a, true), (b, false))
        s = r.ws.state[:mom_last]
        x = copy(s.est.x0)
        @test (JC._dsge_likelihood(s.est, x)[1] == JC._dsge_likelihood(s.est, x)[1]) == same
    end
    # the estimate does not move with the rounding: Octave's arithmetic, and a start that differs in the twelfth digit
    for r in (mr_run(text; exact=true), mr_run(replace(text, "rho,0.7," => "rho,0.700000000001,"))), k in ("rho", "a"), what in ("irf_matching_mode", "irf_matching_std_at_mode")
        @test r.mom[what]["parameters"][k] ≈ a.mom[what]["parameters"][k] rtol = 1e-4
    end
end

@testset "mom-irf-table-row-names" begin
    a, b = mr_both(MR_BASE * MR_EST * "matched_irfs; var y; varexo e; periods 1; values 0.11; var x; varexo e; periods 1; values 0.22; end;\n" *
                   "method_of_moments(mom_method=irf_matching, mode_compute=0, nograph);\n", "mom-irf-table-row-names")
    function rows(r)
        t = split.(split(split(JDyn.mom_report(r.ws), "COMPARISON OF MATCHED DATA IRFS AND MODEL IRFS")[2], "\n"))
        Dict(join(x[1:3], " ") => parse(Float64, x[4]) for x in t if length(x) == 5 && x[1] in ("y", "x"))
    end
    @test rows(a) == Dict("y e (1)" => 0.11, "x e (1)" => 0.22)
    @test rows(b) == Dict("x e (1)" => 0.11, "y e (1)" => 0.22)                    # Dynare sorts the names, the numbers go by varobs
    @test [t.endogenous for t in JDyn.matched_irfs_table(a.ws)] == ["y", "x"]
end

@testset "mom-jacobian-numerical-switch" begin
    # g7n's steady state sets gam, which is estimated: the analytic derivatives leave that out
    text = read(joinpath(@__DIR__, "ref_mom", "g7n.mod"), String)
    text = text[1:first(findfirst("method_of_moments(", text))-1] *
           "method_of_moments(mom_method=GMM, datafile='dat.mat', order=1, mode_compute=0, weighting_matrix=['identity_matrix'], analytic_jacobian, nograph);\n"
    a, b = mr_both(text, "mom-jacobian-numerical-switch")
    for (r, right) in ((a, true), (b, false))
        s = r.ws.state[:mom_last]
        est, P, x = s.est, s.problem, s.theta
        @test P.analytic_derivation_mode == (right ? -2 : 0)
        J = JC.mom_residuals_jacobian(est, P, x)
        F = similar(J)
        for i in eachindex(x)
            h = 1e-6 * max(abs(x[i]), 0.01); d = zeros(length(x)); d[i] = h
            F[:, i] = (JC.mom_residuals(est, P, x + d) - JC.mom_residuals(est, P, x - d)) / 2h
        end
        # the steady state overrides gam, so the moments do not move with it; Dynare's analytic column is that of a free gam
        k = findfirst(==("gam"), est.names); o = setdiff(1:est.n, k)
        @test maximum(abs, J[:, o] - F[:, o]) < 1e-6 * maximum(abs, F)
        @test all(==(0), F[:, k]) && (maximum(abs, J[:, k]) < 1e-10) == right
    end
end

@testset "mom-prior-restriction-warning" begin
    # (irf_calibration and moment_calibration blocks belong to the sensitivity toolbox: the options are given here as those blocks leave them)
    ws = mr_run(MR_BASE * MR_EST).ws
    some, none = JC.Cell(Any["x"], (1, 1)), JC.Cell(Any[], (0, 0))
    for (irf, mom, corrected, dynare) in ((some, none, 1, 0), (none, some, 1, 0), (some, some, 1, 1), (none, none, 0, 0)), (replicate, want) in ((false, corrected), (true, dynare))
        o = JC.MStruct(["mom" => JC.MStruct(["mom_method" => "GMM"])])
        O = JC.MStruct(["endogenous_prior_restrictions" => JC.MStruct(["irf" => irf, "moment" => mom])])
        lg = Test.TestLogger()
        with_logger(() -> JC.default_option_mom_values!(JC.MomRun(ws, o, nothing, nothing, String[], nothing, replicate, false, Float64[], nothing), O, "m"), lg)
        @test count(r -> occursin("Endogenous prior restrictions", string(r.message)), lg.logs) == want
    end
end

@testset "mom-prior-restrictions-file, mom-irf-file-other-folder" begin
    text = MR_BASE * MR_EST * MR_IRFS * "method_of_moments(mom_method=irf_matching, mode_compute=0, nograph);\n"
    dir = mktempdir()
    write(joinpath(dir, "w_prior_restrictions.m"), "function lp = w_prior_restrictions(varargin)\nlp = -1e6;\n")
    r = mr_run(text; name="w", dir)
    @test "mom-prior-restrictions-file" in r.bugs && occursin("is not used by method_of_moments", r.said)
    @test occursin("error while writing", mr_fails(() -> mr_run(text; name="w", dir, replicate=true)))
    dir = mktempdir(); mkdir(joinpath(dir, "sub"))
    write(joinpath(dir, "sub", "same.m"), "function [m, check] = same(m, M_, options_mom_, ys)\ncheck = 0;\nend\n")
    text = replace(text, "nograph" => "irf_matching_file='sub/same', nograph")
    @test "mom-irf-file-other-folder" in mr_run(text; name="f", dir).bugs
    @test occursin("irf_matching_file", mr_fails(() -> mr_run(text; name="f", dir, replicate=true)))
end

@testset "mom-simplex-penalized" begin
    text = MR_BASE * "estimated_params; rho,0.7,-5,5,normal_pdf,3,0.01; a,0.4,0,2,normal_pdf,0.5,0.1; end;\n" *
           "method_of_moments(mom_method=GMM, datafile='dat.mat', order=1, penalized_estimator, mode_compute=13, prior_trunc=0, weighting_matrix=['identity_matrix'], nograph, optim=('TolFun',1e-14));\n"
    a = mr_run(text)
    @test "mom-simplex-penalized" in a.bugs && isfinite(a.mom["Q"])
    @test occursin("nonconformant", mr_fails(() -> mr_run(text; replicate=true)))
end

@testset "mom-linear-higher-order-stops, mom-order-3-stops, mom-analytic-standard-errors-stop" begin
    # a linear model has the rules of order 1 whatever the order (stochastic_solvers.m)
    for (method, order, field) in (("GMM", 2, "ghxx"), ("SMM", 2, "ghs2"), ("GMM", 3, "verbosity"))
        text(o) = MR_BASE * MR_EST * "method_of_moments(mom_method=$method, datafile='dat.mat', order=$o, mode_compute=4, nograph);\n"
        a, one = mr_run(text(order)), mr_run(text(1))
        k = lowercase(method) * "_mode"
        @test all(p -> a.mom[k]["parameters"][p] == one.mom[k]["parameters"][p], ("rho", "a"))
        @test "mom-linear-higher-order-stops" in a.bugs && !("mom-linear-higher-order-stops" in one.bugs)
        @test occursin(field, mr_fails(() -> mr_run(text(order); replicate=true)))
    end
    # irf.m takes order 1: Dynare runs, and so does JDyn in both settings, without drawing shocks
    irfs(o) = MR_BASE * MR_EST * MR_IRFS * "method_of_moments(mom_method=irf_matching, order=$o, mode_compute=4, nograph);\n"
    one = mr_run(irfs(1))
    for replicate in (false, true)
        r = mr_run(irfs(2); replicate)
        @test !("mom-irf-new-shocks-each-evaluation" in r.bugs) && "mom-linear-higher-order-stops" in r.bugs
        @test all(p -> isapprox(r.mom["irf_matching_mode"]["parameters"][p], one.mom["irf_matching_mode"]["parameters"][p]; rtol=1e-4), ("rho", "a"))
    end
    # analytic_standard_errors when the steady state changes estimated parameters: run with numerical derivatives of the model
    g7 = replace(read(joinpath(@__DIR__, "ref_mom", "g7n.mod"), String), "nograph" => "analytic_standard_errors, nograph")
    a = mr_run(g7)
    @test "mom-analytic-standard-errors-stop" in a.bugs && isfinite(a.mom["gmm_std_at_mode"]["parameters"]["rho"]) == isfinite(mr_run(replace(g7, "analytic_standard_errors, " => "")).mom["gmm_std_at_mode"]["parameters"]["rho"])
end
