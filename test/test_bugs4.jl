# Dynare bugs approved on 23 December 2026 (groups 1 and 2 of the ruling): test/review/bugs4/*.mod. Under replicate_dynare_bugs the numbers equal
# Dynare's (test_dynare_review.jl, area bugs4, refs.mat); here the corrected defaults, the warnings, and the files Dynare stops on.
using JDyn, Test, Logging
const J = JDyn.JDynCore
const DIR = joinpath(@__DIR__, "review", "bugs4")
const WORK = mktempdir(); foreach(f -> cp(joinpath(DIR, f), joinpath(WORK, f)), readdir(DIR))
"The workspace after `name`.mod and the ids of the bugs that were reported."
function bugrun(name; rep=false)
    lg = Test.TestLogger(min_level=Logging.Warn)
    ws = with_logger(lg) do; redirect_stdout(devnull) do; JDyn.dynare(joinpath(WORK, name * ".mod"); random=:octave, replicate_dynare_bugs=rep, plots=false); end; end
    ws, Set(String(r.kwargs[:dynare_bug]) for r in lg.logs if haskey(r.kwargs, :dynare_bug))
end
near(a, b; tol=1e-9) = size(a) == size(b) && maximum(abs.(a .- b)) <= tol * max(1, maximum(abs, b))

@testset "k-order-zero-exogenous" begin
    ws, ids = bugrun("korder_exo2"); @test "k-order-zero-exogenous" in ids
    txt = replace(read(joinpath(DIR, "korder_exo2.mod"), String), "k_order_solver," => "")
    write(joinpath(WORK, "korder_plain.mod"), txt)
    ref, _ = bugrun("korder_plain")                            # Dynare's own order-2 solver takes the exogenous steady state
    for k in ("ghx", "ghu", "ghxx", "ghxu", "ghuu", "ghs2"); @test near(ws.oo_.dr[k], ref.oo_.dr[k]); end
    w3, _ = bugrun("korder_exo3"); @test near(w3.oo_.dr.ghx, ref.oo_.dr.ghx)
    wr, ids = bugrun("korder_exo2"; rep=true); @test "k-order-zero-exogenous" in ids && !near(wr.oo_.dr.ghx, ref.oo_.dr.ghx; tol=1e-3)
end
@testset "occbin-zero-exogenous, occbin-persistent-steady-state" begin
    ws, ids = bugrun("occ_exo"); ref, none = bugrun("occ_exo_check")       # the same model with the constant written out
    @test "occbin-zero-exogenous" in ids && isempty(none)
    @test near(ws.oo_.occbin.simul.piecewise, ref.oo_.occbin.simul.piecewise)
    ws, ids = bugrun("occ_persistent"); @test "occbin-persistent-steady-state" in ids
    @test maximum(abs, ws.oo_.dr.ys) < 1e-12 && !near(ws.oo_.r1, ws.oo_.occbin.simul.piecewise; tol=1e-4)
end
@testset "loglinear-korder-aux-nan, loglinear-flag-not-cleared" begin
    ws, ids = bugrun("ll_korder"); @test "loglinear-korder-aux-nan" in ids
    write(joinpath(WORK, "ll_plain.mod"), replace(read(joinpath(DIR, "ll_korder.mod"), String), "k_order_solver," => ""))
    ref, _ = bugrun("ll_plain")
    @test near(ws.oo_.dr.ghx, ref.oo_.dr.ghx) && near(ws.oo_.dr.ghu, ref.oo_.dr.ghu)
    wr, _ = bugrun("ll_korder"; rep=true); @test any(!isfinite, wr.oo_.dr.ghx)
    for f in ("ll_flag", "ll_steady")
        ws, ids = bugrun(f); @test "loglinear-flag-not-cleared" in ids && near(ws.oo_.s3, ws.oo_.s2)
        wr, _ = bugrun(f; rep=true); @test !near(wr.oo_.s3, wr.oo_.s2; tol=1e-2)
    end
end
@testset "planner-welfare-filtered" begin
    ws, ids = bugrun("welfare_hp"); ref, none = bugrun("welfare_plain")
    @test "planner-welfare-filtered" in ids && isempty(none)
    @test ws.oo_.planner_objective_value.unconditional ≈ ref.oo_.planner_objective_value.unconditional ≈ 1693.574137732149
    wr, _ = bugrun("welfare_hp"; rep=true); @test wr.oo_.planner_objective_value.unconditional ≈ 1409.5205569258978      # Octave
end
@testset "files Dynare stops on run in both settings: $f" for f in ("stop_check3", "stop_ivf_ml", "stop_nobs")
    a, _ = bugrun(f); b, _ = bugrun(f; rep=true)
    @test a isa JDyn.JDynCore.DynareWorkspace && b isa JDyn.JDynCore.DynareWorkspace
end
@testset "registry" begin
    for id in ("k-order-zero-exogenous", "occbin-zero-exogenous", "occbin-persistent-steady-state", "loglinear-korder-aux-nan", "loglinear-flag-not-cleared", "planner-welfare-filtered")
        @test any(b -> b.id == id, J.DYNARE_BUGS)
    end
    @test allunique(vcat([b.id for b in J.DYNARE_BUGS], [s[1] for s in J.DYNARE_STOPS]))
end

# group 3 of the ruling
"`bugrun` on `name`.mod with its text changed."
function variant(name, new, changes...; rep=false)
    write(joinpath(WORK, new * ".mod"), replace(read(joinpath(WORK, name * ".mod"), String), changes...))
    bugrun(new; rep=rep)
end
@testset "homotopy-mode-persists" begin
    ws, ids = bugrun("ho_persist"); @test "homotopy-mode-persists" in ids
    @test ws.M_.params[2] == 0.25                                  # alpha, set after the homotopy, stays
    wr, ids = bugrun("ho_persist"; rep=true); @test "homotopy-mode-persists" in ids && wr.M_.params[2] == 0.36
    w2, ids = variant("ho_persist", "ho_nochange", "alpha=0.25;" => ""); @test !("homotopy-mode-persists" in ids)    # nothing to overwrite
end
@testset "observation-trends-not-reset" begin
    ws, ids = bugrun("trend_blocks"); @test "observation-trends-not-reset" in ids
    @test vec(ws.oo_.Smoother.TrendCoeffs) == [0.0, -0.02]
    wr, _ = bugrun("trend_blocks"; rep=true); @test vec(wr.oo_.Smoother.TrendCoeffs) == [0.05, -0.02]
    w2, ids = variant("trend_blocks", "trend_again", "observation_trends; w (-0.02); end;" => "observation_trends; y (0.01); w (-0.02); end;")
    @test !("observation-trends-not-reset" in ids) && vec(w2.oo_.Smoother.TrendCoeffs) == [0.01, -0.02]
end
@testset "logarithmic-reduction-unchecked" begin
    @test_throws "does not solve the matrix equation" bugrun("logred_bad")          # under noprint too
    wr, ids = bugrun("logred_bad"; rep=true); @test "logarithmic-reduction-unchecked" in ids && haskey(wr.oo_.dr, "ghx")
    ws, ids = variant("logred_bad", "logred_good", "1.2*x(+1) - 0.3*y(+1) + 1.4*x" => "0.2*x(+1) + 1.4*x",
                      "1.2*x(+1) - 1.6*y(+1) - 0.4*x" => "0.3*y(+1) - 0.4*x")
    qz, _ = variant("logred_good", "logred_qz", ", dr=logarithmic_reduction" => "")
    @test !("logarithmic-reduction-unchecked" in ids) && near(ws.oo_.dr.ghx, qz.oo_.dr.ghx; tol=1e-8)
end
@testset "raftery-lewis-last-file" begin
    ws, ids = bugrun("rl_files"); @test "raftery-lewis-last-file" in ids
    one, ids = variant("rl_files", "rl_one", "options_.MaxNumberOfBytes = 8*3*1000;" => ""); @test !("raftery-lewis-last-file" in ids)
    wr, _ = bugrun("rl_files"; rep=true)
    nprec(w) = w.oo_.convergence.raftery_lewis.N_prec
    @test nprec(ws) == nprec(one) && nprec(wr) != nprec(one)
end
@testset "cvd-unsorted-periods" begin
    ws, ids = bugrun("cvd_unsorted"); @test "cvd-unsorted-periods" in ids
    ref, ids = variant("cvd_unsorted", "cvd_sorted", "[4 1 1 8]" => "[1 4 8]"); @test !("cvd-unsorted-periods" in ids)
    @test ws.oo_.conditional_variance_decomposition == ref.oo_.conditional_variance_decomposition[:, [2, 1, 1, 3], :]
    wr, ids = bugrun("cvd_unsorted"; rep=true); @test "cvd-unsorted-periods" in ids && any(isnan, wr.oo_.conditional_variance_decomposition)
    # the posterior moments take the same periods
    w2, _ = bugrun("logged_estim2")
    est = w2.state[:est_last].est
    a = J.theoretical_moments_at(est, [0.3]; steps=[4, 1]); b = J.theoretical_moments_at(est, [0.3]; steps=[1, 4])
    @test all(isfinite, a.conditional) && a.conditional == b.conditional[:, [2, 1], :]
end
@testset "carried between statements" begin
    # oo_.autocorr holds this run's lags; a plain run after ar=0 has none
    ws, _ = variant("cvd_unsorted", "ar_long", "conditional_variance_decomposition=[4 1 1 8]);" => "ar=4); stoch_simul(order=1, irf=0, noprint, ar=2);")
    @test length(ws.oo_.autocorr) == 2
    ws, _ = variant("cvd_unsorted", "ar_none", "conditional_variance_decomposition=[4 1 1 8]);" => "ar=4); stoch_simul(order=1, irf=0, noprint, ar=0);")
    @test !haskey(ws.oo_, "autocorr")
    csv = joinpath(WORK, "one.csv"); write(csv, "y\n1\n\n3\n\n")
    y = J._read_csv(csv)["y"]; @test length(y) == 3 && isnan(y[2]) && y[[1, 3]] == [1, 3]
    write(csv, "y,w\n1,\n,4\n"); d = J._read_csv(csv); @test isnan(d["w"][1]) && isnan(d["y"][2])
end
@testset "registry, group 3" begin
    for id in ("homotopy-mode-persists", "observation-trends-not-reset", "logarithmic-reduction-unchecked", "raftery-lewis-last-file", "cvd-unsorted-periods")
        @test any(b -> b.id == id, J.DYNARE_BUGS)
    end
end
