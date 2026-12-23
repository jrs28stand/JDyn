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
