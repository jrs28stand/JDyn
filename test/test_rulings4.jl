# Dynare bugs approved on 24 December 2026 (group 4 of the ruling): test/ref_rulings4/*.mod. refs.mat holds Dynare 7.2's oo_ under Octave
# (`tools/dev/trio -x --save`): under replicate_dynare_bugs JDyn's numbers equal them; then the corrected defaults and the warnings, the files
# Dynare stops on (JDyn runs them), and what is refused or done as Dynare does.
using JDyn, Test, Logging
import MAT as MATLIB
const R4 = JDyn.JDynCore
const R4DIR = joinpath(@__DIR__, "ref_rulings4")
const R4WORK = mktempdir(); foreach(f -> cp(joinpath(R4DIR, f), joinpath(R4WORK, f)), readdir(R4DIR))

"The workspace after `name`.mod (Octave's arithmetic and random numbers), the ids of the bugs reported and the other warnings."
function r4run(name; rep=false)
    lg = Test.TestLogger(min_level=Logging.Warn)
    old = JDyn.octave_exact()
    ws = try
        JDyn.set_octave_exact!(true)
        with_logger(lg) do; redirect_stdout(devnull) do
            JDyn.dynare(joinpath(R4WORK, name * ".mod"); random=:octave, replicate_dynare_bugs=rep, plots=false)
        end; end
    finally
        JDyn.set_octave_exact!(old)
    end
    ws, Set(String(r.kwargs[:dynare_bug]) for r in lg.logs if haskey(r.kwargs, :dynare_bug)), join((r.message for r in lg.logs), "\n")
end

"The numeric fields of Dynare's oo_ (`ref`) that differ in `oo`."
function r4diff(oo, ref; tol=1e-7)
    bad = String[]
    for (p, v) in zip(vec(ref["names"]), vec(ref["values"]))
        x = oo
        for k in split(p, ".")
            x = x isa JDyn.MStruct && haskey(x, String(k)) ? x[String(k)] : nothing
            x === nothing && break
        end
        x isa JDyn.Cell && length(x.items) == 1 && (x = x.items[1])
        a = x isa Number ? [Float64(x)] : x isa AbstractArray{<:Number} ? Float64.(vec(x)) : nothing
        b = v isa Number ? [Float64(v)] : Float64.(vec(v))
        (a !== nothing && length(a) == length(b) && all(isfinite.(a) .== isfinite.(b)) &&
         all(abs.(a .- b)[isfinite.(b)] .<= max(tol * maximum(abs, b[isfinite.(b)]; init=0.0), 1e-12))) || push!(bad, p)
    end
    bad
end

const R4REFS = MATLIB.matread(joinpath(R4DIR, "refs.mat"))["refs"]
@testset "replicated equals Dynare: $name" for name in sort(collect(keys(R4REFS)))
    ws, _, _ = r4run(name; rep=true)
    @test r4diff(ws.oo_, R4REFS[name]) == String[]
end

@testset "change-type-parameter-value" begin
    ws, ids, _ = r4run("ct"); wr, idr, _ = r4run("ct"; rep=true)
    @test "change-type-parameter-value" in ids && "change-type-parameter-value" in idr
    @test vec(ws.M_.params) == [0.5, 0.3] && vec(wr.M_.params) == [0.5, 0.4]
end
@testset "ivf-shock-mapping-names" begin
    ws, ids, _ = r4run("ivf"); wr, _, _ = r4run("ivf"; rep=true)
    @test "ivf-shock-mapping-names" in ids
    @test ws.oo_.SmoothedShocks.u ≈ wr.oo_.SmoothedShocks.w && ws.oo_.SmoothedShocks.w ≈ wr.oo_.SmoothedShocks.u
    @test !(ws.oo_.SmoothedShocks.u ≈ ws.oo_.SmoothedShocks.w)
end
@testset "lin-solve-zero-step: $f" for f in ("zerostep", "zerostep_block")
    ws, ids, _ = r4run(f); wr, _, _ = r4run(f; rep=true)
    @test "lin-solve-zero-step" in ids
    @test ws.oo_.deterministic_simulation.status && ws.oo_.deterministic_simulation.error < 1e-12
    @test !wr.oo_.deterministic_simulation.status && wr.oo_.deterministic_simulation.error > 1e-12
end
@testset "loglinear-flag-not-cleared: auxiliary variables of exogenous variables" begin
    ws, ids, _ = r4run("llaux"); wr, _, _ = r4run("llaux"; rep=true)
    @test "loglinear-flag-not-cleared" in ids
    @test vec(ws.oo_.steady_state)[3:4] == [1.0, 1.0] && vec(wr.oo_.steady_state)[3:4] ≈ [ℯ, ℯ]
end
@testset "xls-options-ignored" begin
    ws, ids, _ = r4run("xlsdata"); wr, _, _ = r4run("xlsdata"; rep=true)
    @test "xls-options-ignored" in ids
    second = [round(0.02 * ((5t) % 13 - 6); digits=4) for t in 0:24]                 # sheet `second`, range A1:B26
    first_ = [round(0.01 * ((7t) % 11 - 5); digits=4) for t in 0:29]                 # sheet `first`, whole
    @test vec(ws.oo_.SmoothedVariables.y) ≈ second && vec(wr.oo_.SmoothedVariables.y) ≈ first_
end
@testset "ep-lmmcp-equation-order" begin
    ws, ids, _ = r4run("eplmmcp"); wr, _, _ = r4run("eplmmcp"; rep=true)
    @test "ep-lmmcp-equation-order" in ids
    y, i = ws.oo_.ep_data[2:end, 1], ws.oo_.ep_data[2:end, 2]
    @test i ≈ max.(-0.01, 1.5 .* y) atol = 1e-6                                      # i >= -0.01, else i = 1.5y
    @test !isapprox(wr.oo_.ep_data, ws.oo_.ep_data; atol=1e-3)
    _, ids, _ = r4run("eplmmcp_sparse")                                              # ep_problem_1.m reorders: nothing to choose
    @test !("ep-lmmcp-equation-order" in ids)
end
@testset "as Dynare, with a warning" begin
    _, _, w = r4run("eplmmcp_opt"); @test occursin("options_.ep.solve_algo = 10", w)
    ws, _, w = r4run("occirf"); @test occursin("returns nothing", w) && ws.oo_.nneg == 0
end
@testset "analytic-derivation-lik-init-4" begin
    err = try r4run("lik4"); "" catch e; sprint(showerror, e) end
    @test occursin("lik_init=4 is refused", err)
end
@testset "a file Dynare stops on runs in both settings: stop_nonfinite, replicate=$rep" for rep in (false, true)
    ws, _, _ = r4run("stop_nonfinite"; rep=rep)
    @test ws.oo_.deterministic_simulation.status && ws.oo_.deterministic_simulation.error < 1e-5
end
# tune-jscale-student: the Student proposal is set by a MATLAB line here, which JDyn read as of 24 December (test_sampler_fields.jl); refused as
# Dynare stops
@testset "mh_tune_jscale with the Student proposal of a MATLAB line is refused" begin
    err = try r4run("stop_tune"); "" catch e; sprint(showerror, e) end
    @test occursin("nonconformant arguments (op1 is 1x25, op2 is 1x24)", err)
end
@testset "registry and README" begin
    for id in ("change-type-parameter-value", "ivf-shock-mapping-names", "ep-lmmcp-equation-order", "lin-solve-zero-step", "xls-options-ignored", "loglinear-flag-not-cleared")
        @test any(b -> b.id == id, R4.DYNARE_BUGS)
    end
    ids = vcat([b.id for b in R4.DYNARE_BUGS], [s[1] for s in R4.DYNARE_STOPS], [s[1] for s in R4.DYNARE_NOTES])
    @test allunique(ids)
    for id in ("allow-nonfinite-after-failed-step", "tune-jscale-student", "analytic-derivation-lik-init-4")
        @test id in ids && occursin(id, R4.dynare_bugs_markdown())
    end
end
