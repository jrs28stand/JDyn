# The Dynare 7.2 bug warnings (src/dynare_bugs.jl, README "Dynare 7.2 bugs"): the registry is complete, the warning fires once per run and carries
# the bug's id, `dynare_bug` returns the flag it is given, and real runs warn exactly when they reach a bug.
include("common.jl")
using Test, Logging

const _SRC = joinpath(@__DIR__, "..", "JDynCore", "src")      # the code lives in JDynCore (docs/BUILD_PERF.md, section 10)
const _README = read(joinpath(@__DIR__, "..", "README.md"), String)

"Records of group :dynare_bug logged while `f` runs, as a vector of ids."
function bug_ids(f)
    lg = Test.TestLogger(min_level=Logging.Debug)
    with_logger(f, lg)
    String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug]
end
quiet(f) = with_logger(f, NullLogger())

@testset "registry" begin
    called = Dict{String,Vector{String}}()
    for f in vcat(readdir(_SRC; join=true), readdir(joinpath(_SRC, "matlab"); join=true))
        (endswith(f, ".jl") && basename(f) != "dynare_bugs.jl") || continue
        for mt in eachmatch(r"(?:dynare_bug|_derivatives_exo)\([^\"\n]*\"([a-z0-9-]+)\"", read(f, String))
            push!(get!(called, mt.captures[1], String[]), basename(f))
        end
    end
    ids = JDyn.dynare_bug_ids()
    @test length(unique(ids)) == length(ids)
    @test all(id -> occursin(r"^[a-z0-9]+(-[a-z0-9]+)*$", id), ids)
    @test issubset(keys(called), ids)                      # every call site uses a registered id
    @test issubset(ids, keys(called))                      # every registered id is used somewhere
    for b in JDyn.DYNARE_BUGS
        @test occursin("<a id=\"dynare-bug-$(b.id)\"></a>", _README)
        @test occursin("### `$(b.id)`: $(b.title)", _README)
        @test !isempty(b.dynare) && !isempty(b.jdyn) && !isempty(b.files) && !isempty(b.evidence)
    end
    @test occursin(JDyn.dynare_bugs_markdown(), _README)    # the README section is the registry's text
    # every flag-taking src file has been through this: no `replicate_dynare_bugs ?` / `bugs ?` choice without a dynare_bug call nearby is checked by review;
    # the pydyn ids shared with JDyn keep their names
    for id in ("smoother-multivariate-diffuse", "smoother-univariate-uncertainty", "filter-initial-state", "simpsa-contraction",
               "mh-posterior-mean-variance", "mh-recover-function-evals", "korder-welfare-index-order", "planner-objective-order2-wyu-kron")
        @test id in ids
    end
    @test length(unique(ids)) == length(ids)
end

@testset "dynare_bug helper" begin
    JDyn.reset_dynare_bug_warnings!()
    ids = bug_ids() do
        @test JDyn.dynare_bug("simpsa-contraction", true) === true
        @test JDyn.dynare_bug(:simpsa_contraction, true) === true       # symbols and underscores are accepted
        @test JDyn.dynare_bug("simpsa-contraction", false) === false
        @test JDyn.dynare_bug("filter-initial-state", false) === false
    end
    @test ids == ["simpsa-contraction", "filter-initial-state"]         # once per bug
    @test JDyn.dynare_bugs_warned() == ["filter-initial-state", "simpsa-contraction"]
    JDyn.reset_dynare_bug_warnings!()
    @test isempty(JDyn.dynare_bugs_warned())
    @test bug_ids(() -> JDyn.dynare_bug("simpsa-contraction", true)) == ["simpsa-contraction"]   # warns again after a reset
    @test_throws ArgumentError JDyn.dynare_bug("no-such-bug", true)
    # the message names the bug and its README section, says what JDyn does and the switch, for both settings
    JDyn.reset_dynare_bug_warnings!()
    @test_logs (:warn, r"filter-initial-state.*corrected thing by default.*replicate_dynare_bugs=true.*README\.md#dynare-bug-filter-initial-state") JDyn.dynare_bug("filter-initial-state", false)
    JDyn.reset_dynare_bug_warnings!()
    @test_logs (:warn, r"filter-initial-state.*replicate_dynare_bugs=true: JDyn reproduces.*replicate_dynare_bugs=false.*README\.md#dynare-bug-filter-initial-state") JDyn.dynare_bug("filter-initial-state", true)
    JDyn.reset_dynare_bug_warnings!()
end

@testset "filter_initial_state with the diffuse filter warns only when it is used" begin
    src = read(joinpath(REF, "sd_ur.mod"), String)
    blk = "filter_initial_state;\ng(0) = 0.3;\ny(0) = 1.0;\nend;\nsteady;"
    txt = replace(src, "@#if CASE == 1\nsteady;" => "@#if CASE == 1\n" * blk)
    @test txt != src
    function load_case(text)
        d = mktempdir()
        write(joinpath(d, "sd_ur.mod"), text)
        cp(joinpath(REF, "est_ur_data.m"), joinpath(d, "est_ur_data.m"))
        quiet(() -> JDyn.Model(JDyn.run_preprocessor(joinpath(d, "sd_ur.mod"); extra_args=["-DCASE=1"])))
    end
    with_init, without = load_case(txt), load_case(src)
    for rep in (false, true)
        JDyn.reset_dynare_bug_warnings!()
        got = bug_ids(() -> JDyn.smooth(with_init; kalman_algo=3, replicate_dynare_bugs=rep))
        @test count(==("filter-initial-state"), got) == 1
        JDyn.reset_dynare_bug_warnings!()
        got0 = bug_ids(() -> JDyn.smooth(without; kalman_algo=3, replicate_dynare_bugs=rep))
        @test !("filter-initial-state" in got0)
    end
    # the numbers do not depend on the warning: both settings still differ as before
    good = quiet(() -> JDyn.smooth(with_init; kalman_algo=3))
    bug = quiet(() -> JDyn.smooth(with_init; kalman_algo=3, replicate_dynare_bugs=true))
    @test maximum(abs.(good.init_state .- bug.init_state)) > 1e-3
end

@testset "epilogue rounding warns only when a value changes" begin
    txt = """
var a;
varexo e;
model;
a = 0.5*a(-1) + e;
end;
initval;
a = 0;
e = 0;
end;
shocks;
var e = 1;
end;
steady;
epilogue;
d = 2*a;
end;
"""
    m = build(txt)
    ep = JDyn.epilogue(m)
    for rep in (false, true)
        JDyn.reset_dynare_bug_warnings!()
        got = bug_ids(() -> JDyn.epilogue_dynamic(ep, Dict("a" => [1.0, 2.0, 3.5, 0.25]); replicate_dynare_bugs=rep))   # 2a has no more than 6 decimals
        @test isempty(got)
        JDyn.reset_dynare_bug_warnings!()
        out = nothing
        got = bug_ids(() -> (out = JDyn.epilogue_dynamic(ep, Dict("a" => [0.1234567, 0.2, 0.3333333, 0.4]); replicate_dynare_bugs=rep)))
        @test got == ["epilogue-six-decimal-rounding"]
        @test out["d"][1] == (rep ? 0.246913 : 2 * 0.1234567)             # the numbers are those of each mode
    end
end

# order-2 welfare: Wyu's Kronecker order matters with several shocks and several predetermined variables only
const _OPDIR = joinpath(@__DIR__, "ref_optimal_policy")
_nk_ss(c, pai, beta, epsilon, phi, gamma, omega) = pai * (pai - 1) / c - beta * pai * (pai - 1) / c - epsilon * phi * (c + (omega / 2) * (pai - 1)^2)^(gamma + 1) / omega +
    (c + (omega / 2) * (pai - 1)^2) * (epsilon - 1) / (omega * c)
function _find_c(c0, pai, beta, epsilon, phi, gamma, omega)
    f = c -> [_nk_ss(c[1], pai, beta, epsilon, phi, gamma, omega)]
    grad = c -> (f0 = f(c); (f0, reshape((f(c .+ 1e-6) .- f0) ./ 1e-6, 1, 1)))
    first(JDyn.csolve(f, [Float64(c0)], grad, 1e-8, 100))[1]
end
function _run_op(mod; defs=String[], rep=false, logger=NullLogger())
    d = mktempdir()
    cp(joinpath(_OPDIR, mod * ".mod"), joinpath(d, mod * ".mod"))
    with_logger(logger) do
        JDyn.dynare(joinpath(d, mod * ".mod"); output="second", extra_args=defs, functions=Dict{String,Any}("find_c" => _find_c), replicate_dynare_bugs=rep)
    end
end

@testset "welfare Wyu ordering: warns in dynare() with two shocks, once, and not with one shock" begin
    for rep in (false, true)
        lg = Test.TestLogger(min_level=Logging.Debug)
        ws = _run_op("pol_nk_ramsey_2shocks"; rep=rep, logger=lg)
        ids = String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug]
        @test count(==("planner-objective-order2-wyu-kron"), ids) == 1
        # a second evaluation in the same run does not warn again
        @test isempty(bug_ids(() -> JDyn.evaluate_planner_objective!(ws; replicate_dynare_bugs=rep)))
        # a new dynare() run warns again
        lg2 = Test.TestLogger(min_level=Logging.Debug)
        _run_op("pol_nk_ramsey_2shocks"; rep=rep, logger=lg2)
        @test count(r -> r.group == :dynare_bug && r.kwargs[:dynare_bug] == "planner-objective-order2-wyu-kron", lg2.logs) == 1
    end
    lg = Test.TestLogger(min_level=Logging.Debug)
    _run_op("pol_nk_ramsey"; defs=["-DORDER=2"], rep=true, logger=lg)     # one shock: the two layouts agree
    @test !any(r -> r.group == :dynare_bug && r.kwargs[:dynare_bug] == "planner-objective-order2-wyu-kron", lg.logs)
end

@testset "backward-initial-guess-redraw: which entries of a failed starting guess are redrawn" begin
    x = [0.0, 2.5, NaN, 0.0, 1.0]
    # corrected (default): Dynare's comments' intent, the default (0) entries, plus the non-finite one (JDyn's addition)
    @test JDyn._bwd_redraw_indices(x, false) == [1, 3, 4]
    # replicate_dynare_bugs: Dynare's find(x), the non-zero entries (NaN included), overwriting the user's 2.5 and 1.0
    @test JDyn._bwd_redraw_indices(x, true) == [2, 3, 5]
    # all entries at the default: both redraw everything (no bug reached)
    @test JDyn._bwd_redraw_indices(zeros(3), false) == [1, 2, 3] == JDyn._bwd_redraw_indices(zeros(3), true)
    # no default and no non-finite entry: all entries, as Dynare's find(x)
    @test JDyn._bwd_redraw_indices([1.0, 2.0], false) == [1, 2] == JDyn._bwd_redraw_indices([1.0, 2.0], true)
end
