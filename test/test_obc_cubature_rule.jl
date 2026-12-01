# The split failure rule for cubature points and the integer-search default (pydyn's tests/test_obc_cubature_rule.py and tests/test_obc_ho.py::test_milp_time_limit_zero_skips_the_integer_search):
# per-period limit (`obc_cubature_undecided_period_tolerance`), whole-run limit (`obc_cubature_undecided_tolerance`) with a start threshold, partial results on failure, strictness,
# reporting, options through every route. Fast: zlb2 (exact class: both formulations) at level 7, horizon 20, with class (b) points in most periods (0.2% to 0.8% of the relevant
# points, 30 of 12,513 in 60 periods for the shocks below). pydyn's numbers are for its own random shocks; the arithmetic is the same, the assertions here are derived from a
# reference run in which nothing raises (a failure tolerance of 0.5).
using Test; include("common.jl")
using Random
include("rho_common.jl")

const CR_KW = (order=2, cubature=true, qmc_level=7, regions="all")
cr_shocks(T) = randn(MersenneTwister(9), T, rho_model("zlb2").n_exo) .* 0.04
cr_make(cls; kw...) = cls == :regime ? mkreg("zlb2"; CR_KW..., kw...) : mklcp("zlb2"; CR_KW..., kw...)
cr_run(cls; T=60, kw...) = quiet() do
    h = cr_make(cls; kw...)
    cls == :regime ? JDyn.obc_hor_simulate(h, cr_shocks(T)) : JDyn.obc_ho_simulate(h, cr_shocks(T))
end
struct FeasibleLP end
JDyn._cublp_gap(::FeasibleLP, p::AbstractVector) = 0.0                      # pretend the LPs are feasible: the integer search would run
cr_catch(f) = try; f(); nothing; catch e; e; end

@testset "per-period tolerance: resolution and refusals" begin
    @test JDyn.resolve_period_tolerance(0.005, nothing) == 0.02
    @test JDyn.resolve_period_tolerance(0.01, nothing) == 0.04               # relaxing the run limit relaxes the default period limit
    @test JDyn.resolve_period_tolerance(0.5, nothing) < 1.0
    @test JDyn.resolve_period_tolerance(0.005, 0.1) == 0.1
    @test JDyn.resolve_period_tolerance(0.0, 0.1) == 0.0                     # whole-run limit 0: strict
    for cls in (:regime, :lcp)
        h = cr_make(cls)
        hc = cls == :regime ? h : h.cub
        @test (hc.undecided_tolerance, hc.undecided_period_tolerance, hc.undecided_min_points, hc.undecided_run_start) == (0.005, 0.02, 3, 20000)
        @test_throws ArgumentError cr_make(cls; cubature_undecided_period_tolerance=1.0)
        @test_throws ArgumentError cr_make(cls; cubature_undecided_period_tolerance=-0.1)
        @test_throws ArgumentError cr_make(cls; cubature_undecided_run_start=-1)
        @test_throws ArgumentError cr_make(cls; cubature_undecided_run_start=1.5)
    end
    @test cr_make(:regime; cubature_undecided_tolerance=0.01).undecided_period_tolerance == 0.04
    @test cr_make(:lcp; cubature_undecided_tolerance=0.0).cub.undecided_period_tolerance == 0.0
end

@testset "whole-run limit raises late with partial results ($cls)" for cls in (:regime, :lcp)
    base = cr_run(cls; cubature_failure_tolerance=0.5)                       # nothing raises: the reference path
    @test sum(base.dropped_a) == 0 && sum(base.dropped_c) == 0 && sum(base.dropped_b) > 8
    @test base.run_share[end] == sum(base.dropped_b) / sum(base.relevant) && base.run_dropped_bc[end] == sum(base.dropped_b)
    tol = 0.0018                                                             # below the final share (0.24%), above the share at the end
    first = findfirst(i -> base.run_relevant[i] >= 1000 && base.run_share[i] > tol && base.run_dropped_bc[i] > 3, 1:60)
    @test first !== nothing && first < 60
    e = cr_catch(() -> cr_run(cls; cubature_undecided_tolerance=tol, cubature_undecided_run_start=1000))
    @test e isa JDyn.ObcError && e.detail isa JDyn.CubatureFailure
    d = e.detail
    @test d.scope == :run && d.partial !== nothing && e.period == d.period == first == size(d.partial.with_bound, 1)   # raised in the first period at which the running share exceeds the limit
    @test d.n_relevant == base.run_relevant[first] && d.counts.b == base.run_dropped_bc[first] && d.counts.a == 0
    for k in (:with_bound, :without_bound, :wedges, :relevant, :dropped_b, :run_share, :run_relevant, :run_dropped_bc)
        @test maximum(abs, getfield(d.partial, k) .- getfield(base, k)[1:first, :]) <= 1e-12     # the completed periods equal the uninterrupted run's first rows
    end
    @test occursin("detail.partial", e.msg) && occursin("obc_cubature_undecided_tolerance", e.msg) && occursin("docs/OBC_CUBATURE_FAILURES.md", e.msg)
end

@testset "start threshold: early small denominators cannot trip the run limit ($cls)" for cls in (:regime, :lcp)
    # with a limit of 0.1% and the default start (20,000 relevant points) nothing raises before the end of the run; the end-of-run test then decides: it raises in the LAST period,
    # with everything computed (30 of 12,513 failed points is 0.24% > 0.1%)
    e = cr_catch(() -> cr_run(cls; cubature_undecided_tolerance=0.001))
    @test e isa JDyn.ObcError && e.detail.scope == :run && e.period == 60 && size(e.detail.partial.with_bound, 1) == 60
    # a run that stays within its limit at the end completes
    r = cr_run(cls; cubature_undecided_tolerance=0.005)
    @test size(r.with_bound, 1) == 60 && r.run_share[end] < 0.005
end

@testset "the floor protects short runs ($cls)" for cls in (:regime, :lcp)
    base = cr_run(cls; cubature_failure_tolerance=0.5)
    ok = findlast(i -> base.run_dropped_bc[i] <= 3, 1:60)                    # the longest prefix with at most 3 failed points
    bad = ok + 1
    @test ok >= 1 && base.run_dropped_bc[bad] > 3 && base.run_share[ok] > 0.001 && ok < 60
    r = cr_run(cls; T=ok, cubature_undecided_tolerance=0.001)                # within the floor whatever the share
    @test r.run_dropped_bc[end] <= 3 && r.run_share[end] > 0.001
    e = cr_catch(() -> cr_run(cls; T=bad, cubature_undecided_tolerance=0.001))   # above the floor and above 0.1%
    @test e isa JDyn.ObcError && e.detail.scope == :run && e.period == bad
end

@testset "per-period limit and strictness ($cls)" for cls in (:regime, :lcp)
    base = cr_run(cls; cubature_failure_tolerance=0.5)
    p1 = findfirst(>(0), base.dropped)                                        # first period with a failed point
    @test maximum(base.dropped ./ max.(base.relevant, 1)) < 0.02             # the 2% default per-period limit holds
    # period limit 0: strict although the run limit is generous
    e1 = cr_catch(() -> cr_run(cls; cubature_undecided_tolerance=0.5, cubature_undecided_period_tolerance=0.0, T=p1))
    @test e1 isa JDyn.ObcError && e1.detail.scope == :period && e1.period == p1 && size(e1.detail.partial.with_bound, 1) == p1 - 1
    # run limit 0: strict although the period limit is generous
    e2 = cr_catch(() -> cr_run(cls; cubature_undecided_tolerance=0, cubature_undecided_period_tolerance=0.5, T=p1))
    @test e2 isa JDyn.ObcError && e2.detail.scope == :period && e2.period == p1
    # both 0
    e3 = cr_catch(() -> cr_run(cls; cubature_undecided_tolerance=0, cubature_undecided_period_tolerance=0, T=p1))
    @test e3 isa JDyn.ObcError && e3.period == e2.period == e1.period
    # the user tolerance (any kind) covers all
    r = cr_run(cls; cubature_undecided_tolerance=0.5, cubature_undecided_period_tolerance=0.0, cubature_failure_tolerance=0.5, T=p1)
    @test sum(r.dropped) > 0
    # a per-period limit exceeded: one failed point of at most ~100 relevant points is above 0.1% with the floor 0
    e4 = cr_catch(() -> cr_run(cls; cubature_undecided_period_tolerance=0.001, cubature_undecided_min_points=0, T=60))
    @test e4 isa JDyn.ObcError && e4.detail.scope == :period && e4.detail.partial !== nothing
end

@testset "results and the one warning report both limits ($cls)" for cls in (:regime, :lcp)
    h = cr_make(cls)
    sim = cls == :regime ? JDyn.obc_hor_simulate : JDyn.obc_ho_simulate
    r = @test_logs (:warn, r"Whole run.*0\.5%.*largest share in one period.*2%.*OBC_CUBATURE_FAILURES\.md") sim(h, cr_shocks(60))
    @test size(r.run_relevant) == (60,) && r.run_relevant[end] == sum(r.relevant)
    @test r.run_dropped_bc[end] == sum(r.dropped_b .+ r.dropped_c) && r.run_share[end] == r.run_dropped_bc[end] / r.run_relevant[end]
    @test issorted(r.run_relevant) && issorted(r.run_dropped_bc)
    msg = JDyn.cubature_warning(0.005, 0.02, 3, (0, 30, 2), 12000, 0.0078, 12, 60)
    @test occursin("by class: a=0 proven no solution, b=30 horizon too short, c=2 undecided", msg) && occursin("Whole run: (b)+(c) share 0.267%", msg) && occursin("against the limit 0.5%", msg)
    @test occursin("never fewer than 3 points", msg) && occursin("NOT proven", msg)
end

@testset "options through every route" begin
    m = rho_model("zlb2")
    ob = JDyn.Occbin(m)
    S = rho_shocks("zlb2"; T=10)
    kw = (obc_method=:news, obc_order=2, obc_cubature=true, obc_qmc_level=5, obc_horizon=20, check_ahead_periods=20, obc_m_diagnostic=false, periods=10)
    @test_throws ArgumentError JDyn.simulate(ob, S; obc_cubature_undecided_period_tolerance=1.0, kw...)
    @test_throws ArgumentError JDyn.simulate(ob, S; obc_cubature_undecided_run_start=-5, kw...)
    @test_throws ArgumentError JDyn.simulate(ob, S; obc_cubature_milp_time_limit=-1.0, kw...)
    r = quiet() do; JDyn.simulate(ob, S; obc_cubature_undecided_period_tolerance=0.03, obc_cubature_undecided_run_start=5000, obc_cubature_milp_time_limit=0.0, kw...); end
    @test r.news.info[1].relevant_points >= 0
    flat = Dict{String,Any}("obc_cubature_undecided_period_tolerance" => "0.03", "obc_cubature_undecided_run_start" => 5000, "obc_cubature_milp_time_limit" => "default")
    o = JDyn._obc_flat_options(flat)
    @test o[:obc_cubature_undecided_period_tolerance] == 0.03 && o[:obc_cubature_undecided_run_start] == 5000 && o[:obc_cubature_milp_time_limit] === nothing
    @test JDyn._obc_flat_options(Dict{String,Any}("obc_cubature_undecided_period_tolerance" => "none"))[:obc_cubature_undecided_period_tolerance] === nothing
    @test_throws ArgumentError JDyn._obc_flat_options(Dict{String,Any}("obc_cubature_undecided_period_tolerance" => 1.5))
    @test_throws ArgumentError JDyn._obc_flat_options(Dict{String,Any}("obc_cubature_undecided_run_start" => -1))
    # the mod-file route
    d = mktempdir()
    txt = read(joinpath(RHO_OBC, "obc_zlb2.mod"), String)
    lines = "options_.occbin.obc_cubature_undecided_period_tolerance = 0.03;\noptions_.occbin.obc_cubature_undecided_run_start = 5000;\noptions_.occbin.obc_cubature_milp_time_limit = 0.2;\n"
    for f in readdir(RHO_OBC); isfile(joinpath(RHO_OBC, f)) && cp(joinpath(RHO_OBC, f), joinpath(d, f); force=true); end
    mt = replace(txt, "occbin_setup" => lines * "occbin_setup"; count=1)
    if mt != txt
        write(joinpath(d, "obc_zlb2.mod"), mt)
        mm = with_logger(NullLogger()) do; JDyn.load(joinpath(d, "obc_zlb2.mod")); end
        mo = JDyn.mod_options(JDyn.Occbin(mm))
        @test mo.obc_cubature_undecided_period_tolerance == 0.03 && mo.obc_cubature_undecided_run_start == 5000 && mo.obc_cubature_milp_time_limit == 0.2
    end
end

@testset "integer search inside cubature: defaults and the limit 0 (test_milp_time_limit_zero_skips_the_integer_search)" begin
    # the defaults: regime formulation 0 (skip), LCP formulation 0.1 s
    @test cr_make(:regime).milp_time_limit == 0.0 && cr_make(:lcp).cub.milp_time_limit == 0.1
    @test cr_make(:regime; cubature_milp_time_limit=0.3).milp_time_limit == 0.3 && cr_make(:lcp; cubature_milp_time_limit=0).cub.milp_time_limit == 0.0
    # LCP point: a point the active set and the LP checks leave open is class (c) at once with limit 0; a positive limit restores the integer search
    mb = rho_model("borrcon")
    Sb = randn(MersenneTwister(4), 3, mb.n_exo) .* sqrt.(diag(Matrix(mb.Sigma_e)))' .* 0.1
    h = JDyn.obc_ho(JDyn.Occbin(mb); order=2, horizon=32, check_ahead=32, cubature=true, qmc_level=5, m_diagnostic=false, cubature_milp_time_limit=0, cubature_undecided_min_points=1000)
    @test h.cub.milp_time_limit == 0.0
    h.cub.qlog = Vector{Float64}[]
    quiet() do; JDyn.obc_ho_simulate(h, Sb[1:1, :]); end
    q = h.cub.qlog[1]
    P = h.R * h.xi
    p = nothing
    for j in 1:size(P, 2)
        pj = q .+ P[:, j]
        all(>=(0), view(pj, 1:h.nT)) && continue
        y, cls = JDyn._cub_classify(h, pj)
        if cls == :b
            p = pj
            break
        end
    end
    @test p !== nothing
    @test JDyn._cub_classify(h, p) == (nothing, :b)                          # the LP proof is unchanged
    h.cub.lp_head = FeasibleLP(); h.cub.lp_full = FeasibleLP()
    n0 = get(h.stats, :milp, 0)
    @test JDyn._cub_classify(h, p) == (nothing, :c) && get(h.stats, :milp, 0) == n0     # skipped
    h.cub.milp_time_limit = 10.0
    @test JDyn._cub_classify(h, p) == (nothing, :b) && get(h.stats, :milp, 0) > n0       # a positive limit restores the integer search
end
