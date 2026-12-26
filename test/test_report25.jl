# A user's report of 25 December 2026 (docs/OCCBIN_ESTIMATION.md): options set by MATLAB lines in the Julia API, the k-order library, documentation strings.
using JDyn, Test, Logging
const JR = JDyn.JDynCore

const NKM25 = read(joinpath(@__DIR__, "ref_occbin", "occest_nkm.mod"), String)
function nkm25(before, setup, after)
    f = joinpath(mktempdir(), "nkm.mod")
    write(f, replace(NKM25, "occbin_setup(likelihood_piecewise_kalman_filter);" => "$before\noccbin_setup(likelihood_piecewise_kalman_filter$setup);\n$after"))
    lg = Test.TestLogger(respect_maxlog=false)
    m = with_logger(() -> JDyn.load(f), lg)
    e = with_logger(() -> JDyn.Estimation(m; data=0.01 .* sin.((1:40) .* (1:3)'), nobs=40, first_obs=1, mode_compute=0, mh_replic=0), lg)
    m, e, e.options["occbin"], [string(r.message) for r in lg.logs if r.level >= Logging.Warn]
end

@testset "options_ lines read by Estimation(m) after load" begin
    lines = "options_.occbin.likelihood.brute_force_regime_guess = false;\noptions_.occbin.likelihood.check_ahead_periods = 77;\n" *
            "options_.occbin.likelihood.maxit = 9;\noptions_.kalman_tol = 1e-9;\noptions_.occbin.simul.maxit = 44;"
    m, e, o, _ = nkm25(lines, ", likelihood_maxit=22", "")
    @test o["likelihood.brute_force_regime_guess"] === false && o["likelihood.check_ahead_periods"] == 77
    @test o["likelihood.maxit"] == 22                       # the later occbin_setup wins
    @test e.options["kalman_tol"] == 1e-9
    @test with_logger(() -> JR.mod_options(JR.Occbin(m)), NullLogger()).maxit == 44
    m, e, o, _ = nkm25("", ", likelihood_maxit=22", "options_.occbin.likelihood.maxit = 9;")
    @test o["likelihood.maxit"] == 9                        # and here the later line
    @test with_logger(() -> JDyn.Estimation(m; data=zeros(40, 3), nobs=40, first_obs=1, mode_compute=0, mh_replic=0, occbin=Dict("likelihood_maxit" => 5)),
                      NullLogger()).options["occbin"]["likelihood.maxit"] == 5
    _, _, o, w = nkm25("", "", "options_.occbin.likelihood.periodic_solution = true;\noptions_.ACES_solver = true;")
    @test o["likelihood.periodic_solution"] === true
    @test any(contains("likelihood_periodic_solution = true"), w)
    @test any(contains("options_.ACES_solver"), w)
    _, _, o, w = nkm25("", "", "")
    @test !any(contains("MATLAB lines of the .mod file that Estimation"), w)
end

@testset "a k-order library that cannot be opened is passed over" begin
    lib, path = JR._korder_lib[], JR._korder_path[]
    bad = joinpath(mktempdir(), "libjdyn_korder." * JR.Libdl.dlext)
    write(bad, "no library")
    JR._korder_lib[] = C_NULL
    try
        got = withenv(() -> JR.korder_library(), "JDYN_KORDER_LIB" => bad)
        @test got != bad && isfile(got)
        @test_throws Exception JR.korder_library(bad)       # the file that the caller asked for
    finally
        JR._korder_lib[], JR._korder_path[] = lib, path
    end
end

# Julia 1.13 stops at a documentation string before an assignment such as `TABLE["x"] = ...`, which 1.12 accepts
@testset "documentation strings stand before what can be documented" begin
    root = dirname(@__DIR__)
    bad = String[]
    documentable(t) = !(t isa Expr && t.head === :(=)) || t.args[1] isa Symbol || (t.args[1] isa Expr && t.args[1].head in (:call, :where, :(::), :curly, :tuple))
    function walk(x, f)
        x isa Expr || return
        if x.head === :macrocall && occursin("@doc", string(x.args[1]))
            documentable(x.args[end]) || push!(bad, "$f: $(first(string(x.args[end]), 60))")
        else
            foreach(a -> walk(a, f), x.args)
        end
    end
    for sub in ("JDynCore/src", "src", "ext", "JDynWarm/src"), (d, _, fs) in walkdir(joinpath(root, sub)), f in fs
        endswith(f, ".jl") && walk(Meta.parseall(read(joinpath(d, f), String); filename=f), f)
    end
    @test isempty(bad)
    isempty(bad) || foreach(println, bad)
end

@testset "repaired JSON keeps whole numbers" begin
    # Dynare's JSON of shock_paths blocks is invalid and gets repaired; a bare Inf (sensitivity(threshold_redform=[0 Inf])) must not turn the file's integers into decimals
    f = joinpath(mktempdir(), "modfile.json")
    write(f, """{"a": 1, "b": [0, Inf], "c": {"d": [-Inf , 2.5]}, "g": [1, 2], "s": "Inf, x", "period2" :"end""}""")
    r = JDyn.JDynCore._read_modfile_json_text(f)
    @test r["a"] === 1 && r["g"][1] === 1
    @test r["b"] == [0, Inf] && r["c"]["d"] == [-Inf, 2.5] && r["s"] == "Inf, x"
end

@testset "Dynare's particle steps run where Dynare reads them" begin
    # options_.occbin.filter.init_periods_using_particles = true in the file: read by the piecewise Kalman filter's likelihood only
    d = mktempdir(); f = cp(joinpath(@__DIR__, "obc", "est", "bf_ppf.mod"), joinpath(d, "bf_ppf.mod"))
    m = with_logger(() -> JDyn.load(f), NullLogger())
    mk(o) = with_logger(() -> JDyn.Estimation(m; data=zeros(20, 2), nobs=20, first_obs=1, mode_compute=0, mh_replic=0, occbin=o), NullLogger())
    @test JDyn.JDynCore._ppf_requested(JDyn.JDynCore.occbin_options(mk(Dict{String,Any}())))                    # (test_occbin_ppf.jl)
    @test mk(Dict{String,Any}("likelihood_inversion_filter" => true)) isa JDyn.Estimation
    @test mk(Dict{String,Any}("filter.init_periods_using_particles" => false)) isa JDyn.Estimation
end
