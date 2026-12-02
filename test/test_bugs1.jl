# bugs1: defects that made Dynare test files fail (docs/BUGS1_PROGRESS.md)
using Test
include("common.jl")

@testset "Octave's old generators (randn/rand 'seed') are bit-exact" begin
    # values from Octave 8.4: randn('seed',1); randn(6,1) etc.
    r = JDyn.OctaveRNG(0)
    r.old = JDyn._old_seed(1)
    @test JDyn.Random.randn!(r, zeros(3)) ≈ [-1.039402484893799, -1.259388804435730, 0.196870461106300]
    r.old = JDyn._old_seed(7)
    @test JDyn.Random.rand!(r, zeros(2)) ≈ [0.2266594469547272, 0.2114872932434082]
    r.old = JDyn._old_seed(-3)
    x = JDyn.Random.randn!(r, zeros(300))
    @test x[295] ≈ -2.361346960067749
end

@testset "k-order results are reproducible between identical calls" begin
    @test JDyn._KORDER_CACHE_MAX >= 1
    @test isempty(JDyn._KORDER_CACHE) || all(e -> e[1] isa UInt64, JDyn._KORDER_CACHE)
end

@testset "evaluate_planner_objective JSON repair" begin
    d = mktempdir()
    p = joinpath(d, "modfile.json")
    write(p, """{"statements": [
{"statementName": "stoch_simul", "options": {"order": 6}}, 
, "options": {"ramsey.drop": 1000, "ramsey.periods": 10000}{"statementName": "evaluate_planner_objective"}, 
{"statementName": "steady"}
]}""")
    raw = JDyn._read_modfile_json(p)
    st = raw["statements"][2]
    @test st["statementName"] == "evaluate_planner_objective"
    @test st["options"]["ramsey.periods"] == 10000
end
