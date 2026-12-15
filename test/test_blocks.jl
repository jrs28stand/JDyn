# model(block) without bytecode, block by block (src/block_mfile.jl, src/block_compile.jl; docs/BLOCKS_PROGRESS.md).
# References: Dynare 7.2 under Octave 8.4, ramst_block_mfs1 (oo_.endo_simul columns 2, 3, 101, 202; rows c k a b? as the model's endogenous order).
include("common.jl")
using Test, Logging
import JDynCore
const JC = JDynCore

const BLK_REF = Dict(2 => [1.5697416946103793, 13.07311544824676, 0.025015634771732333, 1.0006253908692933, 1.2],
                     3 => [1.5671813899862463, 13.052309922933308, 0.02377971535524274, 0.9511886142097096, 1.0],
                     101 => [1.5306622174899578, 12.75550823417403, 0.00016585509722625162, 0.0066342038890500644, 1.0],
                     202 => [1.530612244897959, 12.755102040816324, 0.0, 0.0, 1.0])
const BLK_MOD = joinpath(@__DIR__, "data", "blocks", "ramst_block_mfs1.mod")

@testset "blocks" begin
    ws = with_logger(NullLogger()) do
        d = mktempdir(); f = joinpath(d, basename(BLK_MOD)); cp(BLK_MOD, f)    # run in a copy: the fixture directory stays clean
        cd(d) do
            JDyn.dynare(f)
        end
    end
    E = ws.oo_.endo_simul
    @testset "path of Dynare's solve_block_decomposed_problem (stack_solve_algo 0)" begin
        for (c, v) in BLK_REF
            @test E[:, c] ≈ v rtol = 1e-9 atol = 1e-12
        end
        @test ws.oo_.deterministic_simulation.status
    end
    m = ws.model
    B = JC.block_functions(m)
    @testset "compiled block functions equal the interpreter's, bit for bit" begin
        n, nx = m.n_endo, m.n_exo
        for kind in (:dynamic, :static), k in sort(collect(keys(kind === :dynamic ? B.blocks : B.sblocks)))
            blocks = kind === :dynamic ? B.blocks : B.sblocks
            nout = blocks[k]["Simulation_Type"] in (1, 2) ? 2 : 4
            y = 0.5 .+ 0.1 .* (1:(kind === :dynamic ? 3n : n)); x = fill(0.3, nx); p = fill(0.4, length(m.params)); ss = fill(0.9, n)
            T = fill(NaN, kind === :dynamic ? B.tmp_nbr : B.stmp_nbr)
            B.compiled[(kind, k)] = nothing
            a = JC._bf_eval(B, kind, k, y, x, p, ss, T, nout)
            delete!(B.compiled, (kind, k))
            b = JC._bf_eval(B, kind, k, y, x, p, ss, T, nout)
            @test B.compiled[(kind, k)] !== nothing
            @test all(reinterpret(UInt64, a[1]) .== reinterpret(UInt64, b[1]))
            @test all(reinterpret(UInt64, a[2]) .== reinterpret(UInt64, b[2]))
            nout == 4 && @test all(reinterpret(UInt64, Matrix(a[4])) .== reinterpret(UInt64, Matrix(b[4]))) && all(reinterpret(UInt64, a[3]) .== reinterpret(UInt64, b[3]))
        end
    end
    @testset "other stack_solve_algo values reach the same path" begin
        for algo in (1, 4, 2)
            txt = replace(read(BLK_MOD, String), "perfect_foresight_solver;" => "perfect_foresight_solver(stack_solve_algo=$algo);")
            d = mktempdir(); f = joinpath(d, "ramst_block_mfs1.mod"); write(f, txt)
            w = with_logger(NullLogger()) do; JDyn.dynare(f); end
            @test w.oo_.endo_simul[:, 101] ≈ BLK_REF[101] rtol = 1e-6
        end
    end
    @testset "refusals" begin
        for algo in (8, 9)
            txt = replace(read(BLK_MOD, String), "perfect_foresight_solver;" => "perfect_foresight_solver(stack_solve_algo=$algo);")
            d = mktempdir(); f = joinpath(d, "ramst_block_mfs1.mod"); write(f, txt)
            @test_throws Exception with_logger(NullLogger()) do; JDyn.dynare(f); end
        end
    end
end
