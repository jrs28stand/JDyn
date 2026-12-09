# ports5 branch tests
using Test, JDyn, Logging, Random

const P5 = joinpath(@__DIR__, "data", "ports5")
function p5run(rel; kw...)
    d = mktempdir(); cp(P5, d; force=true)
    Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(joinpath(d, rel); kw...)
        end
    end
end

@testset "ramsey_ex_aux: csolve of a user steady-state file is Dynare's csolve.m; the multipliers are Octave's sparse dmsolve (bit for bit)" begin
    if JDyn.ref_available() && JDyn.osparse_available()
        prev = JDyn.octave_exact()
        JDyn.set_octave_exact!(true)
        try
            ws = p5run("ramsey_ex_aux.mod"; random=:octave)
            ss = ws.oo_.dr.ys
            # values logged from Octave 8.4 / Dynare 7.2 (shadow dyn_ramsey_static.m, last call)
            @test ss[2] == 0.9671682100403223                 # c from find_c.m's csolve
            @test ss[12] == -16.80672266658826                # the multipliers, SuiteSparseQR through dmsolve
            @test ss[14] == 0.07589285656531167
            @test ss[20] == 1.0016354847513278
        finally
            JDyn.set_octave_exact!(prev)
        end
    else
        @info "ramsey_ex_aux Octave-mode test skipped (reference LAPACK or SuiteSparse not available)"
    end
end

@testset "oo_.pfwee.controlled_paths_by_period: the periods x periods struct array, empty fields without controlled paths" begin
    ws = p5run("pfwee_empty_cp.mod")
    g = ws.oo_.pfwee.controlled_paths_by_period
    @test size(g) == (7, 7) && g isa Matrix{JDyn.MStruct}
    @test all(e -> all(isempty, (e["exogenize_id"], e["endogenize_id"], e["values"], e["learnt_in"])), g)
end

@testset "mcmc_diagnostics: raftery_lewis(b).parameter_names written without Raftery-Lewis; slice runs the diagnostics below 2000 draws" begin
    names = ["a", "b"]
    mk(T) = JDyn.MCMCResult(randn(Random.MersenneTwister(1), 2, T, 2), randn(2, T), [0.3, 0.3], names, zeros(2, 2), 0.2, trues(2, T))
    cd = JDyn.mcmc_diagnostics(names, mk(2500))
    @test cd.geweke !== nothing && cd.raftery_lewis == [Dict("parameter_names" => names), Dict("parameter_names" => names)]
    oo = JDyn.MStruct()
    JDyn.store_convergence!(oo, cd)
    @test collect(keys(oo.convergence.raftery_lewis[1])) == ["parameter_names"]
    @test JDyn.mcmc_diagnostics(names, mk(1500)).geweke === nothing                 # up to 2000 draws: nothing
    @test JDyn.mcmc_diagnostics(names, mk(1500); slice=true).geweke !== nothing     # but not for the slice sampler
    cdr = JDyn.mcmc_diagnostics(names, mk(2500); raftery_lewis=true)
    @test haskey(cdr.raftery_lewis[1], "M_burn")
end
