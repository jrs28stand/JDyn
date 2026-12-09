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
