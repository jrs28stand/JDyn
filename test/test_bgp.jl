# The balanced growth path package (matlab/+bgp/write.m) against Dynare 7.2 under Octave 8.4 (references from pydyn's tests/data/bgp):
# the generated bgpfun's F and J at a given point and the run of fsolve on it, bit for bit in Octave mode.
using JDyn, Test

const _BGP = joinpath(@__DIR__, "ref_bgp")
_bgp_ref(name) = JDyn.JDynCore.mat_read(joinpath(_BGP, name, "octave.mat"))["oo_"]["bgp"]

function _bgp_run(name, dir; kw...)
    cp(joinpath(_BGP, name, "$name.mod"), joinpath(dir, "$name.mod"); force=true)
    dynare(joinpath(dir, "$name.mod"); random=:octave, replicate_dynare_bugs=true, kw...)
end

@testset "bgp" begin
    was = JDyn.octave_exact()
    JDyn.set_octave_exact!(true)
    try
        @testset "$name: Octave's numbers" for name in ("nk", "ramsey", "fs2000", "solow", "back", "fwd", "bp")
            mktempdir() do dir
                ws = _bgp_run(name, dir)
                ref = _bgp_ref(name)
                for f in keys(ref)
                    @test vec(collect(Float64, [getproperty(ws.oo_.bgp, Symbol(f));])) == vec(collect(Float64, [ref[f];]))
                end
                @test startswith(read(joinpath(dir, "+$name", "bgpfun.m"), String), "function [F, JAC] = bgpfun(z)")
            end
        end
    finally
        JDyn.set_octave_exact!(was)
    end
    @testset "$name: the Julia function" for name in ("nk", "back", "fwd", "fs2000")
        mktempdir() do dir
            ws = _bgp_run(name, dir)
            ref = _bgp_ref(name)
            m = ws.model
            n = m.n_endo
            z = vcat(range(0.8, 1.3, n), range(0.99, 1.02, n))
            F, J = JDyn.bgpfun(m, z)
            @test F ≈ vec(ref["F"]) rtol = 1e-10 atol = 1e-12        # ref F, J: Dynare's at this point (parameters with 12 decimals)
            @test J ≈ ref["J"] rtol = 1e-10 atol = 1e-12
        end
    end
end
