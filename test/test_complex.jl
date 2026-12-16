# Complex intermediate values at Dynare's checkpoints (round eis, 16 Dec; pydyn's octave_complex.py level): the steady_state_model block and
# its static residuals (evaluate_steady_state_file.m / evaluate_steady_state.m: info 19, 21, 22, 23, 24) and the dynamic Jacobian
# (stochastic_solvers.m: 6, 8, 10), with Octave's complex values, in the default mode and in Octave mode. References: test/ref_complex,
# resol's info(1:2) under Octave 8.4 + Dynare 7.2 (make_ref.m).
using Test; include("common.jl")
using MAT, Logging

const CREF = joinpath(@__DIR__, "ref_complex")
const CJC = JDyn.JDynCore
const COCT = matread(joinpath(CREF, "octave_info.mat"))

"resol's (info(1), info(2)) at the parameters `p`: JDyn's first-order solution, its error codes and penalties."
function jdyn_info(m, p)
    try
        CJC.first_order(m; params=Vector{Float64}(p))
        return (0, 0.0)
    catch e
        e isa CJC.SteadyStateError && return (e.code, e.penalty)
        e isa CJC.BlanchardKahnError && (v = CJC.bk_info_vector(e); return (Int(v[1]), v[2]))
        e isa CJC.LoglinearError && return (26, e.penalty)
        rethrow()
    end
end

@testset "complex values at Dynare's checkpoints ($(oct ? "Octave mode" : "default mode"))" for oct in (true, false)
    prev = CJC.set_octave_exact!(oct)
    try
        for (file, cases, info) in (("cplx1.mod", COCT["cases1"], COCT["info1"]), ("cplx2.mod", COCT["cases2"], COCT["info2"]))
            m = load_copy(joinpath(CREF, file))
            for k in axes(cases, 1)
                code, pen = jdyn_info(m, cases[k, :])
                @test code == Int(info[k, 1])
                # info(2): residuals'*residuals (19), the squared imaginary parts (21, 6), 0 for complex parameters (23); Octave's arithmetic
                # is reproduced operation by operation (src/octave_mode.jl), so the values are equal
                if code in (19, 21, 6, 23)
                    @test pen == info[k, 2]
                end
            end
        end
    finally
        CJC.set_octave_exact!(prev)
    end
end
