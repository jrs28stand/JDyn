# refusals2 (docs/REFUSALS2_PROGRESS.md): Dynare's simulated_annealing.m (mode_compute=2), simpsa.m (10), solvopt.m (101) and the
# hflag 0/1 branches of mr_hessian.m (newrat with optim Hessian 0/2), each replayed call by call against Dynare 7.2's own code run
# under Octave 8.4 (test/optim/r_*.m, tfun1.m, tobj2.m; the objective records every call it receives), then the estimation options
# and statements added in this branch.
include("common.jl")

const OPTD2 = joinpath(@__DIR__, "optim")

"Run `runner(f)` with `f` recording the points it is called at; return the recorded rows and the result."
function traced2(obj, runner)
    calls = Vector{Vector{Float64}}()
    res = runner(x -> (push!(calls, Float64.(copy(x))); obj(x)))
    reduce(vcat, (c' for c in calls)), res
end
function tfun1(x)
    a = x[2] - x[1] * x[1]; b = 1 - x[1]; c = x[3] - 0.5 * x[2]; d = x[4] - 1
    100 * (a * a) + b * b + 3 * (c * c) + d * d + 0.1 * (((x[1] * x[1] + x[2] * x[2]) + x[3] * x[3]) + x[4] * x[4])
end
function ncommon(calls, ref)
    n = min(size(calls, 1), size(ref, 1))
    k = findfirst(i -> calls[i, :] != ref[i, :], 1:n)
    k === nothing ? n : k - 1
end

@testset "refusals2: Dynare's optimisers replayed against Octave" begin
    lb = [-2.0, -1, -3, -2]; ub = [1.0, 2, 3, 4]; x0 = [0.1, 0.2, 0.3, 0.4]

    @testset "simulated_annealing (mode_compute=2)" begin
        r = matread(joinpath(OPTD2, "sa_ref.mat"))
        opt = Dict{String,Any}(JDyn.SAOPT_DYNARE_DEFAULTS); opt["verbosity"] = 0
        opt["step_length_c"] = 0.1 * ones(4); opt["initial_step_length"] = ones(4)
        calls, res = traced2(tfun1, f -> JDyn.simulated_annealing(f, x0, opt, lb, ub; rng=JDyn.OctaveRNG(0)))
        @test size(calls, 1) == size(r["CALLS"], 1)
        @test ncommon(calls, r["CALLS"]) == size(r["CALLS"], 1)
        @test res[2] == r["fopt"]
        @test res[4] == r["nacc"] && res[5] == r["ntot"] && res[6] == r["noob"]
    end

    @testset "simpsa (mode_compute=10), replicate_dynare_bugs" begin
        r = matread(joinpath(OPTD2, "simpsa_ref.mat"))
        opt = Dict{String,Any}(JDyn.SIMPSA_DEFAULTS); opt["DISPLAY"] = "none"
        calls, res = traced2(tfun1, f -> JDyn.simpsa(f, x0, lb, ub, opt; rng=JDyn.OctaveRNG(0), replicate_dynare_bugs=true))
        @test size(calls, 1) == size(r["CALLS"], 1)
        @test ncommon(calls, r["CALLS"]) == size(r["CALLS"], 1)
        @test res[2] == r["fval"]
        @test res[4].nITERATIONS == r["nITERATIONS"] && res[4].nFUN_EVALS == r["nFUN_EVALS"]
        # without the bug Dynare's multiple contraction recomputes every vertex: the path leaves Dynare's after the first contraction
        calls2, res2 = traced2(tfun1, f -> JDyn.simpsa(f, x0, lb, ub, opt; rng=JDyn.OctaveRNG(0)))
        @test ncommon(calls2, r["CALLS"]) < size(r["CALLS"], 1)
        @test res2[2] < 1.0
    end

    @testset "solvopt (mode_compute=101)" begin
        r = matread(joinpath(OPTD2, "solvopt_ref.mat"))
        calls, res = traced2(tfun1, f -> JDyn.solvopt(f, x0; minimizer_indicator=-1.0, TolX=1e-6, TolFun=1e-6, MaxIter=15000,
                                                      SpaceDilation=2.5, LBGradientStep=1e-11, verbosity=-1))
        @test size(calls, 1) == size(r["CALLS"], 1)
        @test ncommon(calls, r["CALLS"]) == size(r["CALLS"], 1)
        @test res[2] == r["f"]
        @test res[3] == r["exitflag"]
    end

    @testset "mr_hessian hflag 0 and 1" begin
        r = matread(joinpath(OPTD2, "mrh_ref.mat"))
        function tobj2(x)
            ff = [(x[1] - 0.3) * (x[1] - 0.3); 2 * (x[2] + 0.1 * x[1]) * (x[2] + 0.1 * x[1]); (x[3] - x[1] * x[2]) * (x[3] - x[1] * x[2]);
                  0.5 * (x[4] - 1) * (x[4] - 1) * (1 + 0.1 * x[3] * x[3]);
                  (x[1] + x[2] + x[3] + x[4] - 1.5) * (x[1] + x[2] + x[3] + x[4] - 1.5) * 0.2; 1e-3 * (x[1] * x[4]) * (x[1] * x[4])]
            ((((ff[1] + ff[2]) + ff[3]) + ff[4]) + ff[5]) + ff[6], 0, 0.0, ff
        end
        x = [0.31, 0.12, 0.2, 0.9]
        for (hflag, key) in ((0, "h0"), (1, "h1s"))
            hi = JDyn._HessInfo(1e-3 * ones(4), 1e-5, NaN, false)
            hm, gg, _, ihh, hh0, hh1, fc = JDyn._mr_hessian(tobj2, x, 1e8, hflag, 1e-5, hi, -ones(4), 2 * ones(4); prior_std=[0.2, 0.3, Inf, 0.5])
            ref = r[key]
            @test fc == Int(ref["fcount"])
            @test maximum(abs.(gg .- vec(ref["gg"]))) <= 1e-12 * max(1, maximum(abs.(gg)))
            sc = max(1.0, maximum(abs.(ref["ihh"])))
            @test maximum(abs.(ihh .- ref["ihh"])) <= 1e-10 * sc
            sc2 = max(1.0, maximum(abs.(ref["hh_mat0"])))
            @test maximum(abs.(reshape(hm, 4, 4) .- ref["hh_mat0"])) <= 1e-10 * sc2
        end
    end
end

@testset "refusals2: prior_function / posterior_function" begin
    src = (get(ENV, "DYNARE_SRC", "/root/ref/dynare-7.2") * "/tests")
    if isdir(joinpath(src, "prior_posterior_function"))
        d = mktempdir()
        for sub in ("prior_posterior_function", "fs2000")
            cp(joinpath(src, sub), joinpath(d, sub))
        end
        ws = with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, "prior_posterior_function", "fs2000_prior_posterior_function.mod"); random=:octave, mcmc_rng=:octave)
        end
        for f in ("posterior_function_results", "prior_function_results")
            r = ws.oo_[f]
            @test r.shape == (500, 2)
            @test all(x -> x isa Real && isfinite(x), r.items[1:500])          # the mean of the draw
            @test all(x -> x isa AbstractMatrix && size(x) == (1, 15), r.items[501:1000])   # ys' of the 15 variables
        end
    end
end
