# Regimes that the data of a period cannot tell apart (`_lik_beats`, occbin_filter.jl): where only the policy rate is observed and it is at its bound, the likelihood does not
# depend on how long the bound will bind. Several regime sequences solve the model when the relax condition lies above the bind condition; which one the filter takes
# must not hang on the 15th digit, since the states and the likelihood of later periods differ. From a user's model (30 December 2026: 2 log points; here 47).
using Test; include("common.jl")
const TC = JDyn.JDynCore

@testset "ties between regimes" begin
    @test TC._lik_beats(-10.0, -9.0) && !TC._lik_beats(-9.0, -10.0)
    @test !TC._lik_beats(-10.957385458925849, -10.957385458925842) && !TC._lik_beats(-10.957385458925842, -10.957385458925849)
    @test TC._lik_beats(1.0, Inf) && !TC._lik_beats(Inf, 1.0) && !TC._lik_beats(Inf, Inf) && !TC._lik_beats(NaN, 1.0)
    @test TC._lik_argmin([3.0, 1.0 + 1e-14, 1.0]) == 2 && TC._lik_argmin([3.0, 1.0 + 1e-6, 1.0]) == 3 && TC._lik_argmin([Inf, Inf]) == 1 && TC._lik_argmin([NaN, 1.0]) == 1

    data = Matrix{Float64}(matread(joinpath(@__DIR__, "ref_pkf_gap", "octave.mat"))["data"])
    floor_ = minimum(filter(!isnan, data[:, 2]))
    src = read(joinpath(@__DIR__, "ref_occbin", "occest_nkm.mod"), String)
    theta = [100, 2, 0.5, 0.8, 0.8, 0.8, 0.005, 0.005, 0.002]
    data[76:82, :] .= NaN; data[76:82, 2] .= floor_
    old = TC._OCC_FAST[]
    try
        for gap in ("0.003", "0.01"), dir in (mktempdir(),)
            file = joinpath(dir, "ties.mod")
            write(file, replace(src, "relax inomnot > inomlb" => "relax inomnot > inomlb + $gap"))
            v = map((true, false)) do fast
                TC._OCC_FAST[] = fast
                with_logger(NullLogger()) do
                    est = JDyn.Estimation(JDyn.load(file); data=data, nobs=size(data, 1), first_obs=1, mode_compute=0, mh_replic=0)
                    [JDyn.log_posterior(est, theta .* (1 + 1e-10 * i)) for i in 0:7]
                end
            end
            @test maximum(v[1]) - minimum(v[1]) < 1e-4 && maximum(v[2]) - minimum(v[2]) < 1e-4
            @test maximum(abs, v[1] .- v[2]) < 1e-6
        end
    finally
        TC._OCC_FAST[] = old
    end
end
