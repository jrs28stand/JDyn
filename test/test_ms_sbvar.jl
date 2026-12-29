# Markov-switching SBVARs (ms-sbvar toolbox; src/ms_sbvar*.jl). Reference numbers: pydyn on the same files, whose results are bit for bit
# those of Dynare 7.2 under Octave 8.4 (pydyn docs/MS_SBVAR.md). The ms_* commands need Dynare's C programs (deps/msbvar/build.sh);
# without them, and without a Dynare source tree to build them from, that part is skipped.
include("common.jl")
using JDyn: MStruct

const MSB = joinpath(@__DIR__, "ref_ms_sbvar")

function msb_run(name; text=nothing)
    d = mktempdir()
    for f in readdir(MSB)
        cp(joinpath(MSB, f), joinpath(d, f))
    end
    text === nothing || write(joinpath(d, name * ".mod"), text)
    was = JDyn.set_octave_exact!(true)
    try
        ws = with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                dynare(joinpath(d, name * ".mod"); random=:octave, replicate_dynare_bugs=true)
            end
        end
        ws, d
    finally
        JDyn.set_octave_exact!(was)
    end
end

function msb_programs()
    core = JDyn.JDynCore
    have() = try
        core._ms_program(core._MS_COMMAND); core._ms_program(core._MS_INIT); true
    catch
        false
    end
    have() && return true
    src = get(ENV, "JDYN_DYNARE_SRC", "")
    (Sys.isunix() && isdir(src)) || return false
    build = joinpath(pkgdir(core), "deps", "msbvar", "build.sh")
    success(pipeline(`$build $src`; stdout=devnull, stderr=devnull)) && have()
end

@testset "ms-sbvar" begin
    core = JDyn.JDynCore
    @testset "transition restrictions and the Markov file" begin
        c = core.MsChain([2.5, 2.5, 2.5], Int[], :all, nothing)
        core._ms_restrict!(c, [(1, 2, 0), (3, 2, 0)])
        @test c.targets == [[1, 3], [1, 2, 3], [1, 3]]
        text = core._ms_markov_file([core.MsChain([2.5, 2.5], Int[], :all, nothing)], 2, 4)
        @test occursin("1.5000000000000002", text) || occursin("1.5000000000000000", text)
        @test occursin("//== Controlling states variables for variance ==//\n1 \n1 \n", text)
        @test_throws Exception core._ms_restrict!(core.MsChain([2.0, 2.0], :all, :all, nothing), [(1, 2, 0.5)])
    end

    @testset "sbvar" begin
        ws, d = msb_run("chol")
        @test ws.state[:sbvar]["vlogY"] ≈ 1770.8944131772864 rtol = 1e-10
        A0 = ws.state[:sbvar]["A0hat"]
        @test A0 ≈ [138.85984911 -2.99622059 -33.11110576; 0 -95.11763357 -18.91105791; 0 0 123.97074372] rtol = 1e-7
        @test isfile(joinpath(d, "outm.mat")) && isfile(joinpath(d, "outyrqm.prn"))
    end

    @testset "what is refused" begin
        text = read(joinpath(MSB, "chol.mod"), String)
        @test_throws Exception msb_run("chol"; text=replace(text, "nlags=4" => "nlags=4,dummy_obs"))
        @test_throws Exception msb_run("chol"; text=replace(text, "sbvar(" => "options_.ms.free_parameters = 1;\nsbvar("))
    end

    if msb_programs()
        @testset "ms_* commands" begin
            ws, d = msb_run("ms")
            @test ws.oo_.ms.A0 |> size == (3, 3, 2)
            @test sum(ws.oo_.ms.A0) ≈ 873.5106960646631 rtol = 1e-9
            @test sum(matread(joinpath(d, "ms", "IRF", "irf.mat"))["irf_data"]) ≈ 0.3501937848 rtol = 1e-7
            @test sum(matread(joinpath(d, "ms", "Forecast", "forecast.mat"))["forecast_data"]) ≈ 0.516807791 rtol = 1e-7
            @test sum(matread(joinpath(d, "ms", "Variance_Decomposition", "variance_decomposition.mat"))["vd_data"]) ≈ 12.000000852 rtol = 1e-7
            @test occursin("Muller log(mdd) = 1.866098e+03", read(joinpath(d, "mdd_t3_ms.out"), String))
            @test occursin("Bridge log(mdd) = 1.866766e+03", read(joinpath(d, "mdd_t3_ms.out"), String))
        end
    else
        @info "ms-sbvar: Dynare's C programs are not built and there is no Dynare source tree: the ms_* commands are not tested"
    end
end
