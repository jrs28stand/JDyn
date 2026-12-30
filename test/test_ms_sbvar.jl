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
        @test occursin("1.4999999999999998", text)                    # 0.6 / (1 - 0.6)
        @test occursin("//== Controlling states variables for variance ==//\n1 \n1 \n", text)
        @test_throws Exception core._ms_restrict!(core.MsChain([2.0, 2.0], :all, :all, nothing), [(1, 2, 0.5)])
        @test_throws "numbered 1 to 2" core._ms_restrict!(core.MsChain([2.0, 2.0], :all, :all, nothing), [(4, 1, 0)])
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

# ====================================================================== Dynare's faults, corrected and reproduced (Jacob's rulings of 29 December 2026)
const MS_CHAIN2 = "markov_switching(chain=1,number_of_regimes=2,duration=3);\n"
const MS_VAR2 = "svar(variances, chain=1);\n"
const MS_VARS = "var Y Pie R; varobs Y Pie R;\nsvar_identification; upper_cholesky; end;\n"
const MS_EST = "ms_estimation(datafile=msdata,freq=4,initial_year=1959,final_year=1975,nlags=1,max_repeated_optimization_runs=0,max_number_of_stages=0," *
               "convergence_ending_value=1e-2);\n"
const MS_BASE = MS_VARS * MS_CHAIN2 * MS_VAR2 * "set_dynare_seed(3);\n"
const MS_SHOWN = JDyn.JDynCore.Figure[]                                              # the figures of the last run with display=true
JDyn.JDynCore._DISPLAY_HOOK[] = f -> push!(MS_SHOWN, f)
"`f()` with the ids of the `ms-` bugs it warns about and the other warnings."
function ms_ids(f)
    JDyn.reset_dynare_bug_warnings!()
    l = Test.TestLogger(min_level=Logging.Warn)
    v = with_logger(() -> redirect_stdout(f, devnull), l)
    v, unique(String[r.kwargs[:dynare_bug] for r in l.logs if r.group == :dynare_bug && startswith(r.kwargs[:dynare_bug], "ms-")]),
    String[string(r.message) for r in l.logs if r.group != :dynare_bug]
end
"A .mod file with this text next to Dynare's data: workspace, ids, other warnings, folder."
function ms_text(text; data=nothing, kw...)
    d = mktempdir()
    data === nothing ? cp(joinpath(MSB, "msdata.m"), joinpath(d, "msdata.m")) : write(joinpath(d, "msdata.m"), data)
    write(joinpath(d, "m.mod"), text)
    empty!(MS_SHOWN)
    ws, ids, notes = ms_ids(() -> dynare(joinpath(d, "m.mod"); kw...))
    ws, ids, notes, d
end
"A command on `ws` with Dynare's faults (`rep`) or without."
function ms_go(ws, rep, name, args...; kw...)
    ws.model.matlab_options["replicate_dynare_bugs"] = rep
    ms_ids(() -> ms_command!(ws, name, args...; kw...))[2]
end

@testset "ms-sbvar: restrictions, check and figures of sbvar in the order of the data" begin
    block = "svar_identification;\nexclusion lag 0;\nequation 1, Pie, Y;\nequation 2, Y;\nexclusion lag 1;\nequation 3, R;\nend;\n"
    function a0(var; kw...)
        ws, _, _, _ = ms_text("var $var; varobs Y Pie R;\n" * block; kw...)
        out, ids, _ = ms_ids(() -> sbvar!(ws; datafile="msdata", freq=4, initial_year=1959, nlags=1))
        out["A0hat"], out["Fhat"], ids
    end
    good, same, theirs = a0("R Pie Y"), a0("Y Pie R"), a0("R Pie Y"; replicate_dynare_bugs=true)
    @test (abs.(good[1][:, 1]) .> 1e-12) == [false, false, true] && good[3] == ["ms-restrictions-variable-order"]        # rows Y, Pie, R
    @test good[1] ≈ same[1] rtol = 1e-6
    @test good[2] ≈ same[2] rtol = 1e-6
    @test isempty(same[3]) && abs(good[2][3, 3]) < 1e-12 && abs(theirs[2][3, 3]) > 1e-12                                   # lag 1 of R in equation 3
    @test (abs.(theirs[1][:, 1]) .> 1e-12) == [true, false, false] && theirs[3] == ["ms-restrictions-variable-order"]
    check = MS_BASE * "svar_global_identification_check;\n"
    @test ms_text(check)[2] == ["ms-check-with-cholesky"]
    @test_throws "cannot be indexed with {" ms_text(check; replicate_dynare_bugs=true)
    text = MS_VARS * "sbvar(datafile=msdata,freq=4,initial_year=1959,nlags=1,indxgforehat=0);\n"
    for rep in (false, true)
        _, ids, _, _ = ms_text(text; replicate_dynare_bugs=rep, display=true)
        @test count(f -> f.name == "sbvar_forecast", MS_SHOWN) == rep && length(MS_SHOWN) == 4 + rep && "ms-forecast-figure-switch" in ids
    end
end

@testset "ms-sbvar: figures of the variance decomposition" begin
    core = JDyn.JDynCore
    ws = ms_text(MS_VARS)[1]
    names = ["v$i" for i in 1:9]
    append!(empty!(ws.model.varobs), names)
    area() = core._ms_area_figures(ws, fill(1 / 9, 3, 81), "VD", "m")
    @test ms_ids(area)[2] == ["ms-variance-colours"]
    looks(n) = core.palette_looks(ws, ["v$i" for i in 1:n]; base=core._MS_COLOURS)
    @test first.(looks(9))[1:8] == core._MS_COLOURS && allunique(first.(looks(9))) && all(allunique(looks(n)) for n in (12, 22, 30))
    ws.model.matlab_options["replicate_dynare_bugs"] = true
    @test_throws "out of bound 8" ms_ids(area)
end

"The headings of the last figure shown."
ms_titles() = [p.title for p in last(MS_SHOWN).panels]

@testset "ms-sbvar: the prebuilt programs" begin
    core = JDyn.JDynCore
    if Sys.islinux() && Sys.ARCH === :x86_64
        meta = core.Artifacts.artifact_meta("msbvar", core._ARTIFACTS_TOML)
        @test meta !== nothing && meta["lazy"] === true && endswith(only(meta["download"])["url"], "/raw/binaries/msbvar-7.2-1-x86_64-linux-gnu.tar.gz")
        h = Base.SHA1(meta["git-tree-sha1"])
        if core.Artifacts.artifact_exists(h)                                          # downloaded before: it is there and starts
            p = joinpath(core._artifact_folder("msbvar", ""), core._MS_COMMAND)
            @test Sys.isexecutable(p)
            @test occursin("Unable to open", read(pipeline(ignorestatus(`$p -estimate -ft nothing`); stderr=devnull), String))
        end
    end
    @test core._artifact_folder("no-such-artifact", "") === nothing
end

if msb_programs()
@testset "ms-sbvar: the commands corrected" begin
    core = JDyn.JDynCore
    Qof(ws) = round.(ws.oo_.ms.Q; digits=3)
    @testset "log densities, tags and centre of ms_compute_mdd" begin
        src = read(joinpath(MSB, "msdata.m"), String)
        big = replace(src, r"(?<![\w.])-?\d+\.\d+(?:[eE][-+]?\d+)?" => s -> string(100 * parse(Float64, s)))
        sim = "ms_simulation(mh_replic=250,adaptive_mh_draws=300);\n"
        ws, ids, _, d = ms_text(MS_BASE * MS_EST * sim * "ms_compute_mdd(proposal_draws=500);\n"; data=big, replicate_dynare_bugs=true)
        file(t) = core._ms_log_densities(read(joinpath(d, "mdd_t3_$t.out"), String))
        @test ws.oo_.ms.mueller_log_mdd == -1 && !haskey(ws.oo_.ms, "maxparams") && ids == ["ms-mdd-negative"]
        first_ = file("m")
        @test first_[1] < -1
        @test sort(ms_go(ws, true, "ms_compute_mdd"; proposal_draws=500, use_mean_center=true)) == ["ms-mdd-negative", "ms-mean-center-ignored", "ms-oo-replaced"]
        @test file("m") == first_                                                      # no effect
        ids = ms_go(ws, true, "ms_compute_mdd"; proposal_draws=500, output_file_tag="new")
        @test !isfile(joinpath(d, "mdd_t3_new.out")) && !haskey(ws.oo_.ms, "mueller_log_mdd") && issubset(["ms-mdd-output-tag", "ms-oo-replaced"], ids)
        ids = ms_go(ws, false, "ms_compute_mdd"; proposal_draws=500, output_file_tag="new")
        @test issubset(["ms-mdd-output-tag", "ms-mdd-negative"], ids) && file("new") == first_ && ws.oo_.ms.mueller_log_mdd == first_[1]
        @test length(ws.oo_.ms.maxparams) > 5
        ids = ms_go(ws, false, "ms_compute_mdd"; proposal_draws=500, use_mean_center=true)
        @test "ms-mean-center-ignored" in ids && "ms-oo-replaced" in ids && file("m") != first_ && isapprox(file("m")[1], first_[1]; atol=5)
        kept = ws.oo_.ms.mueller_log_mdd
        ms_go(ws, false, "ms_compute_probabilities")
        @test ws.oo_.ms.mueller_log_mdd == kept
        # a new estimation: the log densities of the earlier one go, as in Dynare, without a warning
        @test !("ms-oo-replaced" in ms_go(ws, false, "ms_estimation"; datafile="msdata", freq=4, initial_year=1959, final_year=1975, nlags=1, max_repeated_optimization_runs=0,
                                          max_number_of_stages=0, convergence_ending_value=1e-2))
        @test !haskey(ws.oo_.ms, "mueller_log_mdd") && !haskey(ws.oo_.ms, "bridged_log_mdd") && length(ws.oo_.ms.maxparams) > 5 && !isempty(ws.oo_.ms.A0)
        ms_go(ws, false, "ms_simulation"; mh_replic=250, adaptive_mh_draws=300)
        ms_go(ws, false, "ms_compute_mdd"; proposal_draws=500)
        @test haskey(ws.oo_.ms, "mueller_log_mdd")
        ms_go(ws, true, "ms_compute_probabilities")
        @test !haskey(ws.oo_.ms, "mueller_log_mdd") && !haskey(ws.oo_.ms, "maxparams")
        # the draws of another tag
        ms_go(ws, false, "ms_simulation"; mh_replic=40, adaptive_mh_draws=300, output_file_tag="few")
        irf(rep; kw...) = (ids = ms_go(ws, rep, "ms_irf"; horizon=2, parameter_uncertainty=true, median=1, kw...);
                           (read(joinpath(d, "m", "IRF", "ir_percentiles_ergodic_m.out"), String), "ms-simulation-tag-ignored" in ids))
        plain, few = irf(false), irf(false; simulation_file_tag="few")
        @test !plain[2] && few[2] && few[1] != plain[1]
        @test irf(true; simulation_file_tag="few") == (plain[1], true)
        cp(joinpath(d, "simulation_few.out"), joinpath(d, "simulation_m.out"); force=true)
        @test irf(false)[1] == few[1]
        # the data rows of ms_forecast
        fc(rep) = (ids = ms_go(ws, rep, "ms_forecast"; horizon=3, data_obs_nbr=2, shock_draws=100);
                   (matread(joinpath(d, "m", "Forecast", "forecast.mat"))["forecast_data"], "ms-forecast-data-rows" in ids))
        a, b = fc(false), fc(true)
        raw = core._ms_numbers(joinpath(d, "m", "Forecast", "forecasts_percentiles_m.out"))
        @test a[2] && b[2] && size(a[1]) == (3, 5, 3) && size(b[1]) == (3, 3, 3) && size(raw, 1) == 15
        @test all(a[1][k, 1:2, :] ≈ a[1][1, 1:2, :] for k in 2:3) && a[1][1, 5, 1] < a[1][2, 5, 1] < a[1][3, 5, 1]        # data, then percentiles in order
        @test b[1][2, 1, :] == raw[4, :]
    end
    @testset "transition probabilities" begin
        neighbours = [0.8 0.1 0; 0.2 0.8 0.2; 0 0.1 0.8]                            # Q(i,j): from j to i
        tail = "ms_simulation(mh_replic=250,adaptive_mh_draws=300);\nms_compute_mdd(proposal_draws=500);\nms_compute_probabilities;\nms_irf(shock_draws=10,horizon=2);\n"
        function ms(regimes, option="", line="", more=""; kw...)
            ws, ids, notes, d = ms_text(MS_VARS * "markov_switching(chain=1,number_of_regimes=$regimes,duration=3$option);\n" * line * MS_VAR2 * "set_dynare_seed(3);\n" * MS_EST * more; kw...)
            Qof(ws), "ms-transition-restrictions" in ids, count(contains("This is deliberate"), notes), d
        end
        for rep in (false, true)                                                     # without restrictions: the same matrix, on purpose, and one note
            @test ms(3; replicate_dynare_bugs=rep)[1:3] == (neighbours, false, 1)
        end
        Q, bug, notes, d = ms(3, ",restrictions=[[1,3,0],[3,1,0]]", "", tail)          # the manual's example
        @test Q ≈ [2/3 1/6 0; 1/3 2/3 1/3; 0 1/6 2/3] atol = 1e-3
        @test bug && notes == 0
        # the prior mean of staying is that of the declared duration, 1 - 1/3, whatever the number of moves left
        prior = [parse.(Float64, split(l)) for l in split(split(read(joinpath(d, "m_markov_file.dat"), String), "Transition matrix prior for state_variable[1] ==//\n")[2], '\n')[1:3]]
        free = [2, 3, 2]
        @test all(prior[i][i] / (prior[i][i] + free[i] - 1) ≈ 2 / 3 for i in 1:3)
        @test ms(3, ",restrictions=[[1,3,0],[3,1,0]]"; replicate_dynare_bugs=true)[1:2] == (neighbours, true)
        Q = ms(3, ",restrictions=[[1,2,0]]")[1]
        @test Q[2, 1] == 0 && Q[1, 2] > 0 && Q[3, 1] > 0
        Q, bug, notes, _ = ms(3, "", "options_.ms.ms_chain(1).restrictions = {};\n")
        @test all(>(0), Q) && bug && notes == 0
        Q = ms(3, ",restrictions=[[3,1,0],[3,2,0]]", "", tail)[1]
        @test Q[:, 3] == [0, 0, 1] && all(>(0), Q[:, 1:2])
        Q, bug, notes, _ = ms(2)
        @test Q ≈ [2/3 1/3; 1/3 2/3] atol = 1e-3
        @test !bug && notes == 0
        Q, bug, _, _ = ms(2, ",restrictions=[[2,1,0]]")
        @test Q[:, 2] == [0, 1] && bug
        @test_throws "only at 0 or 1" ms(3, ",restrictions=[[1,2,0.3]]")
        @test ms(3, ",restrictions=[[1,2,0.3]]"; replicate_dynare_bugs=true)[1] == neighbours
        @test_throws "numbered 1 to 3" ms(3, "", "options_.ms.ms_chain(1).restrictions = {[4,1,0]};\n")
    end
    @testset "seed, names, lists, regimes and .tex files" begin
        noseed = replace(MS_BASE, "set_dynare_seed(3);\n" => "")
        ws, ids, _, d = ms_text(noseed * MS_EST * "ms_forecast(horizon=2,shock_draws=10);\n")
        out = read(joinpath(d, "m", "Forecast", "forecasts_percentiles_m.out"), String)
        @test ids == ["ms-seed-zero"]
        ms_go(ws, false, "ms_forecast"; horizon=2, shock_draws=10)
        @test read(joinpath(d, "m", "Forecast", "forecasts_percentiles_m.out"), String) == out
        @test ms_go(ws, true, "ms_forecast"; horizon=2, shock_draws=10) == ["ms-seed-zero"]
        @test read(joinpath(d, "m", "Forecast", "forecasts_percentiles_m.out"), String) != out                          # at random
        other = replace(MS_BASE, "var Y Pie R;" => "var R Pie Y;") * MS_EST * "ms_irf(shock_draws=20,horizon=2);\n"
        for (rep, order) in ((false, ["Y", "Pie", "R"]), (true, ["R", "Pie", "Y"]))
            _, ids, _, _ = ms_text(other; replicate_dynare_bugs=rep, display=true)
            @test ms_titles() == ["$v shock from $(order[3])" for v in order] && "ms-labels-variable-order" in ids
        end
        text = MS_BASE * "options_.TeX = 1;\n" * MS_EST * "ms_irf(shock_draws=20,horizon=2) Y;\n"
        ws, ids, _, d = ms_text(text; plots=true, display=true)
        @test ms_titles() == ["Y shock from R"] && issubset(["ms-irf-variable-list", "ms-tex-begin-figure"], ids)
        @test_throws "'var_list' undefined" ms_go(ws, true, "ms_irf", ["Y"]; shock_draws=20, horizon=2)
        dir = joinpath(d, "m", "Output", "Forecast")
        @test "ms-regime-figures-overwritten" in ms_go(ws, false, "ms_forecast"; shock_draws=20, horizon=2, regimes=true)
        @test sort(filter(endswith(".tex"), readdir(dir))) == ["MS-forecast-1-regime-1.tex", "MS-forecast-1-regime-2.tex"]
        tex = read(joinpath(dir, "MS-forecast-1-regime-1.tex"), String)
        @test startswith(tex, "\\begin{figure}") && occursin("\\end{figure}", tex)
        ms_go(ws, true, "ms_forecast"; shock_draws=20, horizon=2, regimes=true)
        @test filter(endswith(".tex"), readdir(dir)) == ["MS-forecast-1.tex"] && startswith(read(joinpath(dir, "MS-forecast-1.tex"), String), "\\centering")
    end
end
end
JDyn.JDynCore._DISPLAY_HOOK[] = nothing
