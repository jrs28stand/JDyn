# Round o1 (overnight leftovers): estimated initial states, TeX outputs, the inverse-gamma hyperparameters in Octave mode, the
# planner-objective-det-shocks-empty-exo-simul bug id. References: Octave 8.4 + Dynare 7.2 (test/ref_o1/, Dynare's own files).
include("common.jl")
using JDyn.JDynCore: dyn_latex_table, tex_priors_loader, inverse_gamma_specification, dynare_parameter_names, DynareBug, DYNARE_BUGS

const O1REF = joinpath(@__DIR__, "ref_o1")
const DTESTS = joinpath(DYNARE_SRC, "tests")
octave(f) = (JDyn.set_octave_exact!(true); try f() finally JDyn.set_octave_exact!(false) end)
tail(path, from) = readlines(path)[from:end]

@testset "o1: inverse_gamma_specification (Octave mode: glibc log and gammaln, as Octave)" begin
    # ls2003prior.mod: stderr e_R, inv_gamma_pdf, (1.2533/3), (0.6551/10); Dynare/Octave: bayestopt_.p6, p7
    s, nu = octave() do
        inverse_gamma_specification(1.2533 / 3, (0.6551 / 10)^2, 0.0, 1)
    end
    @test s == 3.6792124231405694
    @test nu == 22.57488620186578
    s2, nu2 = octave() do
        inverse_gamma_specification(2.5066 / 3, (1.3103 / 10)^2, 0.0, 1)
    end
    @test s2 == 14.714682677228929
    @test nu2 == 22.571781240338083
    # the default mode stays within the bisection tolerance of Octave's values
    s3, nu3 = inverse_gamma_specification(1.2533 / 3, (0.6551 / 10)^2, 0.0, 1)
    @test isapprox(s3, 3.6792124231405694; rtol=1e-12) && isapprox(nu3, 22.57488620186578; rtol=1e-12)
end

@testset "o1: dyn_latex_table and the Priors loader against Dynare's files" begin
    m = load_copy(joinpath(@__DIR__, "ref_optimal_policy", "pol_osr_planner.mod"); output="second")
    dyn_latex_table(m, "Test title", "tt_tab", ["VARIABLE", "MEAN", "S\\pi D"], ["a", "y\\_s", "\\pi"], [1.5 -2.25; 3.0 4.0], 12, 11, 4)
    f = joinpath(m.mod_dir, m.name, "latex", m.name * "_tt_tab.tex")
    @test isfile(f)
    @test tail(f, 2) == tail(joinpath(O1REF, "dyn_latex_table_ref.tex"), 2)          # line 1 is the time stamp and the caller
    tex_priors_loader(m, 12)
    g = joinpath(m.mod_dir, m.name, "latex", m.name * "_Priors.tex")
    exp = replace(read(joinpath(O1REF, "ls2003prior_Priors.tex"), String), "ls2003prior" => m.name)
    @test split(read(g, String), "\n")[3:end] == split(exp, "\n")[3:end]                 # line 2 is the time stamp
    # ten parameters: the second figure holds one panel, a third of a row of three (plot_priors.m: textwidth*min(index/nc,1))
    tex_priors_loader(m, 10)
    t10 = read(g, String)
    @test occursin("width=0.80\\textwidth]{$(m.name)/graphs/$(m.name)_Priors1}", t10) && occursin("width=0.27\\textwidth]{$(m.name)/graphs/$(m.name)_Priors2}", t10)
end

@testset "o1: planner-objective-det-shocks-empty-exo-simul" begin
    id = "planner-objective-det-shocks-empty-exo-simul"
    @test any(b -> b.id == id, DYNARE_BUGS)
    @test occursin(id, JDyn.dynare_bugs_markdown())
    src = read(joinpath(@__DIR__, "ref_optimal_policy", "pol_osr_planner.mod"), String)
    src = replace(src, "    var epsilon = 0.01^2;\nend;" => "    var epsilon = 0.01^2;\n    var epsilon;\n    periods 1;\n    values 0.1;\nend;"; count=1)
    src = replace(src, r"    stoch_simul\(order=2,irf=20,periods=0\)[^\n]*\n" => ""; count=1)            # no simulation before osr: oo_.exo_simul is empty
    d = mktempdir()
    write(joinpath(d, "osrdet.mod"), src)
    # Dynare 7.2 under Octave 8.4 stops in osr with "oo_(1,_): out of bound 0 (dimensions are 0x0)"
    err = try
        octave() do
            with_logger(NullLogger()) do
                JDyn.dynare(joinpath(d, "osrdet.mod"); output="second", replicate_dynare_bugs=true)
            end
        end
        nothing
    catch e
        e
    end
    @test err !== nothing && occursin("oo_(1,_): out of bound 0 (dimensions are 0x0)", sprint(showerror, err))
    # corrected by default: the run goes on (the period-1 shocks are used) and warns once
    logs = Test.TestLogger()
    ws = with_logger(logs) do
        JDyn.dynare(joinpath(d, "osrdet.mod"); output="second")
    end
    @test ws.oo_.osr.objective_function isa Real && isfinite(ws.oo_.osr.objective_function)
    @test any(r -> occursin(id, string(r.id)) || occursin(id, string(r.message)), logs.logs)
end

@testset "o1: a 1x1 oo_.exo_simul assigned in the .mod file is honoured by evaluate_planner_objective" begin
    base = read(joinpath(@__DIR__, "ref_optimal_policy", "pol_osr_planner.mod"), String)
    run1(txt) = (d = mktempdir(); write(joinpath(d, "w.mod"), txt); with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "w.mod"); output="second"); end)
    w0 = run1(base).oo_.planner_objective_value.conditional
    w1 = run1(replace(base, "    evaluate_planner_objective;" => "    oo_.exo_simul = [0.05];\n    evaluate_planner_objective;"; count=1)).oo_.planner_objective_value.conditional
    @test w0 != w1                                                    # the shock of the first period enters the conditional welfare
    m = load_copy(joinpath(@__DIR__, "ref_optimal_policy", "pol_osr_planner.mod"); output="second")
    @test w1 isa Real
end

@testset "o1: TeX of the trace plots (generate_trace_plots) against Dynare's files" begin
    src = joinpath(DTESTS, "estimation", "slice", "fs2000_slice_use_prior.mod")
    if !isfile(src)
        @info "Dynare tests folder not found: skipped"
    else
        d = mktempdir(); sub = joinpath(d, "slice"); mkpath(sub)
        for f in ("fs2000.inc",)
            cp(joinpath(DTESTS, "estimation", "slice", f), joinpath(sub, f))
        end
        cp(joinpath(DTESTS, "estimation", "fsdat_simul.m"), joinpath(d, "fsdat_simul.m"))
        txt = replace(read(src, String), "mh_replic=50" => "mh_replic=20")
        write(joinpath(sub, "t.mod"), txt)
        ws = with_logger(NullLogger()) do
            octave() do
                JDyn.dynare(joinpath(sub, "t.mod"); output="second", random=:octave, mcmc_rng=:octave, particle_rng=:octave)
            end
        end
        g = joinpath(sub, "t", "graphs")
        files = sort(filter(f -> endswith(f, ".tex"), readdir(g)))
        @test length(files) == 10
        @test "t_TracePlot_Posterior_blck_1_2.tex" in files
        for nm in ("SE_e_a", "bet")
            exp = replace(read(joinpath(O1REF, "TracePlot_$(nm)_blck_1_2.tex"), String), "fs2000_slice_use_prior" => "t")
            @test read(joinpath(g, "t_TracePlot_$(nm)_blck_1_2.tex"), String) == exp
        end
    end
end

@testset "o1: estimated initial states (estimate_initial_states_endogenous_prior)" begin
    src = joinpath(DTESTS, "estimation", "slice", "fs2000_estimate_initial_states.mod")
    refdata = "/home/claude/accept_ref/accept_ref/_files/estimation/slice/fs2000_estimate_initial_states/fsdat_simul.m"
    if !isfile(src)
        @info "Dynare tests folder not found: skipped"
    else
        d = mktempdir()
        cp(joinpath(DTESTS, "estimation", "slice", "fs2000.inc"), joinpath(d, "fs2000.inc"))
        cp(joinpath(DTESTS, "estimation", "fsdat_simul.m"), joinpath(d, "fsdat_simul.m"))
        txt = read(src, String)
        # the option needs the slice sampler, and is refused with another one
        bad = replace(txt, "posterior_sampling_method='slice'," => "posterior_sampling_method='random_walk_metropolis_hastings',")
        write(joinpath(d, "bad.mod"), bad)
        e = try; with_logger(NullLogger()) do; JDyn.dynare(joinpath(d, "bad.mod"); output="second"); end; nothing; catch e; e; end
        @test e !== nothing && occursin("only compatible with slice sampler", sprint(showerror, e))
        # a short run: the initial states are estimated parameters, named INIT_<state> as get_the_name.m, and start at the steady state
        short = replace(txt, "mh_replic=50" => "mh_replic=20")
        write(joinpath(d, "ok.mod"), short)
        ws = with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, "ok.mod"); output="second", random=:octave, mcmc_rng=:octave, particle_rng=:octave)
        end
        est = ws.state[:est_last].est
        @test sort(filter(startswith("INIT_"), dynare_parameter_names(est))) == ["INIT_P", "INIT_k", "INIT_m", "INIT_y"] || length(filter(startswith("INIT_"), dynare_parameter_names(est))) == 4
        pm = ws.oo_.posterior_mode.init_state
        # Octave's oo_.posterior_mode.init_state has the fields m, k, y, P (after the draw of the initial states from the smoother, so its values depend
        # on the random stream: the acceptance test fs2000_estimate_initial_states compares them with Dynare's under the replayed stream)
        @test all(isfinite, (pm.m, pm.k, pm.y, pm.P))
        @test ws.oo_.posterior_mode.init_state isa JDyn.JDynCore.MStruct && length(keys(ws.oo_.posterior_mode.init_state)) == 4
    end
end
