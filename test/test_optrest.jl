# Settings of options_ outside estimation and OccBin that JDyn used to refuse: reference values of Dynare 7.2 under Octave 8.4 (pydyn's tests and
# small runs made for JDyn; the .mod files are in test/ref_optrest).
using Test, Logging, LinearAlgebra, SparseArrays, Random
import JDyn, MAT
const J = JDyn.JDynCore
const OPTREST = joinpath(@__DIR__, "ref_optrest")
const OCTAVE_FSOLVE_SS = [1.5306122246872162, 12.755101368290518]             # Octave 8.4's fsolve after 10 iterations

"Run `text` with dynare(): (workspace, what it printed)."
function optrest_run(text; files=(), exact=false, warnings=nothing, kw...)
    d = mktempdir()
    foreach(f -> cp(f, joinpath(d, basename(f))), files)
    write(joinpath(d, "m.mod"), text)
    out = joinpath(d, "out.txt")
    ws = open(out, "w") do io
        redirect_stdout(io) do
            with_logger(warnings === nothing ? NullLogger() : warnings) do
                exact && JDyn.set_octave_exact!(true)
                try
                    exact ? JDyn.dynare(joinpath(d, "m.mod"); display=false, random=:octave, replicate_dynare_bugs=true, kw...) :
                            JDyn.dynare(joinpath(d, "m.mod"); display=false, kw...)
                finally
                    exact && JDyn.set_octave_exact!(false)
                end
            end
        end
    end
    ws, read(out, String)
end
optrest_error(text; kw...) = try optrest_run(text; kw...); "" catch e; e isa InterruptException && rethrow(); sprint(showerror, e) end
printed_numbers(s) = Float64[x for x in (tryparse(Float64, strip(l)) for l in split(s, '\n')) if x !== nothing]

@testset "options_ outside estimation" begin
    ar1(lines, cmd="stoch_simul(order=1,irf=0,nograph);") = "var y; varexo e; parameters rho; rho=0.9;\nmodel; y=rho*y(-1)+e; end;\nshocks; var e; stderr 0.01; end;\n$lines\n$cmd\n"

    @testset "fields without effect in Dynare" begin
        base = optrest_run(ar1(""))[1].oo_.var
        for f in ("global_init_file='a.m'", "irf_matching_file.path='x'", "lmmcp.lb=1", "lmmcp.ub=1", "number_of_observed_variables=3", "obs_nbr=3", "trunc=0.1",
                  "ep.replic_nbr=5", "ep.stochastic.method='a'", "plot_shock_decomp.endo_names=1", "plot_shock_decomp.zfull=1", "options_ident.ar=3")
            ws, _ = optrest_run(ar1("options_.$f;"))
            name = first(split(f, '='))
            @test any(w -> occursin("options_.$name is ignored: Dynare 7.2 never uses", w), ws.model.warned)
            @test ws.oo_.var == base
        end
        # the menus of a figure window set these two: Dynare's plot_shock_decomposition reads them
        @test occursin("private flag", optrest_error(ar1("options_.plot_shock_decomp.expand = 1;")))
    end

    @testset "jacobian_flag = false" begin
        dir = joinpath(OPTREST, "jacobian_flag"); data = joinpath(dir, "es_data.m")
        text(name) = read(joinpath(dir, name), String)
        steady = Dict(0 => [1.1298672136005663, 0.89346033630990562, 2.8450922993374577], 1 => [1.1280828986529203, 0.89722113665367531, 2.8462639086291266],
                      2 => [1.1280828986529203, 0.89722113665367531, 2.8462635403241983], 3 => [1.1280828928415405, 0.89722114906465023, 2.8462639136672907],
                      4 => [1.1280828986529203, 0.89722113665367531, 2.8462635404098138], 6 => [1.1280828986529203, 0.89722113665367531, 2.8462639086291266],
                      9 => [1.1280828986529203, 0.89722113665367531, 2.8462639086291266], 12 => [1.1280828986529203, 0.89722113665367531, 2.8462639086291266])
        for algo in sort!(collect(keys(steady)))
            ys = vec(optrest_run(text("steady.mod") * "steady(solve_algo=$algo);\n")[1].oo_.steady_state)
            # fsolve (0) amplifies the rounding of the QR factorisation; Octave mode has Octave's bits
            @test isapprox(ys, steady[algo]; rtol=algo == 0 ? 1e-8 : 1e-11)
        end
        ys = vec(optrest_run(text("steady.mod") * "steady(solve_algo=0);\n"; exact=true)[1].oo_.steady_state)
        @test isapprox(ys, steady[0]; rtol=1e-8)
        for algo in (7, 8)
            @test occursin("ilu: A must be a sparse square matrix", optrest_error(text("steady.mod") * "steady(solve_algo=$algo);\n"))
        end
        for algo in (13, 14)
            @test occursin("solve_algo=13 needs computed Jacobian", optrest_error(text("steady.mod") * "steady(solve_algo=$algo);\n"))
        end
        blocks = steady[4]
        cases = ["blk.mod" => blocks, "bc.mod" => blocks, "bcb.mod" => blocks,
            "bc6.mod" => [1.1280828918849624, 0.89722115110746981, 2.846263914587754],          # the MEX solver ignores the flag
            "bwd.mod" => [1.2, 1, 1.3233469474502382, 1.3586404443064706, 1.1758637434917076, 1.084461075490232, 1.1691472777532324, 1.0158695543977048,
                          1.1684477463330973, 1.0007964509125127],
            "fwd.mod" => [1.1682914459018778, 0.99662868864847753, 1.3225208839936515, 1.3577458493983041, 1.1734022037094616, 1.0072082217718363, 1.1684610931417254,
                          0.99697884401785219, 1.1682969710607385, 0.99664052236938694, 1.1682915179894173, 0.99662924638804673, 1.1682914459018778, 0.99662868864847753],
            "stst.mod" => [1.1682928964112416, 0.99662585936957493, 0.33203167931801997, 0.67978918836464031],
            "estm.mod" => [1.0001876973826935, 1.0622541598683217, 0.97229933048007466, 1.1682928964112416, 0.99662585936957493]]
        for (name, want) in cases
            got = printed_numbers(optrest_run(text(name); files=(data,))[2])
            @test isapprox(got[end-length(want)+1:end], want; rtol=1e-11)
        end
        @test occursin("needs computed Jacobian", optrest_error(text("fwd13.mod")))
        t = text("fwd.mod")
        t = replace(t[1:first(findfirst("perfect_foresight_setup", t))-1], "periods 1; values 0.5;" => "stderr 0.1;")
        @test occursin("options_.jacobian_flag = false with extended_path", optrest_error(t * "extended_path(periods=3);\n"))
        # gstep(1) is the smallest step of the differences
        a = optrest_run(text("stst.mod"))[1].oo_.dr.ys
        @test a != optrest_run("options_.gstep(1) = 10;\n" * text("stst.mod"))[1].oo_.dr.ys || a != optrest_run(replace(text("stst.mod"), "options_.jacobian_flag = false;" => "options_.jacobian_flag = false; options_.gstep = [10;1];"))[1].oo_.dr.ys
    end

    @testset "solve_randomize_initial_guess = false" begin
        mod(line) = """var c k z; varexo e; parameters a b d; a = 0.33; b = 0.99; d = 0.025;
            model; 1/c = b/c(+1)*(a*exp(z)*k^(a-1) + 1 - d); c + k = exp(z)*k(-1)^a + (1-d)*k(-1); z = 0.9*z(-1)+e; end;
            initval; c = 0; k = 10; end;
            $line
            steady;
            """
        ws, _ = optrest_run(mod(""))
        @test all(isfinite, ws.oo_.steady_state)
        @test !isempty(optrest_error(mod("options_.solve_randomize_initial_guess = false;")))       # Octave: "The steady state has NaNs or Inf."
        # backward models: Dynare's solver stops at a guess that it cannot evaluate
        bwd(line) = "var y; varexo e; model; log(y) = 0.5*log(y(-1)+1) + e; end;\nhistval; y(0) = 0; end;\n$line\nshocks; var e; periods 1; values 0.1; end;\nperfect_foresight_setup(periods=3);\nperfect_foresight_solver;\n"
        @test optrest_run(bwd(""))[1].oo_.deterministic_simulation.status == true
        @test optrest_run(bwd("options_.solve_randomize_initial_guess = false;"))[1].oo_.deterministic_simulation.status == false
    end

    @testset "incomplete LU" begin
        A, R = MAT.matread(joinpath(OPTREST, "ilu0_cases.mat")), MAT.matread(joinpath(OPTREST, "ilu0_octave.mat"))
        for nm in ("a1", "a2", "a3", "tri", "dense", "stack")
            L, U = JDyn.octave_ilu0(sparse(A[nm]))
            @test Matrix(L) == Matrix(R[nm * "_L"]) && Matrix(U) == Matrix(R[nm * "_U"])            # Octave's ilu (A, struct ("type", "nofill")), bit for bit
        end
        text = read(joinpath(OPTREST, "nofill.mod"), String)
        want = parse.(Float64, readlines(joinpath(OPTREST, "nofill.txt")))
        got = printed_numbers(optrest_run(text)[2])
        @test isapprox(got, want; rtol=1e-9)
        for (line, msg) in ("options_.simul.incomplete_lu.type='crout';" => "crout", "options_.simul.incomplete_lu.type='foo';" => "invalid TYPE",
                            "options_.simul.incomplete_lu.milu='row';" => "milu")
            @test occursin(msg, optrest_error(replace(text, "options_.simul.incomplete_lu.type='nofill';" => line)))
        end
        # droptol is honoured: it changes the preconditioner. The path stays the same here: the iteration ends at full precision on this small system
        path(line) = optrest_run(replace(first(split(text, "perfect_foresight_solver(stack_solve_algo=3")), "options_.simul.incomplete_lu.type='nofill';" => line))[1]
        exact, rough = path(""), path("options_.simul.incomplete_lu.droptol=0.5;")
        ilu(ws) = J._line_ilu(ws.model, "simul.incomplete_lu", J.SIMUL_ILU)
        @test ilu(exact) == J.SIMUL_ILU && ilu(rough).droptol == 0.5
        S = sparse(A["stack"]); b = ones(size(S, 1))
        @test norm(S * J._pf_incomplete_lu(S, ilu(exact))(b) - b) < 1e-10 < norm(S * J._pf_incomplete_lu(S, ilu(rough))(b) - b)
        @test isapprox(exact.oo_.endo_simul, rough.oo_.endo_simul; rtol=1e-8)
    end

    @testset "check_jacobian_singularity" begin
        sing = """var y z; varexo e; parameters r; r=0.5;
            model; y=r*y(-1)+0.2*y(+1)^2+z+e; y+z=r*y(-1)+0.2*y(+1)^2+z+e+z; end;
            steady_state_model; y=0; z=0; end;
            shocks(learnt_in=1); var e; periods 1; values 0.2; end;
            perfect_foresight_with_expectation_errors_setup(periods=5);
            perfect_foresight_with_expectation_errors_solver(check_jacobian_singularity);
            """
        full = "var y; varexo e; parameters r; r=0.5;\nmodel; y=r*y(-1)+0.2*y(+1)^2+e; end;\nsteady_state_model; y=0; end;\nshocks; var e; periods 1; values 0.2; end;\n" *
               "perfect_foresight_setup(periods=20);\n"
        want = read(joinpath(OPTREST, "singular.txt"), String)
        got = optrest_run(sing; exact=true)[2]
        @test occursin(want, got)
        line = "sim1:  The Jacobian of the dynamic model has full rank."
        @test occursin(line, optrest_run(full * "perfect_foresight_solver(check_jacobian_singularity);")[2])
        @test occursin(line, optrest_run(full * "options_.simul.check_jacobian_singularity = true;\nperfect_foresight_solver;")[2])
        # jacobian_tolerance: every singular value is below 1e3
        @test occursin("there is 20 collinear", optrest_run(full * "options_.jacobian_tolerance = 1e3;\nperfect_foresight_solver(check_jacobian_singularity);")[2])
        ws, out = optrest_run(full * "perfect_foresight_solver(check_jacobian_singularity, stack_solve_algo=7);")
        @test !occursin(line, out) && any(w -> occursin("only compatible with stack_solve_algo=[0,2,3,8,9,10]", w), ws.model.warned)
    end

    @testset "model_diagnostics" begin
        for name in ("diag_unit_root", "diag_ok", "diag_nan")
            text = read(joinpath(OPTREST, name * ".mod"), String)
            want = read(joinpath(OPTREST, name * ".txt"), String)
            @test occursin(want, optrest_run(text; exact=true)[2])
        end
        @test occursin("Singularity in Static Jacobian", optrest_run("options_.jacobian_tolerance=1e3;\n" * read(joinpath(OPTREST, "diag_ok.mod"), String))[2]) ||
              occursin("Singularity in Static Jacobian", optrest_run(replace(read(joinpath(OPTREST, "diag_ok.mod"), String), "model_diagnostics;" => "options_.jacobian_tolerance=1e3;\nmodel_diagnostics;"))[2])
    end

    @testset "fsolve_options" begin
        mod(opts) = """var c k; varexo x; parameters alph gam delt bet aa; alph=0.5; gam=0.5; delt=0.02; bet=0.05; aa=0.5;
            model; c + k - aa*x*k(-1)^alph - (1-delt)*k(-1); c^(-gam) - (1+bet)^(-1)*(aa*alph*x(+1)*k^(alph-1) + 1 - delt)*c(+1)^(-gam); end;
            initval; x = 1; k = 1; c = 0.1; end;
            steady(solve_algo=0$opts);
            """
        want = vec(optrest_run(mod(", fsolve_options=('AutoScaling','on')"))[1].oo_.steady_state)
        @test isapprox(want[1:2], OCTAVE_FSOLVE_SS; rtol=1e-12)
        @test occursin("mpossible to find the steady state", optrest_error(mod(", fsolve_options=('AutoScaling','on','MaxIter',3)")))      # fsolve stops at 3 iterations
        got = vec(optrest_run(mod(", fsolve_options=('AutoScaling','on','Jacobian','off','FinDiffType','central')"))[1].oo_.steady_state)
        @test got != want && isapprox(got, want; rtol=1e-6)
        line = replace(mod(""), "steady(" => "options_.fsolve_options = '''AutoScaling'',''on''';\nsteady(")
        @test vec(optrest_run(line)[1].oo_.steady_state) == want
        @test occursin("foo", optrest_error(mod(", fsolve_options=('foo',1)")))
        @test occursin("ComplexEqn", optrest_error(mod(", fsolve_options=('ComplexEqn','on')")))
    end

    @testset "simul_replic, partial_information and skewed_kalman options" begin
        # sum of oo_.endo_simul (first replication), of oo_.exo_simul (last one) and of <name>/Output/<name>_simul (all of them)
        for (name, first1, last1, all3) in (("rep_osr", 78.13826427295345, 0.78615263093434173, 98.88035993213603), ("rep_dis", 83.099231389856442, 0.78615263093434173, 102.14351721664744),
                                            ("rep_ram", -588.94630614406697, 0.091037750263590109, -1766.1778589346613))
            ws, out = optrest_run(read(joinpath(OPTREST, name * ".mod"), String); files=(joinpath(OPTREST, "find_c.m"),), exact=true)
            @test isapprox(printed_numbers(out)[end-1:end], [first1, last1]; rtol=1e-11)
            f = joinpath(ws.model.mod_dir, "m", "Output", "m_simul")
            @test isapprox(sum(reinterpret(Float64, read(f))), all3; rtol=1e-11)
        end
        @test occursin("partial information", optrest_error(read(joinpath(OPTREST, "dis_pi.mod"), String)))       # Dynare stops too
        @test isempty(JDyn.JDynCore.refused_options("sensitivity", Dict{String,Any}("skewed_kalman.prune_tol" => 0.1)))
    end

    @testset "fields that the preprocessor writes" begin
        file(name) = read(joinpath(OPTREST, name), String)
        nums(text; kw...) = printed_numbers(optrest_run(text; kw...)[2])
        got = nums(file("hom.mod"))
        @test isapprox(got[end-3:end], [1.5536162532882121, 0.2, 1, 3]; rtol=1e-10)                       # options_.homotopy_values
        block = replace(file("hom.mod"), r"options_.homotopy_values.*\n" => "homotopy_setup; a, 0.2; x, 0.5, 3; end;\n", r"options_.homotopy_from.*\n" => "")
        @test nums(block)[end-3:end] == got[end-3:end]
        @test occursin("incorrect variable types", optrest_error(replace(file("hom.mod"), "[4 1 NaN" => "[3 1 NaN")))
        # initial_period: the dates of an extended path
        ep(line) = """var y; varexo e; parameters r; r=0.5; model; y=r*y(-1)+0.2*y(+1)^2+e; end; steady_state_model; y=0; end;
            shocks; var e; stderr 0.1; end;
            $line
            extended_path(periods=4);
            """
        first_date(ws) = (d = ws.vars["Simulated_time_series"].dates; (d.freq, d.time[1]))
        @test first_date(optrest_run(ep("options_.initial_period = dates('1990Q3');"))[1]) == JDyn.JDynCore.string2date("1990Q3")
        @test first_date(optrest_run(ep("set_time(1990Q3);"))[1]) == JDyn.JDynCore.string2date("1990Q3")
        @test first_date(optrest_run(ep(""))[1]) == (1, 1.0)
        data = joinpath(OPTREST, "data_ar.m")
        @test isapprox(nums(file("ucal.mod"); files=(data,))[end], -174.65072484845058; rtol=1e-10)
        @test !isapprox(nums(replace(file("ucal.mod"), "options_.use_calibration_initialization = 1;" => ""); files=(data,))[end], -174.65072484845058; rtol=1e-6)
        for (line, word) in ("nk = 3" => "filter_step_ahead", "trend_coeffs = {'0'}" => "observation_trends", "varobs_id = 1" => "varobs", "initval_file = 1" => "initval_file",
                             "discretionary_policy = 1" => "discretionary_policy", "ramsey_policy = 1" => "ramsey_model")
            @test occursin(word, optrest_error(ar1("options_.$line;")))
        end
        # restrictions on the impulse responses, as the irf_calibration block writes them
        rest = replace(file("ucal.mod"), "options_.debug = 1;" => "options_.endogenous_prior_restrictions.irf = {'y', 'e', 1, [0.5 0.9]};", r"fprintf.*" => "")
        @test occursin("restriction", lowercase(optrest_error(rest; files=(data,))))
    end
end
