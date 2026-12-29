# Fields of options_ that MATLAB lines set are honoured or refused, never ignored: src/option_fields.jl.
using Test, Random, Logging
import JDyn
using JDyn: DYNARE_OPTION_FIELDS, UNREAD_OPTION_FIELDS, _UNREAD_OPTIONS, classify_option_field

@testset "options_ fields set by MATLAB lines" begin
    @testset "the table" begin
        @test all(f -> f in DYNARE_OPTION_FIELDS, keys(UNREAD_OPTION_FIELDS))     # every entry is a field of Dynare 7.2
        @test sum(length(split(fs)) for (_, _, fs) in _UNREAD_OPTIONS) == length(UNREAD_OPTION_FIELDS)     # none classified twice
        @test Set(c for (c, _) in values(UNREAD_OPTION_FIELDS)) == Set([:display, :noeffect, :refused])
        @test classify_option_field("ep.stochastic.order") === nothing
        @test classify_option_field("occbin.simul.periodic_solution") === nothing      # read, though Dynare lists no default
        @test classify_option_field("mom.anything")[1] === :unknown
        @test classify_option_field("solveopt.TolXConstraint")[1] === :noeffect         # solvopt reads it for constraints, which Dynare never gives it
        @test classify_option_field("simpsa.COOL_RATE") === nothing
        @test classify_option_field("cmaes.Resume")[1] === :refused
        @test classify_option_field("newrat.maxiter") === nothing
        @test classify_option_field("nomodelsummary")[1] === :display
        @test classify_option_field("noconstant")[1] === :noeffect
        @test classify_option_field("no_such_field")[1] === :unknown
    end

    d = mktempdir()
    # junk: orders 2 and 3 need a forward-looking equation
    model(lines, cmd="stoch_simul(order=1,irf=0,nograph);") = """var y junk; varexo e;
        parameters rho; rho=0.9;
        model; y=rho*y(-1)+e; junk=0.9*junk(+1); end;
        shocks; var e; stderr 0.01; end;
        $lines
        $cmd
        """
    function run(lines, cmd...)
        write(joinpath(d, "m.mod"), model(lines, cmd...))
        Random.seed!(1)
        JDyn.dynare(joinpath(d, "m.mod"); display=false)
    end
    refusal(lines) = try run(lines); "" catch e; e isa JDyn.ModelError ? e.msg : rethrow() end
    warned(ws, field) = filter(w -> occursin("options_.$field ", w) || occursin("options_.$field:", w), collect(ws.model.warned))

    @testset "refused" begin
        for (line, field) in ("options_.cmaes.Resume = 1;" => "cmaes.Resume", "options_.trend_coeffs = 1;" => "trend_coeffs",
                              "options_.ramsey_policy = 1;" => "ramsey_policy",
                              "o = options_; o.solveopt.minimizer_indicator = -2; options_ = o;" => "solveopt.minimizer_indicator")
            msg = refusal(line)
            @test occursin("options_.$field is set by a MATLAB line", msg)
        end
    end
    @testset "warned" begin
        ws = run("options_.nomodelsummary = 1; options_.noconstant = 1; options_.no_such_field = 3;\noptions_.particle.status = 1;")
        @test occursin("printing only", only(warned(ws, "nomodelsummary")))
        @test occursin("sets it itself", only(warned(ws, "noconstant")))
        @test occursin("neither Dynare", only(warned(ws, "no_such_field")))
        @test length(warned(ws, "particle.status")) == 1
        # a value written over a struct of settings sets none of them
        ws = run("options_.particle.resampling.status = 'systematic';")
        @test occursin("does not set", only(warned(ws, "particle.resampling.status")))
    end
    @testset "unchanged" begin
        for lines in ("options_.simpsa.COOL_RATE = options_.simpsa.COOL_RATE;",                         # the value it had
                      "old = options_; options_.qz_criterium = 1.001; options_ = old;",              # a saved copy restored
                      "o = options_; o.order = 1; options_ = o;",                                    # a whole-struct copy
                      "options_.ramsey_policy = 0;",                                                 # off stays off
                      "options_.qz_criterium = 1+1e-6;")                                             # a field JDyn reads
            ws = run(lines)
            @test !any(w -> occursin("MATLAB code in the .mod file: options_.", w), ws.model.warned)
        end
    end

    @testset "honoured: the same result as the statement's option" begin
        x = zeros(80)
        Random.seed!(3)
        for t in 2:80
            x[t] = 0.7x[t-1] + 0.01randn()
        end
        write(joinpath(d, "data.m"), "y = [" * join(x, "; ") * "];\n")
        est(lines, opts, shocks="") = run(lines, """varobs y; $shocks
            estimated_params; rho, 0.5, 0.01, 0.99; stderr e, 0.02, 0.001, 1; end;
            estimation(datafile=data, nograph, $opts);""")
        base = est("", "mode_compute=4").oo_.mle_mode.parameters.rho
        by_option = est("", "mode_compute=4, conditional_likelihood").oo_.mle_mode.parameters.rho
        by_line = est("options_.conditional_likelihood.status = 1;", "mode_compute=4").oo_.mle_mode.parameters.rho
        @test by_line == by_option && by_line != base
        by_option = est("", "mode_compute=4, optim=('NumgradEpsilon',1e-2)").oo_.mle_mode.parameters.rho
        by_line = est("options_.gradient_epsilon = 1e-2;", "mode_compute=4").oo_.mle_mode.parameters.rho
        @test by_line == by_option && by_line != base
        llik(ws) = ws.oo_.likelihood_at_initial_parameters
        pf = "order=2, mode_compute=0, mh_replic=0, cova_compute=0"
        me = "shocks; var y; stderr 0.005; end;"                                   # a particle filter needs measurement error
        dbg = "options_.debug = 1;"                                                # with it oo_ holds the initial likelihood
        few = llik(est(dbg, "$pf, number_of_particles=50", me))
        @test llik(est("$dbg options_.particle.number_of_particles = 50;", pf, me)) == few
        @test llik(est(dbg, pf, me)) != few
    end
end

# Every field that acts from a MATLAB line: the line gives what the statement's option (or the optim key, or the particle filter's
# own option) gives, and that is not what the default gives.
@testset "options_ fields honoured: evidence that each acts" begin
    d = mktempdir()
    x, z = zeros(60), 0.0
    Random.seed!(3)
    for t in 2:60
        x[t] = 0.7x[t-1] + 0.01randn()
    end
    write(joinpath(d, "data.m"), "y = [" * join(x, "; ") * "];\n")
    function run(text)
        write(joinpath(d, "m.mod"), text)
        Random.seed!(1)
        with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                JDyn.dynare(joinpath(d, "m.mod"); display=false)
            end
        end
    end
    ar1(lines, cmd; prior=false) = run("""var y junk; varexo e; parameters rho; rho=0.5;
        model; y=rho*y(-1)+e; junk=0.9*junk(+1); end;
        shocks; var e; stderr 0.02; end;
        varobs y;
        $lines
        estimated_params;
        $(prior ? "rho, beta_pdf, 0.5, 0.2; stderr e, inv_gamma_pdf, 0.02, 2;" : "rho, 0.5, 0.01, 0.99; stderr e, 0.02, 0.001, 1;")
        end;
        $cmd""")
    "The line and the reference give the same, and not what the default gives."
    function acts(line, ref, default)
        @test line == ref
        @test line != default
    end

    @testset "optimiser settings (dynare_minimize_objective.m: options_ first, then optim)" begin
        function mode(mc, lines, optim)
            opt = isempty(optim) ? "" : ", optim=(" * join(("'$k',$v" for (k, v) in optim), ",") * ")"
            prior = mc == 6                              # gmhmaxlik's first jumps come from the priors
            ws = ar1(lines, "estimation(datafile=data, nograph, mode_compute=$mc, cova_compute=0, mh_replic=0$opt);"; prior=prior)
            r = prior ? ws.oo_.posterior_mode : ws.oo_.mle_mode
            [r.parameters.rho, r.shocks_std.e]
        end
        # mode_compute => (the keys that keep the run short, [(field, value in the line, optim key, another value)])
        cases = [
            2 => (["MaxIter" => 200, "ns" => 2, "nt" => 2], [("saopt.MaxIter", 60, "MaxIter", 90), ("saopt.rt", 0.5, "rt", 0.9),
                  ("saopt.initial_step_length", 0.1, "initial_step_length", 0.3)]),
            4 => (Pair{String,Any}[], [("csminwel.maxiter", 1, "MaxIter", 2), ("csminwel.tolerance.f", 10, "TolFun", 1),
                  ("gradient_method", 3, "NumgradAlgorithm", 2)]),
            5 => (Pair{String,Any}[], [("newrat.maxiter", 1, "MaxIter", 2), ("newrat.tolerance.f", 10, "TolFun", 1e-8),
                  ("newrat.tolerance.gstep", 10, "TolGstep", 0.5)]),
            6 => (["NumberOfMh" => 2, "ncov-mh" => 200, "nscale-mh" => 200, "nclimb-mh" => 200],
                  [("gmhmaxlik.iterations", 1, "NumberOfMh", 3), ("gmhmaxlik.nclimb", 50, "nclimb-mh", 100), ("gmhmaxlik.number", 100, "ncov-mh", 150)]),
            8 => (Pair{String,Any}[], [("simplex.maxiter", 5, "MaxIter", 9), ("simplex.maxfcall", 12, "MaxFunEvals", 20),
                  ("simplex.delta_factor", 0.5, "InitialSimplexSize", 0.2)]),
            9 => (Pair{String,Any}[], [("cmaes.MaxIter", 3, "MaxIter", 5), ("cmaes.TolFun", 10, "TolFun", 1e-3),
                  ("cmaes.MaxFunEvals", 20, "MaxFunEvals", 40)]),
            10 => (Pair{String,Any}[], [("simpsa.MAX_ITER_TOTAL", 3, "MaxIter", 6), ("simpsa.MAX_FUN_EVALS", 40, "MaxFunEvals", 60),
                   ("simpsa.TEMP_END", 100, "EndTemperature", 10)]),
            101 => (Pair{String,Any}[], [("solveopt.MaxIter", 2, "MaxIter", 4), ("solveopt.TolX", 1, "TolX", 0.1),
                    ("solveopt.SpaceDilation", 5, "SpaceDilation", 3)])]
        for (mc, (base, keys_)) in cases
            for (field, v, key, other) in keys_
                @testset "mode_compute=$mc options_.$field" begin
                    short = filter(p -> p.first != key, base)
                    default = mode(mc, "", base)
                    line = "options_.$field = $v;"
                    acts(mode(mc, line, short), mode(mc, "", [short; key => v]), default)
                    @test mode(mc, line, [short; key => other]) == mode(mc, "", [short; key => other])     # optim wins
                end
            end
        end
    end

    @testset "optimiser settings reach osr and pac.estimate.nls" begin
        function osr(lines, optim)
            opt = isempty(optim) ? "" : ", optim=($optim)"
            ws = run("""var pi y i; varexo e u;
                parameters gp gy; gp=1.5; gy=0.5;
                model(linear); y=0.8*y(-1)-0.2*(i-pi(+1))+e; pi=0.99*pi(+1)+0.1*y+u; i=gp*pi+gy*y; end;
                shocks; var e; stderr 0.01; var u; stderr 0.01; end;
                optim_weights; pi 1; y 1; i 0.5; end;
                osr_params gp gy;
                $lines
                osr(order=1, irf=0, nograph, nomoments$opt);""")
            ws.M_.params
        end
        acts(osr("options_.csminwel.maxiter = 1;", ""), osr("", "'MaxIter',1"), osr("", ""))
        src = read(joinpath(@__DIR__, "ref_parity2", "oo", "pe_t19g.mod"), String)
        call = "pac.estimate.nls('zpac', eparams, edata, 2005Q1:2005Q1+200, 'csminwel');"
        @test occursin(call, src)
        pac(lines, c) = run(replace(src, call => lines * "\n" * c)).M_.params
        for (algo, field) in ("csminwel" => "csminwel.maxiter", "simplex" => "simplex.maxiter")
            c = replace(call, "csminwel" => algo)
            acts(pac("options_.$field = 2;", c), pac("", replace(c, ");" => ", 'MaxIter', 2);")), pac("", c))
        end
    end

    @testset "estimation" begin
        # the preprocessor writes the parameter derivatives for an identification statement or the estimation option only
        ml(lines, opts) = ar1(lines, "estimation(datafile=data, nograph, mode_compute=4$opts);\n" *
                                     "if 0\nestimation(datafile=data, analytic_derivation);\nend;")
        at(ws) = [ws.oo_.mle_mode.parameters.rho, ws.oo_.mle_mode.shocks_std.e]
        default = at(ml("", ""))
        acts(at(ml("options_.analytic_derivation = 1;", "")), at(ml("", ", analytic_derivation")), default)
        mh(lines, opts) = ar1(lines, "estimation(datafile=data, nograph, mode_compute=4, mh_replic=40, mh_nblocks=1$opts);"; prior=true)
        pm(ws) = [ws.oo_.posterior_mean.parameters.rho, ws.oo_.posterior_mean.shocks_std.e]
        default = pm(mh("", ""))
        acts(pm(mh("options_.MCMC_jumping_covariance = 'identity_matrix';", "")), pm(mh("", ", MCMC_jumping_covariance=identity_matrix")), default)
        tuned = pm(mh("", ", mh_tune_jscale"))
        acts(pm(mh("options_.mh_tune_jscale.status = 1;", "")), tuned, default)
        acts(pm(mh("options_.mh_tune_jscale.target = 0.6;", ", mh_tune_jscale")), pm(mh("", ", mh_tune_jscale=0.6")), tuned)
        acts(pm(mh("options_.mh_tune_jscale.guess = 3;", ", mh_tune_jscale")), pm(mh("", ", mh_tune_jscale, mh_tune_guess=3")), tuned)
        moments(lines, opts) = sort(String.(collect(keys(mh(lines, ", moments_varendo$opts").oo_.PosteriorTheoreticalMoments.dsge.covariance.Mean))))
        acts(moments("options_.endo_vars_for_moment_computations_in_estimation = 'only_observed_variables';", ""),
             moments("", ", consider_only_observed"), moments("", ""))
    end

    @testset "particle filter" begin
        me = "shocks; var y; stderr 0.005; end;"
        function llik(lines, opts="")
            run("""var y junk; varexo e; parameters rho; rho=0.7;
                model; y=rho*y(-1)+2*y(-1)^2+e; junk=0.9*junk(+1); end;
                shocks; var e; stderr 0.02; end; $me
                varobs y; options_.debug = 1; $lines
                estimated_params; rho, 0.7, 0.01, 0.99; end;
                estimation(datafile=data, nograph, order=2, mode_compute=0, mh_replic=0, cova_compute=0, number_of_particles=60$opts);""").oo_.likelihood_at_initial_parameters
        end
        set(field, v) = "options_.particle.$field = $v;"
        pfo(k, v) = ", particle_filter_options=('$k', $v)"
        default = llik("")
        acts(llik(set("pruning", 1)), llik("", pfo("pruning", "true")), default)
        acts(llik("options_.particle.particle_filter_options = '''pruning'',true';"), llik("", pfo("pruning", "true")), default)
        acts(llik(set("filter_algorithm", "'apf'")), llik("", ", filter_algorithm=apf"), default)
        acts(llik(set("initialization", 2)), llik("", ", nonlinear_filter_initialization=2"), default)
        three = ", nonlinear_filter_initialization=3"
        acts(llik(set("initial_state_prior_std", 0.3), three), llik("", three * pfo("initial_state_prior_std", 0.3)), llik("", three))
        # the threshold matters with generic resampling only (systematic, the default, resamples every period)
        generic = ", resampling=generic"
        acts(llik(set("resampling.threshold", 0.01), generic), llik("", generic * ", resampling_threshold=0.01"), llik("", generic))
        nlkf = ", filter_algorithm=nlkf"
        for (k, v) in ("alpha" => 0.7, "beta" => 0.5, "kappa" => 3)
            acts(llik(set("unscented.$k", v), nlkf), llik("", nlkf * pfo("unscented_$k", v)), llik("", nlkf))
        end
        gmf = ", filter_algorithm=gmf"
        acts(llik(set("mixture_state_variables", 2), gmf), llik("", gmf * pfo("mixture_state_variables", 2)), llik("", gmf))
        refusal(lines) = try llik(lines, gmf); "" catch e; sprint(showerror, e) end
        @test occursin("structural shocks are not implemented", refusal(set("mixture_structural_shocks", 3)))
    end

    @testset "calib_smoother" begin
        file(lines, opts="") = """var y z; varexo e u; parameters rho; rho=0.95;
            model(linear); y=rho*y(-1)+0.3*z(-1)+e; z=0.5*z(-1)+u; end;
            shocks; var e; stderr 0.02; var u; stderr 0.01; end;
            heteroskedastic_shocks; var e; periods 20:30; scales 5; end;
            shocks; var y; stderr 0.01; end;
            varobs y; $lines
            calib_smoother(datafile=data$opts);"""
        sm(ws) = vec(ws.oo_.SmoothedShocks.e)
        line(l) = sm(run(file(l)))
        "The same smoother with the option given to the Julia call."
        function api(; kw...)
            ws = run(file(""))
            with_logger(NullLogger()) do
                JDyn.calib_smoother!(ws; datafile="data", kw...)
            end
            sm(ws)
        end
        default = line("")
        acts(line("options_.heteroskedastic_filter = 1;"), sm(run(file("", ", heteroskedastic_filter"))), default)
        # the square-root solver gives the default's numbers here, but it needs a positive definite Q: a shock of variance 0 shows it runs
        zero(l) = try run(replace(file(l), "var u; stderr 0.01;" => "var u; stderr 0;")); "" catch e; sprint(showerror, e) end
        @test occursin("lyapunov=square_root_solver", zero("options_.lyapunov_srs = 1;")) && zero("") == ""
        acts(line("options_.lyapunov_fp = 1;"), api(lyapunov_fp=true), default)
        # doubling converges to the default's solution: a loose tolerance shows that both fields act
        loose = line("options_.lyapunov_db = 1; options_.lyapunov_doubling_tol = 0.1;")
        acts(loose, api(lyapunov_db=true, lyapunov_doubling_tol=0.1), default)
        @test loose != line("options_.lyapunov_doubling_tol = 0.1;")          # the tolerance alone selects nothing
        acts(line("options_.lyapunov_fp = 1; options_.lyapunov_fixed_point_tol = 0.001;"), api(lyapunov_fp=true, lyapunov_fixed_point_tol=0.001),
             line("options_.lyapunov_fp = 1;"))
    end

    @testset "evaluate_planner_objective: ramsey.periods and ramsey.drop" begin
        function welfare(lines, opts)
            ws = run("""var y x; varexo e; parameters b; b=0.95;
                model; y=b*y(+1)+x+e+0.1*y^2; end;
                planner_objective -0.5*(y^2+x^2);
                ramsey_model(planner_discount=0.95);
                shocks; var e; stderr 0.05; end;
                stoch_simul(order=3, irf=0, nograph);
                $lines
                evaluate_planner_objective$opts;""")
            ws.oo_.planner_objective_value.unconditional
        end
        default = welfare("", "")
        acts(welfare("options_.ramsey.periods = 200;", ""), welfare("", "(periods=200)"), default)
        acts(welfare("options_.ramsey.drop = 20;", ""), welfare("", "(drop=20)"), default)
    end
end

# A line that writes the seed field draws nothing differently (Dynare 7.2 under Octave: the same randn after it); set_dynare_seed does.
@testset "options_.DynareRandomStreams.seed set by a line" begin
    d = mktempdir()
    function draws(lines)
        write(joinpath(d, "m.mod"), """var y; varexo e; model(linear); y=0.9*y(-1)+e; end; shocks; var e; stderr 0.01; end;
            $lines
            stoch_simul(order=1, irf=0, periods=200, nograph, nomoments);""")
        ws = with_logger(NullLogger()) do
            redirect_stdout(devnull) do
                JDyn.dynare(joinpath(d, "m.mod"); display=false)
            end
        end
        ws, vec(ws.oo_.endo_simul)
    end
    _, base = draws("")
    ws, written = draws("options_.DynareRandomStreams.seed = 5;")
    @test written == base && ws.options_.DynareRandomStreams.seed == 5
    @test any(w -> occursin("does not reseed", w), ws.model.warned)
    @test draws("set_dynare_seed(5);")[2] != base
    @test draws("options_.DynareRandomStreams.seed = 5;\nset_dynare_seed('reset');")[2] == draws("set_dynare_seed(5);")[2]
    @test JDyn._ws_seed(ws) == 5                                  # the chains are seeded from the field
    ws.options_.DynareRandomStreams.seed = 7.0                            # an edit from Julia still reseeds
    @test JDyn._ws_seed(ws) == 7
end
