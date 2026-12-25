# Fields of options_ that MATLAB lines set are honoured or refused, never ignored: src/option_fields.jl.
using Test, Random
import JDyn
using JDyn: DYNARE_OPTION_FIELDS, UNREAD_OPTION_FIELDS, _UNREAD_OPTIONS, classify_option_field

@testset "options_ fields set by MATLAB lines" begin
    @testset "the table" begin
        @test all(f -> f in DYNARE_OPTION_FIELDS, keys(UNREAD_OPTION_FIELDS))     # every entry is a field of Dynare 7.2
        @test sum(length(split(fs)) for (_, _, fs) in _UNREAD_OPTIONS) == length(UNREAD_OPTION_FIELDS)     # none classified twice
        @test Set(c for (c, _) in values(UNREAD_OPTION_FIELDS)) == Set([:display, :noeffect, :refused])
        @test classify_option_field("ep.stochastic.order") === nothing
        @test classify_option_field("occbin.simul.periodic_solution") === nothing      # read, though Dynare lists no default
        @test classify_option_field("mom.anything") === nothing                        # a toolbox whose command is refused
        @test classify_option_field("newrat.maxiter")[1] === :refused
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
        for (line, field) in ("options_.newrat.maxiter = 5;" => "newrat.maxiter", "options_.dataset.nobs = 10;" => "dataset.nobs",
                              "options_.ramsey_policy = 1;" => "ramsey_policy",
                              "o = options_; o.solveopt.TolX = 1e-3; options_ = o;" => "solveopt.TolX")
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
        for lines in ("options_.newrat.maxiter = options_.newrat.maxiter;",                         # the value it had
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
