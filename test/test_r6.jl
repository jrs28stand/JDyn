# Round r6 ("pydyn parity"): (a) estimation-init-logged-steady-state, (b) one evaluation at the start point, (c) Dynare's error messages and
# stop rules, (d) Octave's fsolve.m. Progress log: docs/R6_PROGRESS.md.
using Test, JDyn, Logging

const R6_DATA = joinpath(@__DIR__, "data", "dynare_errors")

@testset "c: get_error_message as data, against Octave 8.4" begin
    # octave84_get_error_message.tsv: gen_error_messages.m run under Octave 8.4 with Dynare 7.2's get_error_message.m, for every code
    # 0..1000 and options_.linear in {0,1}, info = [code 2.5 3.25] (code 8: [8 1 3] with M_.param_names = {alp,bet,gam}), qz_zero_threshold 1e-6
    n = 0
    for l in eachline(joinpath(R6_DATA, "octave84_get_error_message.tsv"))
        f = split(l, '\t'; limit=3)
        startswith(f[1], "x") && continue
        lin, code = parse(Int, f[1]), parse(Int, f[2])
        want = length(f) >= 3 ? replace(f[3], "\\n" => "\n") : ""
        code == 314 && (want = JDyn.JDynCore.dynare_error_message([314.0]); @test occursin("max_rule_size", want))         # JDyn's and pydyn's own code; none in Dynare
        info = code == 8 ? [8.0, 1, 3] : [Float64(code), 2.5, 3.25]
        got = JDyn.JDynCore.dynare_error_message(info; linear=lin == 1, qz_zero_threshold=1e-6, param_names=["alp", "bet", "gam"])
        @test got == want
        n += 1
    end
    @test n == 2002
    @test JDyn.JDynCore.dynare_error_message([8.0, 0]) == "The Jacobian contains NaNs. For more information, use options_.debug."
    @test JDyn.JDynCore.dynare_error_message([8.0]) == "The Jacobian contains NaNs. For more information, use options_.debug."
    @test JDyn.JDynCore.dynare_error_message(20.0) isa String
    @test_throws JDyn.JDynCore.DynareInfoError JDyn.JDynCore.print_info([22.0])
    @test JDyn.JDynCore.print_info([22.0]; noprint=true) === nothing
    @test sprint(showerror, try; JDyn.JDynCore.print_info([22.0]); catch e; e; end) == "The steady state has NaNs or Inf."
end

@testset "b: one evaluation at the start point, Dynare's call sequence (fs2000, csminwel + additional_optimizer_steps=[4])" begin
    # data/r6/evalcount/octave_calls.txt: Octave 8.4 + Dynare 7.2 run of fs_r6.mod with a shadow dsge_likelihood.m
    # (shadow_dsge_likelihood.m, calling a renamed copy of the original) logging the calling function, nargout and xparam1 (%.17g) of every call:
    # 533 calls = initial_estimation_checks (1), csminwel (296), hessian (91), csminwel (53), hessian (91) and the likelihood of the Laplace approximation (1)
    d = mktempdir()
    cp(joinpath(@__DIR__, "data", "r6", "evalcount"), d; force=true)
    oc = readlines(joinpath(d, "octave_calls.txt"))
    ox = [parse.(Float64, split(split(l, "x=")[2])) for l in oc]
    callers = [split(l)[1] for l in oc]
    calls = Vector{Float64}[]
    JDyn.JDynCore._OBJ_TRACE[] = (est, th, r) -> push!(calls, Float64.(th))
    old = JDyn.octave_exact(); JDyn.set_octave_exact!(true)
    ws = try
        Logging.with_logger(Logging.NullLogger()) do
            cd(d) do
                JDyn.dynare(joinpath(d, "fs_r6.mod"); random=:octave, replicate_dynare_bugs=true)
            end
        end
    finally
        JDyn.set_octave_exact!(old); JDyn.JDynCore._OBJ_TRACE[] = nothing
    end
    # oo_.posterior.optimization.optimization_info.stage_<k>: one struct per optimiser stage, none of them the container itself
    # (a closure in results_estimation.jl once made it contain itself: a cyclic oo_ and a stack overflow afterwards)
    oi = ws.oo_.posterior.optimization.optimization_info
    @test sort(collect(keys(oi))) == ["stage_1", "stage_2"]
    @test oi["stage_1"] !== oi && oi["stage_2"] !== oi && oi["stage_1"] !== oi["stage_2"]
    @test callers[1] == "initial_estimation_checks"
    @test length(calls) == length(ox) == 533
    @test all(i -> calls[i] == ox[i], 1:min(length(calls), length(ox)))       # every call at the same point, bit for bit
    # the start point is evaluated twice (the check, then the optimiser's own first call), not three times
    @test count(i -> calls[i] == calls[1], 1:4) == 2
end

@testset "c: initial_estimation_checks stops with Dynare's message unless noprint" begin
    # data/r6/ic2: y = a y(+1) + x, x = rho x(-1) + e, estimated from a = 2 (indeterminacy, info 4). Octave 8.4 / Dynare 7.2 output:
    #   bk.mod : "Error in computing likelihood for initial parameter values" then error: Blanchard & Kahn conditions are not satisfied: indeterminacy.
    #   bkn.mod (options_.noprint = 1): the same line, then "Initial value of the log posterior (or likelihood): -Inf", csminwel's empty xparam1 and an
    #            Octave error (xparam1(1): out of bound 0): the run goes on past the check
    #   ok.mod : a = 0.5 runs through (initial value -103.5854, final value 102.091404)
    d = mktempdir(); cp(joinpath(@__DIR__, "data", "r6", "ic2"), d; force=true)
    run(f) = Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(joinpath(d, f); random=:octave, replicate_dynare_bugs=true)
        end
    end
    msg(f) = try; run(f); "completed"; catch e; sprint(showerror, e); end
    out = mktemp() do path, io
        redirect_stdout(io) do
            @test occursin("Blanchard & Kahn conditions are not satisfied: indeterminacy.", msg("bk.mod"))
        end
        flush(io); read(path, String)
    end
    @test occursin("Error in computing likelihood for initial parameter values", out)
    m2 = msg("bkn.mod")
    @test !occursin("Blanchard & Kahn conditions are not satisfied", m2)          # noprint: no print_info error at the check
    @test m2 != "completed"                                                        # Dynare's run fails later (csminwel's bad initial point)
    @test msg("ok.mod") == "completed"
end

@testset "c: a failed steady-state search is info = [20, resid'*resid] at the returned point" begin
    # data/r6/ss1/nofix.mod: y = 0.9 c(+1) + e, c = y^2 + b with b = 1 has no real steady state. Octave 8.4 / Dynare 7.2,
    # [ys,p,info] = evaluate_steady_state(oo_.steady_state, ..., M_, options_, 1): b = 1: info = [20, 1.01], ys = the initial guess (1, 1);
    # b = 1.5: info = [20, 2.2599999999999998]; get_error_message: "Impossible to find the steady state (the sum of squared residuals of the
    # static equations is 1.0100). Either the model doesn't have a steady state, there are an infinity of steady states, or the guess values are too far from the solution"
    ssd = mktempdir(); cp(joinpath(@__DIR__, "data", "r6", "ss1", "nofix.mod"), joinpath(ssd, "nofix.mod"))
    m = cd(() -> JDyn.load(joinpath(ssd, "nofix.mod")), ssd)
    m.cache[:dynare_driver] = true
    for (b, pen) in ((1.0, 1.01), (1.5, 2.2599999999999998))
        e = try; JDyn.steady_state(m; params=[b]); nothing; catch err; err; end
        @test e isa JDyn.SteadyStateError
        @test e.code == 20
        @test e.penalty == pen
        @test e.msg == JDyn.JDynCore.dynare_error_message([20.0, pen])
        @test startswith(e.msg, "Impossible to find the steady state (the sum of squared residuals of the static equations is $(round(pen; digits=4) == 1.01 ? "1.0100" : "2.2600"))")
    end
end

@testset "c: check reports Blanchard-Kahn failures 3/4 and continues, stops on the other codes" begin
    # data/r6/ic2/chk.mod (a = 2: indeterminacy). Octave 8.4 / Dynare 7.2: EIGENVALUES moduli 0.5 and 0.7, "There are 0 eigenvalue(s) larger than 1
    # in modulus for 1 forward-looking variable(s). The order condition is NOT verified.", the file goes on (`xx = 1;` runs). check.m:
    # `if ~ismember(info(1),[0,2,3,4]) print_info(info, 0, options_)`: every other code stops with its message.
    d = mktempdir(); cp(joinpath(@__DIR__, "data", "r6", "ic2"), d; force=true)
    ws = Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(joinpath(d, "chk.mod"); random=:octave)
        end
    end
    ev = sort(abs.(vec(ComplexF64.(ws.oo_.dr.eigval))))
    @test ev ≈ [0.5, 0.7]
    # codes: the info vector of resol.m
    mk(msg, eig=ComplexF64[0.5]) = JDyn.BlanchardKahnError(msg, 0.3, eig)
    @test JDyn.JDynCore.bk_info_vector(mk("Blanchard-Kahn conditions not satisfied (indeterminacy): 0 unstable roots"))[1] == 4
    @test JDyn.JDynCore.bk_info_vector(mk("Blanchard-Kahn conditions not satisfied (no stable equilibrium): 3 unstable roots"))[1] == 3
    @test JDyn.JDynCore.bk_info_vector(mk("rank condition not satisfied"))[1] == 5
    @test JDyn.JDynCore.bk_info_vector(mk("one of the generalised eigenvalues is close to 0/0 (the model has a singularity: Dynare's error 7)"))[1] == 7
    @test JDyn.JDynCore.bk_info_vector(mk("the Jacobian of the dynamic model contains NaN or Inf"))[1] == 6
    @test JDyn.JDynCore.bk_info_vector(mk("generalised Schur decomposition failed (LAPACK dgges info=3, n=2)"))[1:3] == [2, 3, 2]
end

@testset "c: osr at initial values that cannot be solved (Dynare 7.2 goes on: `if info~=0` on a vector)" begin
    # data/r6/osr: a = 2 (indeterminacy). Octave 8.4 / Dynare 7.2: osr prints "OSR: Initial value of the objective function: 1e+08" (osr/run.m:136
    # tests `if info~=0` where info = [4 pen 0 pen], a vector with a zero, so print_info is not called), optimises the flat objective and the
    # final stoch_simul stops with "Blanchard & Kahn conditions are not satisfied: indeterminacy."; with options_.noprint = 1 the file completes.
    d = mktempdir(); cp(joinpath(@__DIR__, "data", "r6", "osr"), d; force=true)
    run(f; kw...) = Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(joinpath(d, f); random=:octave, kw...)
        end
    end
    # m1: the bug is registered (`osr-initial-check-vector-info`): Dynare's behaviour under replicate_dynare_bugs, the corrected one (print_info stops
    # the run at the failed initial evaluation) by default
    e = try; run("osr.mod"; replicate_dynare_bugs=true); nothing; catch err; err; end
    @test e isa JDyn.BlanchardKahnError && occursin("indeterminacy", e.msg)       # JDyn's own text for Dynare's info 4
    e = try; run("osr.mod"); nothing; catch err; err; end
    @test e isa JDyn.OSRError && occursin("indeterminacy", e.msg)
    @test run("osrn.mod") !== nothing
end

@testset "a: estimation-init-logged-steady-state (calib_smoother, prior, dynare_estimation_init after stoch_simul(loglinear))" begin
    # data/r6/logss, Octave 8.4 / Dynare 7.2 (lsConv_octave.txt: oo_.steady_state, options_.logged_steady_state and the smoothed variables after calib_smoother):
    #   lsNaN  (a = 1 model)       -> error "The steady state has NaNs or Inf." (the guess log(1) = 0)
    #   lsFar2 (a far guess)       -> stoch_simul passes; the solve from the logged guess ends at a root that is not positive: info 26,
    #                                 "The loglinearization of the model cannot be performed, because the steady state is not strictly positive."
    #   lsConv (a converging one)  -> completes, oo_.steady_state = [1.0761132988939022 13.225475910968608 0.60000000280285415], options_.logged_steady_state = 1,
    #                                 smoothed variables in logs (c about 0.183 = log 1.2): calib_smoother inherits options_.loglinear
    #   priNaN/priConv (`prior table;`) and priNaNd/priConvd (a direct dynare_estimation_init call) behave the same way.
    D = joinpath(@__DIR__, "data", "r6", "logss")
    ref = Dict(split(l)[1] => parse.(Float64, split(l)[2:end]) for l in eachline(joinpath(D, "lsConv_octave.txt")))
    function runmod(f; rep)
        d = mktempdir(); cp(D, d; force=true)
        old = JDyn.octave_exact(); JDyn.set_octave_exact!(true)
        try
            Logging.with_logger(Logging.NullLogger()) do
                cd(d) do
                    JDyn.dynare(joinpath(d, f); random=:octave, replicate_dynare_bugs=rep)
                end
            end
        finally
            JDyn.set_octave_exact!(old)
        end
    end
    msg(f; rep) = try; runmod(f; rep=rep); "completed"; catch e; sprint(showerror, e); end
    # replicate_dynare_bugs: Dynare's behaviour
    @test occursin("The steady state has NaNs or Inf.", msg("lsNaN.mod"; rep=true))
    # lsFar2 (Octave: info 26 after the solve from the logged guess wandered to the spurious root [7219 -288760 0]) is not reproduced: the first
    # trust-region block lands on a = 0 and the residuals at k < 0 are complex numbers times exactly 0, which Octave narrows to real
    # (finite) while JDyn's compiled residuals give NaN for a negative base with a fractional exponent. Traced to that evaluation (first
    # divergence: iteration 1 of the second block, xx = [1.76 -70.49 0]); JDyn stops with "Impossible to find the steady state" instead.
    @test occursin("Impossible to find the steady state", msg("lsFar2.mod"; rep=true))
    @test occursin("The steady state has NaNs or Inf.", msg("priNaN.mod"; rep=true))
    @test occursin("The steady state has NaNs or Inf.", msg("priNaNd.mod"; rep=true))
    for f in ("lsConv.mod", "priConv.mod", "priConvd.mod")
        ws = runmod(f; rep=true)
        @test vec(Float64.(ws.oo_.steady_state)) == ref["ss"]              # bit for bit
        @test ws.options_.logged_steady_state == 1                         # the flag stays 1 (Dynare: options_.logged_steady_state = 1 after the command)
    end
    ws = runmod("lsConv.mod"; rep=true)
    for (v, key) in (("c", "smooth_c"), ("k", "smooth_k"), ("a", "smooth_a"))
        got = vec(Float64.(getproperty(ws.oo_.SmoothedVariables, Symbol(v))))
        @test got == ref[key]                                              # in logs, bit for bit (the smoother runs in dr order with Octave's products)
    end
    @test vec(Float64.(ws.oo_.SmoothedShocks.e)) == ref["smooth_e"]
    # corrected (the default): the logged steady state is undone first, so the solves start from the levels and succeed where Dynare stops
    for f in ("lsNaN.mod", "lsFar2.mod", "priNaN.mod", "priNaNd.mod")
        @test msg(f; rep=false) == "completed"
    end
    ws = runmod("lsConv.mod"; rep=false)
    @test ws.options_.logged_steady_state == 0
    # the same steady state as Dynare's solve from the logged guess, each solved only to the solver's residual tolerance (solve_tolf 1.5e-5): 3.6e-4 apart
    @test maximum(abs.(vec(Float64.(ws.oo_.steady_state)) .- ref["ss"])) < 1e-3
    @test maximum(abs.(vec(Float64.(ws.oo_.SmoothedVariables.c)) .- ref["smooth_c"])) < 1e-4    # also smoothed in logs
    @test "estimation-init-logged-steady-state" in JDyn.dynare_bug_ids()
end

@testset "d: fsolve is Octave 8.4's fsolve.m (calls, results, refusals)" begin
    d = joinpath(@__DIR__, "data", "r6", "fsolve")
    run_text(code, dir) = JDyn.mrun(code; directory=dir)
    old = JDyn.octave_exact()
    try
        # 9 problems/option sets; the lines hold iterations, successful iterations, function calls (fcn and finite-difference) and the %.17g values
        JDyn.set_octave_exact!(true)
        v = run_text("global OUTTXT; OUTTXT=''; r6probe(); t=OUTTXT;", d)
        got = [l for l in split(String(v["t"]), '\n') if !isempty(l)]
        ref = readlines(joinpath(d, "octave_probe.txt"))
        @test length(got) == length(ref) == 9
        @test got == ref                                                   # bit for bit, including Updating = on (sin is glibc's)
        # steady-state helpers of Dynare's examples/tests (collard, example3 are the same problem; RBC_MoM's helper with a non-closed form)
        rd = joinpath(d, "real")
        oref = readlines(joinpath(rd, "octave_calls.txt"))
        v1 = run_text("global R6LOG R6N; h = collard_2001_analytical_steady_state_helper(0.36,0.99,0.025,0,2.95); h = collard_2001_analytical_steady_state_helper(0.30,0.96,0.05,0.5,3.5); t=R6LOG;", rd)
        v2 = run_text("global R6LOG R6N; h = example3_steady_state_helper(0.36,0.99,0.025,0,2.95); h = example3_steady_state_helper(0.30,0.96,0.05,0.5,3.5); [N,i] = RBC_MoM_steady_helper(2.5,1.2,1.5,0.99,0.6,0.8,1.5); [N,i] = RBC_MoM_steady_helper(3.5,0.8,2,0.98,0.4,1.1,1.7); [N,i] = RBC_MoM_steady_helper(2.5,1.2,1.5,0.99,0.6,0.8,1.5); t=R6LOG;", rd)
        @test [l for l in split(String(v1["t"]), '\n') if !isempty(l)] == oref[1:2]
        @test [l for l in split(String(v2["t"]), '\n') if !isempty(l)] == oref[3:7]
        # options that fsolve.m does not know are refused, never ignored
        for opt in ("'Algorithm','levenberg-marquardt'", "'MaxFunctionEvaluations',10", "'SpecifyObjectiveGradient',true", "'OptimalityTolerance',1e-8")
            e = try; run_text("x = fsolve(@(x) x^2-4, 1, optimset('Display','off')); o = struct($opt); y = fsolve(@(x) x^2-4, 1, o);", d); nothing; catch err; err; end
            @test e !== nothing
        end
    finally
        JDyn.set_octave_exact!(old)
    end
end

@testset "dynare bugs from pydyn: solvopt-one-parameter, posterior-draw-qz-retry; stoch_simul uses Dynare's texts" begin
    # solvopt-one-parameter: Octave 8.4 / Dynare 7.2 (data/r6/solvopt1/sv.mod: one estimated parameter, mode_compute=101) prints
    # "SolvOpt error:" / "Argument X has to be a row or column vector of dimension > 1." and stops with `'f' undefined near line 1, column 13`
    d = mktempdir(); cp(joinpath(@__DIR__, "data", "r6", "solvopt1"), d; force=true)
    msg(f; rep) = try; cd(() -> Logging.with_logger(Logging.NullLogger()) do
            JDyn.dynare(joinpath(d, f); random=:octave, replicate_dynare_bugs=rep); end, d); "completed"; catch e; sprint(showerror, e); end
    @test occursin("'f' undefined near line 1, column 13", msg("sv.mod"; rep=true))
    @test msg("sv.mod"; rep=false) == "completed"
    @test "solvopt-one-parameter" in JDyn.dynare_bug_ids() && "posterior-draw-qz-retry" in JDyn.dynare_bug_ids()
    # posterior-draw-qz-retry: a draw with indeterminacy (a = 2) at the smoother: Dynare's retry stops with "'endo_steady_state' undefined"
    d2 = mktempdir(); cp(joinpath(@__DIR__, "data", "r6", "ic2"), d2; force=true)
    m = cd(() -> JDyn.load(joinpath(d2, "ok.mod")), d2)
    est = Logging.with_logger(Logging.NullLogger()) do
        JDyn.Estimation(m; datafile=joinpath(d2, "ydata.m"), allow_unsupported=true)
    end
    P = reshape([2.0, 0.7, 1.0], 1, 3)
    run_ps(rep) = try; Logging.with_logger(Logging.NullLogger()) do
            JDyn.posterior_smoother_statistics(est; params=P, smoother=true, replicate_dynare_bugs=rep); end; "completed"; catch e; sprint(showerror, e); end
    @test occursin("'endo_steady_state' undefined", run_ps(true))
    @test occursin("unable to smooth at draw 1", run_ps(false))
    # stoch_simul stops with get_error_message's text (Octave 8.4: "Blanchard & Kahn conditions are not satisfied: indeterminacy.")
    okm = read(joinpath(d2, "ok.mod"), String)
    write(joinpath(d2, "ss.mod"), replace(okm[1:first(findfirst("steady;", okm))-1], "a = 0.5;" => "a = 2;") * "stoch_simul(order=1,nograph);\n")
    e = try; cd(() -> JDyn.dynare(joinpath(d2, "ss.mod"); random=:octave), d2); nothing; catch err; err; end
    @test e !== nothing && occursin("Blanchard & Kahn conditions are not satisfied: indeterminacy.", sprint(showerror, e))
end
