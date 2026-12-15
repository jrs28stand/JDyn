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
    try
        Logging.with_logger(Logging.NullLogger()) do
            cd(d) do
                JDyn.dynare(joinpath(d, "fs_r6.mod"); random=:octave, replicate_dynare_bugs=true)
            end
        end
    finally
        JDyn.set_octave_exact!(old); JDyn.JDynCore._OBJ_TRACE[] = nothing
    end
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
    m = JDyn.load(joinpath(@__DIR__, "data", "r6", "ss1", "nofix.mod"))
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
    run(f) = Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(joinpath(d, f); random=:octave)
        end
    end
    e = try; run("osr.mod"); nothing; catch err; err; end
    @test e isa JDyn.BlanchardKahnError && occursin("indeterminacy", e.msg)       # JDyn's own text for Dynare's info 4
    @test run("osrn.mod") !== nothing
end
