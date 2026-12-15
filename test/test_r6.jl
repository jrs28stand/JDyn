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
        got = JDyn.dynare_error_message(info; linear=lin == 1, qz_zero_threshold=1e-6, param_names=["alp", "bet", "gam"])
        @test got == want
        n += 1
    end
    @test n == 2002
    @test JDyn.dynare_error_message([8.0, 0]) == "The Jacobian contains NaNs. For more information, use options_.debug."
    @test JDyn.dynare_error_message([8.0]) == "The Jacobian contains NaNs. For more information, use options_.debug."
    @test JDyn.dynare_error_message(20.0) isa String
    @test_throws JDyn.DynareInfoError JDyn.print_info([22.0])
    @test JDyn.print_info([22.0]; noprint=true) === nothing
    @test sprint(showerror, try; JDyn.print_info([22.0]); catch e; e; end) == "The steady state has NaNs or Inf."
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
