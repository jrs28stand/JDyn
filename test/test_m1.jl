# Round m1 (methods-audit fixes): wherever Dynare picks a numerical method JDyn runs it, or an approved equivalent with a once-per-run warning,
# or refuses with Dynare's own error. Progress log: docs/M1_PROGRESS.md. References: Octave 8.4 + Dynare 7.2 (test/ref_m1).
using Test, JDyn, Logging
import MAT as M1_MAT

const M1_REF = joinpath(@__DIR__, "ref_m1")
const M1_J = JDyn.JDynCore

"Run `f` with Octave-exact numerics on (restored afterwards)."
function m1_exact(f)
    old = JDyn.octave_exact(); JDyn.set_octave_exact!(true)
    try
        return f()
    finally
        JDyn.set_octave_exact!(old)
    end
end

"Run a .mod text in a temp directory with `extra` files copied from `srcdir`; returns the workspace or the exception."
function m1_run(modtext::AbstractString; files=String[], srcdir=M1_REF, kw...)
    d = mktempdir()
    write(joinpath(d, "m.mod"), modtext)
    for f in files
        cp(joinpath(srcdir, f), joinpath(d, basename(f)); force=true)
    end
    try
        Logging.with_logger(Logging.NullLogger()) do
            cd(d) do
                JDyn.dynare(joinpath(d, "m.mod"); random=:octave, kw...)
            end
        end
    catch e
        e
    end
end

same_bits(a, b) = reinterpret(UInt64, Float64.(vec(a))) == reinterpret(UInt64, Float64.(vec(b)))
errtext(e) = sprint(showerror, e)

@testset "m1: solve_algo dispatch in steady (RBC model, Octave 8.4 references, bit for bit)" begin
    # test/ref_m1/ss/ss_<a>.mod: `steady(solve_algo=a)` from the initval y=1.2 c=0.9 k=10 l=0.35; oct_<a>.txt: oo_.steady_state of Octave 8.4 + Dynare 7.2
    m1_exact() do
        for a in (0, 1, 2, 3, 4, 6, 7, 8, 9, 12, 13, 14)
            r = m1_run(read(joinpath(M1_REF, "ss", "ss_$a.mod"), String))
            @test !(r isa Exception)
            r isa Exception && continue
            ref = parse.(Float64, readlines(joinpath(M1_REF, "ss", "oct_$a.txt")))
            @test same_bits(r.oo_.steady_state, ref)
        end
        # Dynare's errors: dynare_solve (5), evaluate_steady_state (11 under Octave), the range check
        r = m1_run(read(joinpath(M1_REF, "ss", "ss_5.mod"), String))
        @test r isa Exception && occursin("DYNARE_SOLVE: option solve_algo must be one of [0:4,6:14]", errtext(r))
        r = m1_run(read(joinpath(M1_REF, "ss", "ss_11.mod"), String))
        @test r isa Exception && occursin("STEADY: you can't use solve_algo = 11 under Octave", errtext(r))
        r = m1_run(replace(read(joinpath(M1_REF, "ss", "ss_4.mod"), String), "solve_algo=4" => "solve_algo=15"))
        @test r isa Exception
    end
end

@testset "m1: block steady with solve_algo=3 runs csolve (Octave reference)" begin
    # b3.mod: model(block) + steady(solve_algo=3); the result is not the non-block one (1.3504634078510278 against ...081790416 for k's neighbour y)
    m1_exact() do
        r = m1_run(read(joinpath(M1_REF, "b3.mod"), String))
        @test !(r isa Exception)
        r isa Exception || @test same_bits(r.oo_.steady_state, parse.(Float64, readlines(joinpath(M1_REF, "oct_b3.txt"))))
    end
end

@testset "m1: Ramsey steady state follows solve_algo (Octave probe of ramsey_ex_initval)" begin
    # Octave 8.4: 0 1 3 4 6 9 solve; 10 -> error "structure has no member 'lb'"; 11 -> STEADY error under Octave; 5 -> DYNARE_SOLVE error;
    # 7/8 -> "ilu: A must be a sparse square matrix" (the numerical Jacobian is dense)
    m1_exact() do
        for a in (4, 3)
            r = m1_run(read(joinpath(M1_REF, "rp", "rp_$a.mod"), String))
            @test !(r isa Exception)
        end
        for (a, msg) in ((5, "DYNARE_SOLVE: option solve_algo must be one of [0:4,6:14]"), (7, "ilu: A must be a sparse square matrix"),
                         (10, "lb"), (11, "STEADY: you can't use solve_algo = 11 under Octave"))
            r = m1_run(read(joinpath(M1_REF, "rp", "rp_$a.mod"), String))
            @test r isa Exception && occursin(msg, errtext(r))
        end
    end
end

@testset "m1: stack_solve_algo=7 (solve_stacked_problem) against Octave, and Dynare's errors for 4, 5, 8-10" begin
    # pf/pf7_<a>.mod: rbc_det-type model, 200 periods, perfect_foresight_solver(stack_solve_algo=7, solve_algo=a); oct_pf7_<a>.txt: oo_.endo_simul(:)
    m1_exact() do
        for a in (1, 2, 3, 4, 6, 9)
            r = m1_run(read(joinpath(M1_REF, "pf", "pf7_$a.mod"), String))
            @test !(r isa Exception)
            r isa Exception && continue
            @test r.oo_.deterministic_simulation.status == true
            @test same_bits(r.oo_.endo_simul, parse.(Float64, readlines(joinpath(M1_REF, "pf", "oct_pf7_$a.txt"))))
        end
        # solve_algo=0: Octave's fsolve.m on the sparse stacked Jacobian: no Broyden updating, no QR, sparse `\` (UMFPACK) in __dogleg__
        r = m1_run(read(joinpath(M1_REF, "pf", "pf7_0.mod"), String))
        @test !(r isa Exception) && r.oo_.deterministic_simulation.status == true
        r isa Exception || @test same_bits(r.oo_.endo_simul, parse.(Float64, readlines(joinpath(M1_REF, "pf", "oct_pf7_0.txt"))))
        base = read(joinpath(M1_REF, "pf", "pf7_4.mod"), String)
        # solve_algo=10 with stack_solve_algo=7: solve_stacked_problem.m's mixed-complementarity path (lmmcp, infinite bounds); the acceptance test
        # rbc_det_stack_solve_algo_7 runs it. The path agrees with the Newton one to solver accuracy (the Dynare test's tolerance is 1e-8).
        r = m1_run(replace(base, "solve_algo=4" => "solve_algo=10"))
        @test !(r isa Exception) && r.oo_.deterministic_simulation.status == true
        r isa Exception || @test maximum(abs.(vec(r.oo_.endo_simul) .- parse.(Float64, readlines(joinpath(M1_REF, "pf", "oct_pf7_4.txt"))))) < 1e-10
        for a in (4, 5)      # perfect_foresight_solver_core.m: 4 and 5 need the block / bytecode options
            r = m1_run(replace(base, "stack_solve_algo=7" => "stack_solve_algo=$a"))
            @test r isa Exception
        end
        for a in (8, 9, 10)  # ParU / PARDISO: refused, never substituted (Jacob, 8 Dec)
            r = m1_run(replace(base, "stack_solve_algo=7" => "stack_solve_algo=$a"))
            @test r isa Exception && occursin("stack_solve_algo=$a", errtext(r)) && occursin("not ported", errtext(r))
        end
    end
end

@testset "m1: stack_solve_algo=7 with controlled paths (solve_stacked_problem.m's controlled_paths_wrapper) against Octave" begin
    # pf/cp7/cp7.mod: Dynare's tests/deterministic_simulations/ramst_pf_controlled_paths_ssa7.mod (exogenize c, k, y; endogenize x, e_y) with
    # solve_algo=a; octave_cp7.mat: Octave 8.4 + Dynare 7.2 (make_ref.m), oo_.endo_simul and oo_.exo_simul (the endogenized exogenous paths)
    cpdir = joinpath(M1_REF, "pf", "cp7")
    ref = M1_MAT.matread(joinpath(cpdir, "octave_cp7.mat"))
    src = read(joinpath(cpdir, "cp7.mod"), String)
    m1_exact() do
        for a in (0, 1, 2, 3, 4, 9)
            o = ref["cp7_$a"]
            r = m1_run(replace(src, "SOLVE_ALGO" => string(a)))
            if o["status"] < 0                  # Octave stopped: JDyn stops too
                @test r isa Exception
                continue
            end
            @test !(r isa Exception)
            r isa Exception && continue
            @test r.oo_.deterministic_simulation.status == (o["status"] == 1)
            @test same_bits(r.oo_.endo_simul, o["endo_simul"])
            @test same_bits(r.oo_.exo_simul, o["exo_simul"])
        end
    end
    # perfect_foresight_solver_core.m: linear_approximation with stack_solve_algo=7 and controlled paths is Dynare's error, and (as Dynare's
    # driver, whose save comes last) a run that stops writes no <fname>/Output/<fname>_results.mat
    d = mktempdir()
    write(joinpath(d, "cplin.mod"), replace(replace(src, "SOLVE_ALGO" => "4"), "stack_solve_algo=7" => "stack_solve_algo=7, linear_approximation"))
    e = try; Logging.with_logger(Logging.NullLogger()) do; JDyn.dynare(joinpath(d, "cplin.mod")); end; nothing; catch err; err; end
    ol = ref["cp7_lin"]
    @test ol["status"] < 0 && ol["results_mat"] == 0
    @test e !== nothing && occursin(ol["message"], errtext(e))
    @test !isfile(joinpath(d, "cplin", "Output", "cplin_results.mat"))
    # a later file that loads those results stops on Octave's error (ramst_pf_controlled_paths_check.mod reads ..._ssa7_results.mat); JDyn used
    # to skip the statement and the checks after it and report the file as run
    write(joinpath(d, "cpload.mod"), replace(src, "SOLVE_ALGO" => "4") * "\nS7 = load('cplin/Output/cplin_results.mat');\n")
    e = try; Logging.with_logger(Logging.NullLogger()) do; JDyn.dynare(joinpath(d, "cpload.mod")); end; nothing; catch err; err; end
    @test e !== nothing && occursin("load: unable to find file cplin/Output/cplin_results.mat", errtext(e))
end

@testset "m1: fminsearch / fminunc / fmincon from MATLAB code are the Octave ports; lsqnonlin is refused" begin
    code = """
    f = @(x) (1-x(1))^2 + 100*(x(2)-x(1)^2)^2 + 0.5*sin(x(1)*x(2));
    [x, fv, e, o] = fminsearch(f, [-1.2; 1]);               fs1 = [x(:)', fv, e, o.iterations, o.funcCount];
    opt = optimset('TolX', 1e-8, 'TolFun', 1e-9, 'MaxIter', 2000, 'MaxFunEvals', 5000);
    [x, fv, e, o] = fminsearch(f, [-1.2 1], opt);           fs2 = [x(:)', fv, e, o.iterations, o.funcCount];
    [x, fv, e, o] = fminunc(f, [-1.2; 1]);                  fu1 = [x(:)', fv, e, o.iterations, o.successful, o.funcCount];
    opt = optimset('MaxFunEvals', 100000, 'TolFun', 1e-8, 'TolX', 1e-6, 'FinDiffType', 'central');
    [x, fv, e, o] = fminunc(f, [-1.2; 1], opt);             fu2 = [x(:)', fv, e, o.iterations, o.successful, o.funcCount];
    opt = optimset('display', 'off', 'MaxFunEvals', 100000, 'TolFun', 1e-8, 'TolX', 1e-6, 'Algorithm', 'active-set');
    [x, fv, e, o] = fmincon(f, [-1.2; 1], [], [], [], [], [-2; -2], [0.5; 2], [], opt);  fc1 = [x(:)', fv, e, o.niter, o.nobjf];
    [x, fv, e, o] = fmincon(f, [0.3; 0.3], [], [], [], [], [], [], [], opt);             fc2 = [x(:)', fv, e, o.niter, o.nobjf];
    """
    m1_exact() do
        w = JDyn.mrun(code)
        for l in readlines(joinpath(M1_REF, "opt_ref.txt"))     # Octave 8.4 + optim 1.6.2 (opt_cases.m)
            nm, rest = split(l, ' '; limit=2)
            ref = parse.(Float64, split(strip(rest)))
            @test same_bits(M1_J.farr(w[nm]), ref)
        end
        @test_throws Exception JDyn.mrun("lsqnonlin(@(x) x, 1)")
        @test_throws Exception JDyn.mrun("fmincon(@(x) x^2, 1, [], [], [], [], 0, 2, [], optimset('Algorithm','interior-point'))")
        @test_throws Exception JDyn.mrun("fminsearch(@(x) x^2, 1, optimset('OutputFcn', @(x) 1))")
    end
end

@testset "m1: estimation honours qz_zero_threshold, aim_solver, solve_algo and use_univariate_smoother_if_singularity_is_detected" begin
    files = ["est/fsdat_simul.m"]
    mods = Dict(v => read(joinpath(M1_REF, "est", "e_$v.mod"), String) for v in ("plain", "aim", "qzt", "smu"))
    # (estimation leaves no ghx in oo_.dr, nor does `check`: the options stay in options_ for the stoch_simul that shows the rules)
    res = Dict(v => m1_run(mods[v] * "\nstoch_simul(order=1, irf=0, nomoments, nograph);\n"; files) for v in keys(mods))
    for v in keys(mods)
        @test !(res[v] isa Exception)
    end
    if !any(r -> r isa Exception, values(res))
        # mode_compute=0 stores no likelihood: compare the decision rules at the starting values
        g(r) = Float64.(M1_J.farr(r.oo_.dr.ghx))
        @test size(g(res["plain"])) == size(g(res["aim"]))
        @test isapprox(g(res["aim"]), g(res["plain"]); rtol=1e-8)
        @test isapprox(g(res["qzt"]), g(res["plain"]); rtol=1e-8)
    end
    # stochastic_solvers.m: AIM is not available for order >= 2
    r = m1_run(replace(mods["aim"], "order=1" => "order=2"); files)
    @test r isa Exception
end

@testset "m1: osr-initial-check-vector-info (osr/run.m:136 tests `if info~=0` on a vector)" begin
    @test any(b -> b.id == "osr-initial-check-vector-info", JDyn.JDynCore.DYNARE_BUGS)
    d = mktempdir(); cp(joinpath(@__DIR__, "data", "r6", "osr"), d; force=true)
    run(f; kw...) = Logging.with_logger(Logging.NullLogger()) do
        cd(d) do
            JDyn.dynare(joinpath(d, f); random=:octave, kw...)
        end
    end
    # Octave 8.4: osr.mod prints "OSR: Initial value of the objective function: 1e+08", optimises, and the final stoch_simul stops (Blanchard-Kahn)
    e = try; run("osr.mod"; replicate_dynare_bugs=true); nothing; catch err; err; end
    @test e isa JDyn.BlanchardKahnError
    # corrected default: stop at the failed initial evaluation with print_info's message
    e = try; run("osr.mod"); nothing; catch err; err; end
    @test e isa JDyn.OSRError && occursin("indeterminacy", e.msg)
    @test run("osrn.mod") !== nothing                               # noprint: Dynare goes on
end

@testset "m1: the _SO_TRACE debug hook is gone" begin
    @test !isdefined(M1_J, :_SO_TRACE)
    @test !isdefined(M1_J, :_so_trace)
end
