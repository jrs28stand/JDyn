# The issues of a user's report on a new model (23 December 2026): M_.param_names in a Julia steady-state file, repeatable posterior_mode, the
# steep-slope check of optimiser 4, messages about MATLAB steady-state files, one preprocessor run at a time in a folder.
using JDyn, Test, Logging, Random
const J = JDyn.JDynCore
quiet(f) = with_logger(f, NullLogger())

@testset "cell arrays of names act as Julia vectors in a .jl steady-state file" begin
    d = mktempdir(); src = joinpath(@__DIR__, "data", "userreport"); foreach(f -> cp(joinpath(src, f), joinpath(d, f)), readdir(src))
    ys = [2.3066172319875173, 3.0153277085137282, 28.348419061048443, 0.0]
    for v in ("names", "cell2")                                # vec, findfirst, indexin, in, .items, collect; cell2struct in an .m file
        m = quiet(() -> JDyn.load(joinpath(d, v * ".mod")))
        @test steady_state(m)[1] ≈ ys
        @test m.mod_dir == d && !startswith(m.json_dir, d)      # the model reads its own copy of the preprocessor's output
        @test isfile(joinpath(d, v, "model", "json", "modfile.json"))
    end
    @test !any(endswith(".jdynlock"), readdir(d))
    e = try; steady_state(quiet(() -> JDyn.load(joinpath(d, "nested.mod")))); ""; catch err; sprint(showerror, err); end
    @test occursin("nested inside another", e) && occursin("_steadystate.jl", e)
end

@testset "lock of a model folder" begin
    d = mktempdir(); p = joinpath(d, ".m.jdynlock")
    @test J._with_folder_lock(() -> isfile(p), p) && !isfile(p)
    write(p, "999999999 $(gethostname())")                     # left by a process that no longer runs
    @test (@elapsed J._with_folder_lock(() -> nothing, p)) < 5
    write(p, "1 another-machine")
    @test J._with_folder_lock(() -> true, p; stale=0.5)
    @test_throws ErrorException J._with_folder_lock(() -> error("x"), p)
    @test !isfile(p)
end

@testset "posterior_mode: repeatable by default, and no success on a steep slope" begin
    f = joinpath(@__DIR__, "..", "examples")
    src = """
    var y; varexo e; parameters rho; rho = 0.5;
    model; y = rho*y(-1) + e; end;
    shocks; var e; stderr 1; end;
    varobs y;
    estimated_params; rho, 0.2, normal_pdf, 0.5, 0.2; stderr e, 0.3, inv_gamma_pdf, 1, 2; end;
    """
    d = mktempdir(); rng = Xoshiro(5); y = zeros(120); for t in 2:120; y[t] = 0.7y[t-1] + randn(rng); end
    write(joinpath(d, "ar.mod"), src * "estimation(datafile=dat, mode_compute=4, nograph);")
    write(joinpath(d, "dat.m"), "y=[" * join(y, ";") * "];")
    m = quiet(() -> JDyn.load(joinpath(d, "ar.mod"))); est = quiet(() -> Estimation(m))
    a = quiet(() -> posterior_mode(est; compute_hessian=false)); b = quiet(() -> posterior_mode(est; compute_hessian=false))
    @test a.success && a.x == b.x && a.nfev == b.nfev
    short = @test_logs (:warn, r"slope is still steep") match_mode = :any posterior_mode(est; compute_hessian=false, tol=1e4)
    @test !short.success && occursin("steep slope", short.message)
end
