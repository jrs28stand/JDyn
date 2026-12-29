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
    @test occursin("nested function f uses the variable del", e) && occursin("_steadystate.jl", e)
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

# ------------------------------------------------------------------------------------------------ a second report (24 December 2026)
const RBC_IRF = """
var y c k a h b;
varexo e u;
parameters beta rho alpha delta theta psi tau;
alpha=0.36; rho=0.95; tau=0.025; beta=0.99; delta=0.025; psi=0; theta=2.95;
model;
c*theta*h^(1+psi)=(1-alpha)*y;
k = beta*(((exp(b)*c)/(exp(b(+1))*c(+1)))*(exp(b(+1))*alpha*y(+1)+(1-delta)*k));
y = exp(a)*(k(-1)^alpha)*(h^(1-alpha));
k = exp(b)*(y-c)+(1-delta)*k(-1);
a = rho*a(-1)+tau*b(-1) + e;
b = tau*a(-1)+rho*b(-1) + u;
end;
initval; y=1.08; c=0.80; h=0.29; k=11.08; a=0; b=0; e=0; u=0; end;
shocks; var e; stderr 0.009; var u; stderr 0.009; var e, u = 0.1*0.009*0.009; end;
"""
function printed(f)
    p = tempname(); on = J._CONSOLE[]
    console_output!(true)
    try
        open(io -> redirect_stdout(f, io), p, "w")
    finally
        console_output!(on)
    end
    read(p, String)
end

@testset "disp, fprintf and warning print while dynare() runs the file, not in JDyn.load" begin
    d = mktempdir(); f = joinpath(d, "p.mod")
    write(f, RBC_IRF * """
    stoch_simul(order=1, irf=0, nograph, noprint);
    x = 3.5;
    fprintf('peak %6.3f%% and %.2fpp\\n', x, 2*x); fprintf(1, 'to %s\\n', 'console'); fprintf('%d %d\\n', [1 2;3 4]);
    disp('text'); disp(x); disp([1.5 100.25; 2 3]); disp([1 2 3]); disp(0.0123456); disp(123456.789); disp(pi*[1 -20]); disp([0.001 2]);
    display(x); disp hello
    warning('my:id', 'watch %d', 5);
    warning off
    warning('hidden');
    warning on
    s = disp(2);
    n = fprintf('%s', 'abc');
    """)
    log = Test.TestLogger()
    out = printed(() -> with_logger(() -> dynare(f), log))
    # the numbers as Octave 8.4 shows them
    @test out == "peak  3.500% and 7.00pp\nto console\n1 3\n2 4\ntext\n3.5000\n     1.5000   100.2500\n     2.0000     3.0000\n   1   2   3\n0.012346\n1.2346e+05\n" *
                 "    3.1416  -62.8319\n   1.0000e-03   2.0000e+00\nx = 3.5000\nhello\nabc"
    msgs = [r.message for r in log.logs if r.level == Logging.Warn]
    @test "watch 5" in msgs && !("hidden" in msgs)
    @test printed(() -> quiet(() -> JDyn.load(f))) == ""
    console_output!(false)
    p = tempname(); open(io -> redirect_stdout(() -> quiet(() -> dynare(f)), io), p, "w")
    console_output!(true)
    @test read(p, String) == ""
end

@testset "irf(M_, options_, oo_.dr, e1, long, drop, replic, iorder) from a MATLAB line" begin
    d = mktempdir()
    write(joinpath(d, "o1.mod"), RBC_IRF * """
    stoch_simul(order=1, irf=6, nograph, noprint);
    C = chol(M_.Sigma_e)';
    oo_.r = irf(M_, options_, oo_.dr, C(:,1), 6, 0, 0, 1);
    """)
    ws = quiet(() -> dynare(joinpath(d, "o1.mod")))
    r = ws.oo_["r"]
    @test size(r) == (6, 6)
    for (i, v) in enumerate(ws.model.endo_names)
        @test r[i, :] ≈ vec(ws.oo_["irfs"]["$(v)_e"]) atol = 1e-12
    end
    # order 2 with random numbers: Dynare 7.2 under Octave 8.4, the draw after the call included
    write(joinpath(d, "o2.mod"), RBC_IRF * """
    stoch_simul(order=2, pruning, irf=5, nograph, noprint, replic=5, drop=20);
    oo_.r = irf(M_, options_, oo_.dr, [0.02; 0.01], 8, 10, 4, 2);
    oo_.after = randn(1,2);
    """)
    ws = quiet(() -> dynare(joinpath(d, "o2.mod"); random=:octave))
    @test ws.oo_["r"][1:2, 1:3] ≈ [0.04752565073780174 0.04594295668694032 0.04462693038569063; 0.0057689796908601265 0.00710254669412963 0.008324990984471203] rtol = 1e-10
    @test ws.oo_["after"] ≈ [0.2673544677678926 0.8904751142706837] rtol = 1e-12
end

@testset "JDyn.load says that dynare() runs what needs results" begin
    d = mktempdir(); f = joinpath(d, "l.mod")
    write(f, RBC_IRF * "stoch_simul(order=1, irf=0, nograph, noprint);\nz = oo_.dr.ys(1);\nw = 2*z;\n")
    log = Test.TestLogger()
    m = with_logger(() -> JDyn.load(f), log)
    @test length(m.matlab_skipped) == 2
    @test any(r -> r.level == Logging.Info && occursin("2 statement(s) of its MATLAB code need a run", r.message) && occursin("dynare() executes them", r.message), log.logs)
    @test !any(r -> r.level == Logging.Warn, log.logs)
end
