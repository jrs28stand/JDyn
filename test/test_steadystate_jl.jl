# `<modname>_steadystate.jl` next to the .mod file (src/steadystate_jl.jl): Dynare's MATLAB form and JDyn's
# `steady_state_fn` form, precedence against the steady_state_model block / the `steady_state_fn=` keyword / a
# `_steadystate.m` file, parameters the file sets, re-solves (estimation), errors and `check`.
using Test
include("common.jl")

const SSJL_MOD = """
var y c k; varexo e; parameters alpha beta delta A;
alpha = 0.33; beta = 0.99; delta = 0.025; A = 1;
model;
1/c = beta/c(+1)*(alpha*A*k^(alpha-1)+1-delta);
y = A*exp(e)*k(-1)^alpha;
k = y - c + (1-delta)*k(-1);
end;
shocks; var e; stderr 0.01; end;
varobs y;
estimated_params;
alpha, beta_pdf, 0.33, 0.05;
stderr e, inv_gamma_pdf, 0.01, inf;
end;
"""

# the .m file (Dynare's eval-loop idiom); k is pinned to 10 and A solves the steady state: A is a parameter the file sets
ssjl_m(; fail="") = """function [ys,params,check] = ssjl_steadystate(ys,exo,M_,options_)
NumberOfParameters = M_.param_nbr;
for ii = 1:NumberOfParameters
  paramname = M_.param_names{ii};
  eval([ paramname ' = M_.params(' int2str(ii) ');']);
end
check = 0;
$fail
k = 10;
A = (1/beta - 1 + delta)/(alpha*k^(alpha-1));
y = A*k^alpha;
c = y - delta*k;
params=NaN(NumberOfParameters,1);
for iter = 1:length(M_.params)
  eval([ 'params(' num2str(iter) ') = ' M_.param_names{iter} ';' ])
end
NumberOfEndogenousVariables = M_.orig_endo_nbr;
for ii = 1:NumberOfEndogenousVariables
  varname = M_.endo_names{ii};
  eval(['ys(' int2str(ii) ') = ' varname ';']);
end
end
"""

# the same, translated by hand: Dynare's form
ssjl_matlab(; fail="") = """
function steadystate(ys, exo, M_, options_)
    alpha, beta, delta, A = M_.params
    params = vec(copy(M_.params))
    check = 0
    $fail
    k = 10.0
    A = (1/beta - 1 + delta)/(alpha*k^(alpha-1))
    y = A*k^alpha
    c = y - delta*k
    params[4] = A
    ys[1:3] = [y, c, k]                         # declaration order: y c k
    return ys, params, check
end
"""

# JDyn's steady_state_fn form
const SSJL_JDYN = """
function steadystate(model, params, exo)
    alpha, beta, delta, A = params
    k = 10.0
    A = (1/beta - 1 + delta)/(alpha*k^(alpha-1))
    y = A*k^alpha
    c = y - delta*k
    return [y, c, k], [alpha, beta, delta, A]
end
"""

function ssjl_load(; jl=nothing, m=nothing, mod=SSJL_MOD, quiet=true, kw...)
    d = mktempdir()
    write(joinpath(d, "ssjl.mod"), mod)
    jl === nothing || write(joinpath(d, "ssjl_steadystate.jl"), jl)
    m === nothing || write(joinpath(d, "ssjl_steadystate.m"), m)
    quiet ? with_logger(NullLogger()) do
        JDyn.load(joinpath(d, "ssjl.mod"); kw...)
    end : JDyn.load(joinpath(d, "ssjl.mod"); kw...)
end

function ssjl_data(m)
    ys, _ = JDyn.steady_state(m)
    ys[1] .+ 0.02 .* [sin(0.7t) + 0.5cos(1.3t) for t in 1:60]
end
ssjl_est(m) = Estimation(m; data=Dict("y" => ssjl_data(m)))

@testset "_steadystate.jl" begin

@testset "Dynare form agrees with the .m file" begin
    mm = ssjl_load(m=ssjl_m())
    mj = ssjl_load(jl=ssjl_matlab())
    sm, sj = JDyn.first_order(mm), JDyn.first_order(mj)
    @test maximum(abs, sm.ys .- sj.ys) <= 1e-14 * maximum(abs, sm.ys)
    @test maximum(abs, sm.params .- sj.params) <= 1e-14
    @test maximum(abs, JDyn.ghx(sm) .- JDyn.ghx(sj)) <= 1e-14
    @test maximum(abs, JDyn.ghu(sm) .- JDyn.ghu(sj)) <= 1e-14
    println("steady-state .jl vs .m: ", maximum(abs, sm.ys .- sj.ys), " ", maximum(abs, JDyn.ghx(sm) .- JDyn.ghx(sj)))
    # (b) the parameter the file sets (A) reaches M_.params
    @test sj.params[mj.ip["A"]] ≈ (1/0.99 - 1 + 0.025)/(0.33*10.0^(0.33-1)) rtol = 1e-15
    @test sj.params[mj.ip["A"]] != 1.0
    # and follows a changed parameter, on every re-solve
    for al in (0.3, 0.36)
        JDyn.set_param!(mm, "alpha", al); JDyn.set_param!(mj, "alpha", al)
        a, b = JDyn.first_order(mm), JDyn.first_order(mj)
        @test a.params[mm.ip["A"]] != sj.params[mj.ip["A"]]
        @test a.params == b.params
        @test maximum(abs, a.ys .- b.ys) <= 1e-14 * maximum(abs, a.ys)
        @test maximum(abs, JDyn.ghx(a) .- JDyn.ghx(b)) <= 1e-13
    end
end

@testset "the file is included once per Model, into its own module" begin
    mj = ssjl_load(jl=ssjl_matlab() * "\nconst COUNTER = Ref(0)\nhelper() = (COUNTER[] += 1)\n")
    f = JDyn.steady_state_file_fn(mj)
    for _ in 1:3
        JDyn.steady_state(mj)
    end
    @test f.mod isa Module && f.mod !== Main && f.mod !== JDyn
    @test !isdefined(Main, :steadystate) && !isdefined(JDyn, :steadystate) && !isdefined(JDyn, :COUNTER)
    @test JDyn.steady_state_file_fn(mj) === f
    # estimation re-solves do not reload it
    est = ssjl_est(mj)
    JDyn.log_likelihood(est, est.x0)
    @test JDyn.steady_state_file_fn(mj) === f
end

@testset "likelihood at two parameter vectors agrees (.m vs .jl)" begin
    em, ej = ssjl_est(ssjl_load(m=ssjl_m())), ssjl_est(ssjl_load(jl=ssjl_matlab()))
    for x in (em.x0, [0.36, 0.012], [0.30, 0.02])
        lm, lj = JDyn.log_likelihood(em, x), JDyn.log_likelihood(ej, x)
        @test isfinite(lm)
        @test lm ≈ lj rtol = 1e-13
    end
    @test JDyn.log_likelihood(ej, [0.36, 0.012]) != JDyn.log_likelihood(ej, [0.30, 0.02])
end

@testset "precedence" begin
    # both files: the .jl wins, one warning names both
    d = mktempdir()
    mj = ssjl_load(jl=ssjl_jl_dummy = ssjl_matlab(), m=ssjl_m(), quiet=false)
    @test JDyn.steady_state_file_fn(mj) isa JDyn.SteadyStateJl
    logs = Test.collect_test_logs() do
        ssjl_load(jl=ssjl_matlab(), m=ssjl_m(), quiet=false)
    end[1]
    w = filter(l -> l.level == Base.CoreLogging.Warn && occursin("ssjl_steadystate.jl", l.message) && occursin("ssjl_steadystate.m", l.message), logs)
    @test length(w) == 1
    # only the .m: no message and the interpreter
    logs = Test.collect_test_logs() do
        ssjl_load(m=ssjl_m(), quiet=false)
    end[1]
    @test isempty(filter(l -> occursin("steadystate", l.message), logs))
    @test JDyn.steady_state_file_fn(ssjl_load(m=ssjl_m())) isa JDyn.SteadyStateFile
    # a steady_state_model block wins over the file(s); this one pins k = 20
    ssm = replace(SSJL_MOD, "model;" => "steady_state_model;\nk = 20;\nA = (1/beta - 1 + delta)/(alpha*k^(alpha-1));\ny = A*k^alpha;\nc = y - delta*k;\nend;\nmodel;")
    ms = ssjl_load(mod=ssm, jl=ssjl_matlab(), m=ssjl_m())
    ys, p = JDyn.steady_state(ms)
    @test ys[ms.ie["k"]] ≈ 20.0
    # a steady_state_fn= keyword wins over the .jl file (and over the block)
    kfn(model, params, exo) = ([5.0 * 2, 5.0 * 2 - 0.025 * 10, 10.0], Float64[0.33, 0.99, 0.025, 7.0])
    mk = ssjl_load(jl=ssjl_matlab(), steady_state_fn=kfn)
    ys, p = JDyn.steady_state(mk; check=false)
    @test p[mk.ip["A"]] == 7.0
end

@testset "steady_state_fn form of the file" begin
    mj = ssjl_load(jl=SSJL_JDYN)
    mm = ssjl_load(m=ssjl_m())
    a, b = JDyn.first_order(mm), JDyn.first_order(mj)
    @test maximum(abs, a.ys .- b.ys) <= 1e-14 * maximum(abs, a.ys)
    @test a.params == b.params
    @test maximum(abs, JDyn.ghx(a) .- JDyn.ghx(b)) <= 1e-13
    JDyn.steady_state(mj)
    @test JDyn.steady_state_file_fn(mj).form === :jdyn
    mq = ssjl_load(jl=ssjl_matlab()); JDyn.steady_state(mq)
    @test JDyn.steady_state_file_fn(mq).form === :matlab
    # a function name other than `steadystate`, or without a usable method
    e = try; JDyn.steady_state(ssjl_load(jl="other() = 1\n")); nothing; catch e; e; end
    @test e isa JDyn.SteadyStateError && occursin("must define a function `steadystate(", e.msg) && occursin("ssjl_steadystate.jl", e.msg)
    e = try; JDyn.steady_state(ssjl_load(jl="steadystate(a, b) = 1\n")); nothing; catch e; e; end
    @test e isa JDyn.SteadyStateError && occursin("no method", e.msg)
end

@testset "errors name the file and line" begin
    # at run time
    bad = "function steadystate(ys, exo, M_, options_)\n    x = 1\n    y = undefined_thing + x\n    return ys, M_.params, 0\nend\n"
    e = try; JDyn.steady_state(ssjl_load(jl=bad)); nothing; catch e; e; end
    @test e isa JDyn.SteadyStateError
    @test occursin("ssjl_steadystate.jl", e.msg) && occursin("line 3", e.msg) && occursin("undefined_thing", e.msg)
    # in the JDyn form
    bad2 = "function steadystate(model, params, exo)\n    error(\"no luck\")\nend\n"
    e = try; JDyn.steady_state(ssjl_load(jl=bad2)); nothing; catch e; e; end
    @test e isa JDyn.SteadyStateError && occursin("ssjl_steadystate.jl", e.msg) && occursin("line 2", e.msg) && occursin("no luck", e.msg)
    # syntax error while loading
    e = try; JDyn.steady_state(ssjl_load(jl="function steadystate(a, b, c, d)\n  1 +\nend end end\n")); nothing; catch e; e; end
    @test e isa JDyn.SteadyStateError && occursin("ssjl_steadystate.jl", e.msg) && occursin("while loading", e.msg)
    # an error thrown at top level of the file
    e = try; JDyn.steady_state(ssjl_load(jl="x = 1\nerror(\"top\")\nsteadystate(a,b,c,d) = 1\n")); nothing; catch e; e; end
    @test e isa JDyn.SteadyStateError && occursin("line 2", e.msg) && occursin("top", e.msg)
    # a parameter vector of the wrong length
    e = try; JDyn.steady_state(ssjl_load(jl="steadystate(ys, exo, M_, o) = (ys, [1.0], 0)\n")); nothing; catch e; e; end
    @test e isa JDyn.SteadyStateError && occursin("returned 1 parameters", e.msg)
end

@testset "check != 0 fails as Dynare" begin
    fail = "if alpha > 0.35; check = 1; return ys, params, check; end"
    mj = ssjl_load(jl=ssjl_matlab(fail=fail))
    mm = ssjl_load(m=ssjl_m(fail="if alpha > 0.35\n  params = M_.params; check = 1; return\nend"))
    JDyn.steady_state(mj)                                    # fine below the threshold
    JDyn.set_param!(mj, "alpha", 0.4); JDyn.set_param!(mm, "alpha", 0.4)
    ej = try; JDyn.steady_state(mj); nothing; catch e; e; end
    em = try; JDyn.steady_state(mm); nothing; catch e; e; end
    @test ej isa JDyn.SteadyStateError && occursin("signalled failure (check = 1", ej.msg)
    @test em isa JDyn.SteadyStateError && occursin("signalled failure (check = 1", em.msg)
    # in an estimation the draw is rejected the same way for both files
    lj = JDyn.log_likelihood(ssjl_est(ssjl_load(jl=ssjl_matlab(fail=fail))), [0.4, 0.01])
    lm = JDyn.log_likelihood(ssjl_est(ssjl_load(m=ssjl_m(fail="if alpha > 0.35\n  params = M_.params; check = 1; return\nend"))), [0.4, 0.01])
    @test lj == lm
end

@testset "dynare(), run_matlab and set_param_value loops use the file" begin
    drv = SSJL_MOD * "stoch_simul(order=1, irf=0, nograph, noprint);\n"
    function run_dynare(; kw...)
        d = mktempdir()
        write(joinpath(d, "ssjl.mod"), drv)
        haskey(kw, :jl) && write(joinpath(d, "ssjl_steadystate.jl"), kw[:jl])
        haskey(kw, :m) && write(joinpath(d, "ssjl_steadystate.m"), kw[:m])
        with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, "ssjl.mod"))
        end
    end
    wm, wj = run_dynare(m=ssjl_m()), run_dynare(jl=ssjl_matlab())
    @test maximum(abs, vec(wm.oo_.steady_state) .- vec(wj.oo_.steady_state)) <= 1e-14 * maximum(abs, wm.oo_.steady_state)
    @test maximum(abs, wm.oo_.dr.ghx .- wj.oo_.dr.ghx) <= 1e-13
    @test wj.oo_.steady_state != wm.oo_.steady_state .+ 1
    @test wj.M_.params[4] == wm.M_.params[4] != 1.0
    # a MATLAB driver: set_param_value + stoch_simul in a loop
    function run_driver(files)
        d = mktempdir()
        write(joinpath(d, "ssjl.mod"), drv)
        for (f, c) in files
            write(joinpath(d, f), c)
        end
        write(joinpath(d, "driver.m"), "dynare ssjl noclearall nograph\nout = zeros(1,3);\nfor i = 1:3\n  set_param_value('alpha', 0.3 + 0.03*i);\n  stoch_simul(var_list_);\n  out(i) = M_.params(4);\n  g(i) = oo_.dr.ghx(1);\nend\n")
        with_logger(NullLogger()) do
            JDyn.run_matlab(joinpath(d, "driver.m"))
        end
    end
    rm_, rj = run_driver(Dict("ssjl_steadystate.m" => ssjl_m())), run_driver(Dict("ssjl_steadystate.jl" => ssjl_matlab()))
    @test rj.vars["out"] == rm_.vars["out"]
    @test length(unique(rj.vars["out"])) == 3
    @test maximum(abs, rj.vars["g"] .- rm_.vars["g"]) <= 1e-13
end

end
