# ports7: steady-state NaN rule (evaluate_steady_state_file.m info 24)
include("common.jl")
using Test, Logging
quiet(f) = with_logger(f, NullLogger())

const P7_DIR = mktempdir()
for f in readdir(REF; join=true)
    b = basename(f)
    (startswith(b, "est_nk") && any(endswith(b, e) for e in (".mod", ".m", ".csv"))) && cp(f, joinpath(P7_DIR, b))
end
function p7_model(name, transform)
    src = read(joinpath(P7_DIR, "est_nk.mod"), String)
    txt = transform(src)
    @test txt != src
    write(joinpath(P7_DIR, name * ".mod"), txt)
    quiet(() -> JDyn.Model(JDyn.run_preprocessor(joinpath(P7_DIR, name * ".mod"); extra_args=["-DVARIANT=0"])))
end

@testset "steady_state_introduced_nan: Dynare's rule" begin
    m = quiet(() -> JDyn.Model(JDyn.run_preprocessor(joinpath(P7_DIR, "est_nk.mod"); extra_args=["-DVARIANT=0"])))
    f = JDyn.steady_state_introduced_nan
    p = [1.0, NaN, 3.0]
    @test !f(m, p, p)                                      # unused NaN parameter, nothing updated
    @test !f(m, p, [1.0, NaN, 3.5])                        # updated, but no new NaN
    @test f(m, p, [1.0, NaN, NaN])                         # a parameter that was not NaN became NaN
    @test !f(m, p, [1.0, 2.0, 3.0])                        # a NaN parameter given a value
    @test !f(m, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    @test !f(m, [1.0, Inf], [1.0, Inf])
    @test !f(m, [1.0, 2.0], [1.0, Inf])                    # Inf is not NaN: Dynare goes on (the decision rule then decides)
    @test f(m, [1.0, 2.0], [NaN, 2.0])
end

@testset "estimation with an unused NaN parameter, and with a steady state that makes one NaN" begin
    base = quiet(() -> JDyn.Model(JDyn.run_preprocessor(joinpath(P7_DIR, "est_nk.mod"); extra_args=["-DVARIANT=0"])))
    nan_unused = p7_model("est_nk_ccs", s -> replace(s, "parameters beta" => "parameters ccs cinvs beta"))
    @test isnan(nan_unused.params[nan_unused.ip["ccs"]])
    e0 = JDyn.Estimation(base); e1 = JDyn.Estimation(nan_unused)
    @test JDyn.log_likelihood(e1, e1.x0) == JDyn.log_likelihood(e0, e0.x0)        # before: "parameters are NaN or Inf after the steady-state computation"
    fval, info, pen = JDyn._dsge_likelihood(e1, e1.x0)
    @test isfinite(fval) && info == 0
    # the steady state makes kappa NaN: info 24, penalty 0.1
    bad = p7_model("est_nk_nan", s -> replace(s, "rbar = 100*(1/beta - 1);" => "rbar = 100*(1/beta - 1);\nkappa = 1e308*beta*10 - 1e308*beta*11;"))
    eb = JDyn.Estimation(bad)
    fval, info, pen = JDyn._dsge_likelihood(eb, eb.x0)
    @test (fval, info, pen) == (Inf, 24, 0.1)
    @test JDyn.log_posterior(eb, eb.x0) == -Inf
end
