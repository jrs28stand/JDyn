# Round r5 (docs/R5_PROGRESS.md): dr=cycle_reduction / logarithmic_reduction (src/reduction.jl), shock_paths in perfect foresight
# (src/shock_paths.jl), the warm start of discretionary_policy. Reference numbers are Dynare 7.2 under Octave 8.4.
include(joinpath(@__DIR__, "common.jl"))
using Test, Logging

quiet5(f) = with_logger(f, NullLogger())

const R5_MOD = """var y c k a; varexo e;
parameters alpha beta delta rho;
alpha=0.36;beta=0.99;delta=0.025;rho=0.9;
model;
c^(-1)=beta*c(+1)^(-1)*(alpha*a(+1)*k^(alpha-1)+1-delta);
k=a*k(-1)^alpha+(1-delta)*k(-1)-c;
y=a*k(-1)^alpha;
log(a)=rho*log(a(-1))+e;
end;
initval; k=30;c=2.5;a=1;y=3;e=0;end;
steady;
shocks; var e; stderr 0.01; end;
"""

function r5_run(stmts...; dir=mktempdir(), kw...)
    cd(dir) do
        write("m.mod", R5_MOD * join(["stoch_simul(irf=0,nomoments,noprint,$s);\n" for s in stmts]) * "dr_end = oo_.dr;\n")
        quiet5(() -> JDyn.dynare("m.mod"; kw...))
    end
end
drv(ws) = ws.vars["dr_end"]

# Octave 8.4 / Dynare 7.2 (the same file; dr_qz, dr_cr200, dr_lr200)
const GHX_QZ = [0.03510112947605569, 0.96527621430863886, 0, 0.044824915167416345, 3.3336465531482671, 2.8059247565867618, 0.90000000000000013, 0.52772179656150553]
const GHX_CR200 = [0.03510112947605569, 1.0068403563735353, 0, 0.0032607731025201805, 3.3336465531482666, 3.395347934097908, 0.9, -0.061701380949641539]
const GHX_LR200 = [0.03510112947605569, 1.0084749868172465, 0, 0.001626142658809079, 3.3336465531482666, 3.3282797787617473, 0.9, 0.0053667743865192345]

@testset "r5: cycle and logarithmic reduction" begin
    A0 = [0.3 -0.1 0; 0.05 0.2 0.1; 0 0.1 0.25]
    A1 = -[2 0.2 0; 0.1 2.2 0.3; 0 0.1 1.9]
    A2 = [0.4 0.1 0; 0 0.35 0.05; 0.1 0 0.3]
    @testset "the algorithms against Dynare's mex files (Octave)" begin
        X, info = JDyn.cycle_reduction(A0, A1, A2, 1e-12, 100)
        @test info == (0, 0.0) && abs(sum(X) - 0.40464100054129143) < 1e-14
        G, info = JDyn.logarithmic_reduction(A2, A1, A0, 1e-12, 100)
        @test info == (0, 0.0) && abs(sum(G) - 0.4046410005412914) < 1e-14
        # the mex returns the iterate before the last one: visibly less accurate than the m-file's at a loose tolerance
        G, info = JDyn.logarithmic_reduction(A2, A1, A0, 1e-1, 100)
        @test info[1] == 0 && abs(sum(G) - 0.39518276446381023) < 1e-14
        # info codes: the mex (residual check, Dynare's flow) reports 403 where the m-file flow reports 401
        @test JDyn.cycle_reduction(A0, A1, A2, 1e-12, 1; check=true)[2][1] == 403
        @test isapprox(JDyn.cycle_reduction(A0, A1, A2, 1e-12, 1; check=true)[2][2], -14.6799173; atol=1e-6)
        @test JDyn.cycle_reduction(A0, A1, A2, 1e-12, 1)[2][1] == 401
        An = copy(A0); An[1, 1] = NaN
        @test JDyn.cycle_reduction(An, A1, A2, 1e-12, 100)[2][1] == 402
        @test JDyn.logarithmic_reduction(A2, A1, An, 1e-12, 100)[2] == (412, 1.0)
        G, info = JDyn.logarithmic_reduction(A2, A1, A0, 1e-12, 1)
        @test info[1] == 411 && isapprox(info[2], -11.8401181; atol=1e-6) && abs(sum(G) - 0.40463798588490607) < 1e-14
    end
    @testset "Dynare's unit-test problem (n = 500)" begin
        n = 500
        A = Matrix(1.0I, n, n)
        B = Matrix(Diagonal(30 * ones(n))); B[1, 1] = 20; B[n, n] = 20
        B -= Matrix(diagm(-1 => 10 * ones(n - 1))) + Matrix(diagm(1 => 10 * ones(n - 1)))
        C = Matrix(Diagonal(15 * ones(n))) - Matrix(diagm(-1 => 5 * ones(n - 1))) - Matrix(diagm(1 => 5 * ones(n - 1)))
        st1, st2 = Dict{Symbol,Any}(), Dict{Symbol,Any}()
        X1, i1 = JDyn.cycle_reduction(C, B, A, 1e-7, 100; stats=st1)
        X2, i2 = JDyn.logarithmic_reduction(A, B, C, 1e-12, 300; stats=st2)
        @test i1[1] == 0 && i2[1] == 0
        @test st1[:iterations] == 8 && st2[:iterations] == 4
        @test maximum(abs.(X1 - X2)) < 1e-12
        for X in (X1, X2)
            @test abs(sum(X) + 265.0947523647589) < 1e-10 && abs(X[1, 1] + 0.860514469090112) < 1e-13
        end
    end
    @testset "stoch_simul with the reductions equals Octave" begin
        ws = r5_run("order=1,dr=default")
        @test vec(drv(ws)["ghx"]) ≈ GHX_QZ atol = 1e-12
        @test haskey(drv(ws), "eigval") && haskey(drv(ws), "sdim")
        # tol = 1e-1 stops one step early: Octave's own iterate (cr1e1)
        GHX_CR1E1 = [0.03510112947605569, 0.96527621441450617, 0, 0.044824915061549404, 3.3336465531482666, 2.8059247611374905, 0.90000000000000002, 0.52772179201077629]
        @test vec(drv(r5_run("order=1,dr=cycle_reduction,dr_cycle_reduction_tol=1e-1"))["ghx"]) ≈ GHX_CR1E1 atol = 1e-13
        for s in ("dr=cycle_reduction", "dr=logarithmic_reduction")
            dr = drv(r5_run("order=1,$s"))
            # resol.m starts from a fresh dr and the reductions compute no eigenvalues, sdim or edim
            @test !haskey(dr, "eigval") && !haskey(dr, "sdim") && !haskey(dr, "edim")
            @test haskey(dr, "gx") && haskey(dr, "Gy")
            @test vec(dr["ghx"]) ≈ GHX_QZ atol = 1e-13
        end
        # tol = 200 stops after the first recursion step: Dynare's coarse solution (decision_rules/first_order/walsh)
        @test vec(drv(r5_run("order=1,dr=cycle_reduction,dr_cycle_reduction_tol=200"))["ghx"]) ≈ GHX_CR200 atol = 1e-8
        # (logarithmic-reduction-unchecked: Dynare returns it unchecked; by default JDyn stops)
        lr200 = ("order=1,dr=default", "order=1,dr=logarithmic_reduction,dr_logarithmic_reduction_tol=200")
        @test vec(drv(r5_run(lr200...; replicate_dynare_bugs=true))["ghx"]) ≈ GHX_LR200 atol = 1e-8
        @test_throws "does not solve the matrix equation" r5_run(lr200...)
        # the options persist from one stoch_simul to the next and the cycle reduction wins; dr=default resets both
        @test vec(drv(r5_run("order=1,dr=cycle_reduction,dr_cycle_reduction_tol=200", "order=1,dr=logarithmic_reduction"))["ghx"]) ≈ GHX_CR200 atol = 1e-8
        @test vec(drv(r5_run("order=1,dr=cycle_reduction,dr_cycle_reduction_tol=200", "order=1,dr=default"))["ghx"]) ≈ GHX_QZ atol = 1e-12
    end
    @testset "order 2 on Dynare's MATLAB path" begin
        ref = (ghxx=-0.63154793910171192, ghs2=[0, -0.0001467523041082971, 0, 0.0001467523041082971], fuu=[8.9829769711808587e-07, 0, 0, 0],
               ghxu=[0.03510112947605569, 0.030940051321054502, 0, 0.0041610781550011884, 3.3336465531482671, 2.9981594276765238, 0.90000000000000013, 0.33548712547174342],
               ghuu=[3.7040517257202961, 3.3312882529739145, 1, 0.37276347274638172])
        for kind in ("cycle", "logarithmic")
            dr = drv(r5_run("order=2,dr=$(kind)_reduction"))
            @test !haskey(dr, "eigval")
            @test sum(dr["ghxx"]) ≈ ref.ghxx rtol = 1e-12
            @test vec(dr["ghs2"]) ≈ ref.ghs2 atol = 1e-13
            @test vec(dr["fuu"]) ≈ ref.fuu atol = 1e-15
            @test vec(dr["ghxu"]) ≈ ref.ghxu atol = 1e-12
            @test vec(dr["ghuu"]) ≈ ref.ghuu atol = 1e-12
        end
    end
    @testset "Dynare bug cycle-reduction-check" begin
        # a badly scaled model: the mex's residual check is not scale invariant and fails an iteration that converged
        sc = 1e11
        bugs(f) = (lg = Test.TestLogger(min_level=Logging.Debug); with_logger(f, lg); String[r.kwargs[:dynare_bug] for r in lg.logs if r.group == :dynare_bug])
        JDyn.reset_dynare_bug_warnings!()
        ids = bugs(() -> begin
            X, info = JDyn.cycle_reduction(sc * A0, sc * A1, sc * A2, 1e-7, 100; dynare_call=true)           # corrected
            @test info[1] == 0
        end)
        @test ids == ["cycle-reduction-check"]
        JDyn.reset_dynare_bug_warnings!()
        ids = bugs(() -> begin
            X, info = JDyn.cycle_reduction(sc * A0, sc * A1, sc * A2, 1e-7, 100; check=true, dynare_call=true)    # replicated: Octave's mex reports 403
            @test info[1] == 403 && isapprox(info[2], -12.24340068; atol=1.0)
        end)
        @test ids == ["cycle-reduction-check"]
        JDyn.reset_dynare_bug_warnings!()
        @test isempty(bugs(() -> (JDyn.cycle_reduction(A0, A1, A2, 1e-7, 100; dynare_call=true); JDyn.cycle_reduction(A0, A1, A2, 1e-7, 100; check=true, dynare_call=true))))
        @test "cycle-reduction-check" in JDyn.dynare_bug_ids()
    end
    @testset "refusals and errors" begin
        @test_throws Exception r5_run("order=3,dr=cycle_reduction")
        @test_throws Exception r5_run("order=1,dr=logarithmic_reduction,k_order_solver")
        # statements whose path is not ported refuse while a reduction is set (never QZ); the solving statements run the reductions (below)
        flag(k) = k == "dr_cycle_reduction" ? true : nothing
        @test JDyn.persisted_reduction_refusal("forecast", flag) === nothing          # it reads the rules in oo_.dr
        @test JDyn.persisted_reduction_refusal("identification", flag) !== nothing
        @test JDyn.persisted_reduction_refusal("forecast", k -> nothing) === nothing
        @test JDyn.persisted_reduction_refusal("estimation", flag) === nothing
        @test JDyn.persisted_reduction_refusal("stoch_simul", k -> true) === nothing
    end
end

@testset "r5: estimation, osr and ramsey_policy solve with the reductions (dyn_first_order_solver.m reads options_)" begin
    src = joinpath(@__DIR__, "ref_r5")
    d = mktempdir()
    for f in ("rbc_est_cr.mod", "rbc_osr_cr.mod", "rbc_est_data.m"); cp(joinpath(src, f), joinpath(d, f)); end
    cd(d) do
        # estimation after stoch_simul(dr=cycle_reduction, tol=200): oo_.dr of Octave's Dynare 7.2 is the (coarse) reduction's, not the QZ one
        ws = quiet5(() -> JDyn.dynare("rbc_est_cr.mod"))
        g = vec(Matrix(drv(ws)["ghx"]))
        @test g[[2, 4, 6, 8]] ≈ GHX_CR200[[2, 4, 6, 8]] rtol = 1e-13
        @test !isapprox(g[2], GHX_QZ[2]; atol = 1e-2)
        @test !haskey(ws.oo_.dr, "eigval") && !haskey(ws.oo_.dr, "sdim")      # dyn_first_order_solver.m's reduction branch stores neither
        # osr with cycle_reduction, tol = 1 (Octave 8.4 / Dynare 7.2: rho = -0.06423409138618381, objective 0.0014224400193186273)
        ws = quiet5(() -> JDyn.dynare("rbc_osr_cr.mod"))
        @test ws.oo_.osr.optim_params.rho ≈ -0.06423409138618381 atol = 1e-8
        @test ws.oo_.osr.objective_function ≈ 0.0014224400193186273 rtol = 1e-12
        g = vec(Matrix(drv(ws)["ghx"]))
        @test g[[2, 4, 6, 8]] ≈ [0.98582392274362585, 0.024277206732429731, -0.23216614849722672, -0.0057602485518426548] rtol = 1e-8
    end
    @testset "info codes of the reductions reach the estimation and osr penalties" begin
        cd(d) do
            ws = quiet5(() -> JDyn.dynare("rbc_est_cr.mod"))
            m = ws.model
            m.options["stoch_simul"] = Dict{String,Any}("dr_cycle_reduction" => true, "dr_cycle_reduction_maxiter" => 1.0, "dr_cycle_reduction_tol" => 1e-14)
            dr, info = JDyn._resol_dr(m, copy(m.params), 1)
            @test dr === nothing && info[1] == 401                       # the m-file flow: maximum iterations reached (code 401, not BK's 3)
            e = try; JDyn.first_order(m); nothing; catch err; err; end
            @test e isa JDyn.BlanchardKahnError && e.code == 401
            m.options["stoch_simul"]["order"] = 2.0                      # no solve with QZ or k-order behind the user's back
            @test_throws JDyn.ModelError JDyn.first_order(m)
            m.options["stoch_simul"] = Dict{String,Any}("dr_logarithmic_reduction" => true, "dr_cycle_reduction" => true)
            @test JDyn._ambient_reduction(m).kind === :cycle             # cycle wins when both are set
            delete!(m.options, "stoch_simul")
            @test JDyn._ambient_reduction(m) === nothing
        end
    end
end

@testset "r5: shock_paths in perfect foresight" begin
    dir = joinpath(DYNARE_SRC, "tests", "deterministic_simulations")
    if isfile(joinpath(dir, "ramst_shock_paths_pfwee.mod"))
        d = mktempdir()
        for f in ("ramst_shock_paths_pfwee.mod", "ramst_shock_paths_controlled.mod")
            cp(joinpath(dir, f), joinpath(d, f))
        end
        cd(d) do
            # exogenize / endogenize in the block: the controlled-paths machinery with the block's learnt_in (Octave 8.4 / Dynare 7.2)
            ws = quiet5(() -> JDyn.dynare("ramst_shock_paths_controlled.mod"))
            e, x = ws.oo_["endo_simul"], ws.oo_["exo_simul"]
            @test e[1, 1:5] ≈ [1.530612244897959, 1.522937002952507, 1.6, 1.595086725479046, 1.7] rtol = 1e-13
            @test e[2, 1:5] ≈ [12.75510204081632, 12.76277728276178, 13.3640499804611, 13.32952592910062, 14.13496624842937] rtol = 1e-13
            @test e[1, end-1:end] ≈ [1.530612300674032, 1.530612244897959] rtol = 1e-13
            @test x[1:6] ≈ [1, 1, 1.375242110250025, 1, 1.518520646717308, 1.052701930519375] rtol = 1e-13
            @test findall(!=(1), vec(x)) == [3, 5, 6]
            # the expressions of the block (self.x(-1), prev.x, initval.x, learnt_in(date).x(+1)) with expectation errors: the functions
            # the preprocessor writes (shock_paths_<n>.m) run in the interpreter
            ws = quiet5(() -> JDyn.dynare("ramst_shock_paths_pfwee.mod"))
            e, x = ws.oo_["endo_simul"], ws.oo_["exo_simul"]
            @test e[1, 1:5] ≈ [1.530612244897959, 1.56671952049613, 1.613673857300685, 1.612289516461381, 1.610995718012843] rtol = 1e-13
            @test e[2, 1:5] ≈ [12.75510204081632, 13.07613762236101, 13.44291944739689, 13.43166851049177, 13.42115335107143] rtol = 1e-13
            @test e[1, end-1:end] ≈ [1.592447839871494, 1.592447668771536] rtol = 1e-12
            @test x[1:12] ≈ [1, 1.2, 1.24, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02, 1.06, 1.21, 1.02] rtol = 1e-14
            @test x[3] == 1.2 + 0.01 + 0.03 && all(x[4:9] .== 1 + 0.02) && x[10] == 1 + 0.02 + 0.04 && x[11] == 1.2 + 0.01 && all(x[12:202] .== 1 + 0.02)   # the .mod file's own asserts
            # plain perfect_foresight_setup with expressions (make_ex_.m; the permanent shock initval.x + 0.02 sets the terminal steady state)
            txt = read("ramst_shock_paths_pfwee.mod", String)
            txt = txt[1:first(findfirst("shock_paths(learnt_in = 2)", txt))-1] *
                  "perfect_foresight_setup(periods=200, first_simulation_period = 2018Y);\nperfect_foresight_solver;\n"
            write("plain.mod", txt)
            ws = quiet5(() -> JDyn.dynare("plain.mod"))
            e, x = ws.oo_["endo_simul"], ws.oo_["exo_simul"]
            @test e[1, 1:5] ≈ [1.530612244897959, 1.56671952049613, 1.607731160628604, 1.606735080777109, 1.605804066859733] rtol = 1e-13
            @test e[2, 1:5] ≈ [12.75510204081632, 13.07613762236101, 13.39462073314934, 13.38652501336722, 13.37895807063328] rtol = 1e-13
            @test e[1, end-1:end] ≈ [1.592446891132327, 1.592447668771536] rtol = 1e-12
            @test x[1:12] ≈ [1, 1.2, 1.21, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02, 1.02] rtol = 1e-14
            @test vec(ws.oo_["exo_steady_state"]) ≈ [1.02]
            @test vec(ws.oo_["steady_state"]) ≈ [1.592447668771536, 13.27036540999086, 1.02] rtol = 1e-12
        end
    end
end

# discretionary_policy_1.m starts every solve from its persistent Hold: two successive statements (the second converges in 1 iteration from
# the first one's solution and differs from it by rounding of 1e-8, as in Octave), then another parameterisation (Octave 8.4 / Dynare 7.2, the
# engine instrumented to print `iter`; test/ref_r5/dennis_dp_twice.mod)
@testset "r5: discretionary_policy warm start (Hold)" begin
    d = mktempdir()
    cd(d) do
        cp(joinpath(@__DIR__, "ref_r5", "dennis_dp_twice.mod"), "dp.mod")
        ws = quiet5(() -> JDyn.dynare("dp.mod"))
        @test ws.model.cache[:dp_iterations] == [11, 1, 9]
        ref = Dict(
            "d1" => ([-0.22752321254235566, -0.41332201860982498, 0.18527192644102877, 0.30878654406838135, 0.12983003042948921],
                     [0.53314598001840119, -0.25031897651851209, -0.43414024304843679, 0.27643292825260529, 0.039107852180445782]),
            "d2" => ([-0.2275232080134082, -0.41332201246586642, 0.18527192780189541, 0.30878654633649238, 0.12983003566620344],
                     [0.53314596237342593, -0.25031898308481726, -0.43414024051076305, 0.27643293248206147, 0.039107843922358124]),
            "d3" => ([-0.22701293874845163, -0.39659095782275378, 0.18780193850226123, 0.31300323083710202, 0.14487441650907212],
                     [0.52324652197671495, -0.24483606864906299, -0.43286832760964518, 0.27855278731725786, 0.043742816424033937]))
        for k in ("d1", "d2", "d3")
            dr = ws.vars[k]
            @test vec(dr["ghx"]) ≈ ref[k][1] rtol = 1e-14
            @test vec(dr["ghu"])[1:5] ≈ ref[k][2] rtol = 1e-14
        end
        @test !isapprox(vec(ws.vars["d2"]["ghx"]), vec(ws.vars["d1"]["ghx"]); rtol=1e-12)      # the warm start is visible: the second differs from the first by ~1e-8
    end
end
