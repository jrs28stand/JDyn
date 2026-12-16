# Round r2: perturbation above order 3 (preprocessor derivatives of order 4..7, Dynare's k_order_simul / k_order_mean /
# k_order_welfare through libjdyn_mex.so / libjdyn_korder.so) and the stochastic extended path (sparse tree algo=1, hybrid
# correction of order 2 and above, Stroud cubature). The Dynare fixtures run from temporary copies, so no folder is dirtied.
# The .mod files carry their own accuracy checks (1e-10 .. 1e-14), which raise a MATLAB error when they fail.
include("common.jl")
using Random

const TESTS_SRC = joinpath(DYNARE_SRC, "tests")
const have_tests = isdir(TESTS_SRC)

function run_copy(rel; extra=String[], name=basename(rel), d=mktempdir())
    cp(joinpath(TESTS_SRC, rel), joinpath(d, name))
    for f in extra
        cp(joinpath(TESTS_SRC, f), joinpath(d, basename(f)); force=true)
    end
    cd(d) do
        with_logger(NullLogger()) do
            JDyn.dynare(joinpath(d, name); random=:octave)
        end
    end
end

@testset "r2: higher-order perturbation and stochastic extended path" begin
    @testset "libraries" begin
        @test JDyn.JDynCore.mex_available()
        @test_throws JDyn.JDynCore.MexError JDyn.JDynCore.mex_call("no_such_function", 1, 1.0)
    end

    @testset "Stroud cubature nodes" begin
        nodes, w = JDyn.JDynCore._ep_stroud(3, 3)               # degree 3: 2d nodes at +-sqrt(d) e_i
        @test size(nodes) == (3, 6)
        @test sum(w) ≈ 1
        @test nodes * Diagonal(w) * nodes' ≈ Matrix(1.0I, 3, 3)
        nodes5, w5 = JDyn.JDynCore._ep_stroud(3, 5)             # degree 5: 2d^2 + 1 nodes
        @test size(nodes5) == (3, 19)
        @test length(w5) == 19
        @test_throws JDyn.JDynCore.EPError JDyn.JDynCore._ep_stroud(2, 4)
    end

    if have_tests
        @testset "unpruned order 3 simulation follows simult_.m (k_order_simul)" begin
            d = mktempdir()
            t = read(joinpath(TESTS_SRC, "decision_rules/k_order/fs2000k3_m.mod"), String)
            write(joinpath(d, "fs.mod"), t[1:first(findfirst("if ~isfile", t))-1])
            m = with_logger(NullLogger()) do; JDyn.load(joinpath(d, "fs.mod"); output="third"); end
            dr = JDyn.k_order(m; order=3)
            @test haskey(dr, "_counts") && haskey(dr, "g_3")
            sh = 0.01 .* randn(Random.MersenneTwister(3), 300, size(m.Sigma_e, 1))
            y_mex = JDyn.JDynCore.simulate(dr, sh; order=3, pruning=false)                  # Dynare: iorder == 3 && ~pruning -> k_order_simul
            # m2: JDyn's own order-3 formula is gone; a rule without the folded tensors is an error, as no Dynare path reaches it
            @test_throws ArgumentError JDyn.JDynCore.simulate(filter(p -> p.first != "_counts", dr), sh; order=3, pruning=false)
            @test all(isfinite, y_mex)
        end
        @testset "order 7 (decision_rules/k_order/burnside_k_order)" begin
            ws = run_copy("decision_rules/k_order/burnside_k_order.mod")         # checks the rule against Burnside's closed form, 1e-14
            @test haskey(ws.oo_.dr, "g_7")
            @test !isempty(ws.oo_.dr["g_7"]) && all(isfinite, ws.oo_.dr["g_7"])
        end
        @testset "order 6 welfare (optimal_policy/neo_growth_k_order, ramsey)" begin
            prev = JDyn.JDynCore._OCTAVE_EXACT[]
            local pov
            try
                JDyn.JDynCore.set_octave_exact!(true)        # the reference value is Octave's stream, with its BLAS where available
                d = mktempdir()                              # the Ramsey file reads the results of the first one
                ws = run_copy("optimal_policy/neo_growth_k_order.mod"; extra=["optimal_policy/neo_growth_common.inc"], d)
                @test haskey(ws.oo_.dr, "g_6")
                ws = run_copy("optimal_policy/neo_growth_ramsey_k_order.mod"; extra=["optimal_policy/neo_growth_ramsey_common.inc"], d)
                pov = ws.oo_.planner_objective_value
            finally
                JDyn.JDynCore.set_octave_exact!(prev)        # restored even on error (a leaked Octave mode broke test_r3)
            end
            tol = JDyn.JDynCore.ref_available() ? 1e-7 : 1.0                      # the simulated mean depends on the rounding of the stream
            @test isapprox(pov.unconditional, 128.06553392902208; atol=tol)             # Dynare 7.2 / Octave 8.4
            @test isapprox(pov.conditional.zero_initial_multiplier, 126.82429131; atol=1e-7)   # not simulated
        end
        @testset "stochastic extended path, sparse tree and hybrid order 4 (ep/burnside)" begin
            ws = run_copy("ep/burnside.mod")                    # the file compares the paths of the full and the sparse tree, hybrid 0/2/4
            @test !isempty(ws.oo_.endo_simul) && all(isfinite, ws.oo_.endo_simul)
        end
        @testset "Stroud cubature (ep/integration/burnside)" begin
            ws = run_copy("ep/integration/burnside.mod")
            @test ws.oo_.extended_path.status == 1
        end
    end
end
