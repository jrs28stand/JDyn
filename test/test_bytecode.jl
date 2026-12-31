# Dynare's bytecode MEX file run in JDyn (src/bytecode.jl, deps/bytecode/): port of pydyn's tests/test_bytecode.py and the
# bytecode tests of test_lbj_block.py. References: Dynare 7.2 under Octave 8.4 (rbc_det5's path at four columns; the numbers in
# data/bytecode/octave.json are pydyn's fixtures of the same runs, see docs/BYTECODE_PROGRESS.md).
using Test
isdefined(@__MODULE__, :REF) || include("common.jl")
using JSON

const BC_DATA = joinpath(@__DIR__, "data", "bytecode")
const BC_OCT = JSON.parsefile(joinpath(BC_DATA, "octave.json"))
bc_mat(rows) = Matrix{Float64}(reduce(vcat, [reshape(Float64.(r), 1, :) for r in rows]))
bc_vec(v) = Float64.(v)

if !JDyn.bytecode_available()
    @info "test_bytecode.jl skipped: libjdyn_bytecode.so is not built (deps/bytecode/build.sh)"
else

@testset "the library keeps its linear algebra to itself" begin
    # In a process of its own: opened beside Julia's libraries it would bind the system's LAPACK to libblastrampoline, which has no 32-bit BLAS in Julia's own builds
    if Sys.islinux()
        code = "using JDyn, Libdl; n() = count(contains(\"liblapack.so\"), dllist()); a = n(); JDyn.JDynCore.bytecode_library(); exit(n() - a)"
        @test success(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $code`)
    end
end

function bc_build(text; name="bcm", macros="")
    d = mktempdir()
    write(joinpath(d, name * ".mod"), macros * text)
    with_logger(NullLogger()) do
        JDyn.load(joinpath(d, name * ".mod"))
    end
end
bc_pf(m; kw...) = with_logger(NullLogger()) do
    perfect_foresight(m; kw...)
end
bc_data(f) = read(joinpath(BC_DATA, f), String)
rbc_text(opts="") = replace(bc_data("bytecode_rbc_det5.mod"), "perfect_foresight_solver;" => "perfect_foresight_solver($opts);")

# Octave's oo_.endo_simul of rbc_det5 at columns 2, 3, 151 and 301 (1-based), rows Capital, Consumption, ExpectedTerm
const BC_REF = Dict(2 => (19.235488605065807, 1.2870065694695856, 0.903304321220718), 3 => (19.18875030753912, 1.2864486126387589, 0.903715110364285),
                    151 => (20.87216984689493, 1.3685609775396632, 0.8381285255517344), 301 => (20.893052431877887, 1.3693073408658327, 0.8374436472769089))

@testset "bytecode" begin
    @testset "library and model options" begin
        @test endswith(JDyn.bytecode_library(), "libjdyn_bytecode.so")
        m = bc_build(bc_data("bytecode_rbc_det5.mod"))
        @test JDyn.uses_bytecode(m) && JDyn.uses_block(m)
        m2 = bc_build(replace(bc_data("bytecode_rbc_det5.mod"), "model(block,bytecode,cutoff=0)" => "model"))
        @test !JDyn.uses_bytecode(m2) && !JDyn.uses_block(m2)
        @test isfile(joinpath(JDyn.bytecode_fname(m), "model", "bytecode", "dynamic.cod"))
    end

    @testset "rbc_det5 is Dynare's path (model(block,bytecode): the MEX file's block Newton)" begin
        r = bc_pf(bc_build(bc_data("bytecode_rbc_det5.mod")))
        @test r.status
        @test occursin("bytecode", r.solver)
        for (c, (k, cons, et)) in BC_REF
            @test r["Capital"][c] ≈ k rtol = 1e-11
            @test r["Consumption"][c] ≈ cons rtol = 1e-11
            @test r["ExpectedTerm"][c] ≈ et rtol = 1e-11
        end
    end

    @testset "refusals and Dynare's own errors" begin
        for algo in (2, 3)
            @test_throws JDyn.BytecodeError bc_pf(bc_build(rbc_text("stack_solve_algo=$algo")))
        end
        for algo in (8, 9, 10)
            e = try; bc_pf(bc_build(rbc_text("stack_solve_algo=$algo"))); nothing; catch e; e; end
            @test e isa ArgumentError && occursin("not compatible with stack_solve_algo", e.msg)
        end
        for opt in ("linear_approximation", "endogenous_terminal_period")
            e = try; bc_pf(bc_build(rbc_text(opt))); nothing; catch e; e; end
            @test e isa ArgumentError && occursin("not available with the bytecode option", e.msg)
        end
        # stack_solve_algo=7 fails inside the MEX file (a failed simulation, as in Dynare)
        r = bc_pf(bc_build(rbc_text("stack_solve_algo=7")); raise_on_failure=false)
        @test !r.status
    end

    @testset "markowitz, minimal_solving_periods and dynatol.f defaults reach the MEX file" begin
        m = bc_build(bc_data("bytecode_rbc_det5.mod"))
        o = JDyn._pf_resolve_options(m, false, Dict{Symbol,Any}())
        @test o["markowitz"] == 0.5 && o["minimal_solving_periods"] == 1 && o["dynatol.f"] == 1e-5 && o["simul.steady_markowitz"] == 0.5
        m = bc_build(rbc_text("markowitz=0.3, minimal_solving_periods=4, steady_markowitz=0.2"))
        o = JDyn._pf_resolve_options(m, false, Dict{Symbol,Any}())
        @test o["markowitz"] == 0.3 && o["minimal_solving_periods"] == 4 && o["simul.steady_markowitz"] == 0.2
        r = bc_pf(m)
        @test r.status
    end

    @testset "static solvers against Octave (rbc_det5 from a far initval)" begin
        for blk in (0, 1), algo in (1, 2, 4, 9, 12, 13, 14)
            txt = replace(bc_data("bytecode_static_solvers.mod"), "@#define blk = \"\"" => blk == 1 ? "@#define blk = \"block,\"" : "@#define blk = \"\"",
                          "@#define algo = 13" => "@#define algo = $algo")
            m = bc_build(txt)
            ys, = steady_state(m)
            @test ys ≈ bc_vec(BC_OCT["bytecode_static_solvers"]["b$(blk)_a$algo"]) rtol = 1e-7
        end
    end

    @testset "markowitz of the static solver (the value matters: Octave 1.2e-13)" begin
        k = BC_OCT["bytecode_static_markowitz"]
        base = bc_data("bytecode_static_markowitz.mod")
        for (how, key) in (("default", "default"), ("option", "hi"), ("options_", "hi"))
            txt = how == "option" ? replace(base, "@#define opt = \"\"" => "@#define opt = \", markowitz=50\"") :
                  how == "options_" ? replace(base, "@#define pre = \"\"" => "@#define pre = \"options_.markowitz=50;\"") : base
            ys, = steady_state(bc_build(txt))
            @test ys ≈ bc_vec(k[key]) rtol = 1e-11
        end
    end

    @testset "steady_markowitz and steady_solve_algo reach the terminal steady state" begin
        sm = BC_OCT["bytecode_steady_markowitz"]
        for (blk, smk, key) in ((0, 50, "b0"), (1, 50, "b1"), (0, 0.0001, "b0lo"))
            txt = replace(bc_data("bytecode_steady_markowitz.mod"), "@#define smk = 50" => "@#define smk = $smk")
            blk == 1 && (txt = replace(txt, "@#define blk = \"\"" => "@#define blk = \"block,\""))
            r = bc_pf(bc_build(txt))
            @test r.endo_simul ≈ bc_mat(sm[key]) rtol = 1e-9
        end
    end

    @testset "steady states through the MEX file's own solvers, and refusals" begin
        STATIC(opts) = """
        var y c k;
        varexo e;
        parameters alpha beta delta;
        alpha = 0.36; beta = 0.99; delta = 0.025;
        model(bytecode);
        1/c = beta/c(+1)*(alpha*k^(alpha-1)+1-delta);
        k = y - c + (1-delta)*k(-1);
        y = k(-1)^alpha + e;
        end;
        initval;
        y = 2; c = 1.5; k = 20; e = 0;
        end;
        steady($opts);
        """
        k = ((1 / 0.99 - 1 + 0.025) / 0.36)^(1 / (0.36 - 1))
        for algo in (5, 6, 2, 4)
            ys, = steady_state(bc_build(STATIC("solve_algo=$algo")))
            @test ys[3] ≈ k rtol = 1e-4
        end
        for algo in (7, 8)
            @test_throws JDyn.BytecodeError steady_state(bc_build(STATIC("solve_algo=$algo")))
        end
    end

    @testset "stack_solve_algo 1 and 6 (sim1_lbj.m) equal Octave: model without and with the bytecode option" begin
        L = BC_OCT["lbj"]
        # deterministic_simulations/lbj/rbc.mod: the model's own functions (no bytecode)
        txt = bc_data("lbj_rbc.mod")
        m0 = bc_build(txt)
        r0 = bc_pf(m0; stack_solve_algo=0, periods=400)
        r1 = bc_pf(m0; stack_solve_algo=1, periods=400)
        r6 = bc_pf(m0; stack_solve_algo=6, periods=400)
        @test r0.endo_simul ≈ bc_mat(L["rbc_y0"]) rtol = 1e-9
        @test r1.endo_simul ≈ bc_mat(L["rbc_y1"]) rtol = 1e-9
        @test r6.endo_simul ≈ bc_mat(L["rbc_y6"]) rtol = 1e-9
        @test occursin("LBJ", r1.solver) && r1.iterations == Int(L["rbc_it1"][1])
        # the same with the MEX file's evaluate (model(bytecode), not block)
        t = replace(rbc_text("stack_solve_algo=1"), "model(block,bytecode,cutoff=0)" => "model(bytecode)")
        rb = bc_pf(bc_build(t))
        @test rb.endo_simul ≈ bc_mat(L["rn1_y"]) rtol = 1e-9
    end

    @testset "ls2003: markowitz and minimal_solving_periods are passed on and give Octave's path (block and not)" begin
        for (blk, key, opts) in ((1, "blk_d", ""), (1, "blk_m2", "markowitz=20,"), (1, "blk_mp", "markowitz=3, minimal_solving_periods=5,"),
                                 (1, "blk_p2", "minimal_solving_periods=18,"), (0, "noblk_d", ""), (0, "noblk_m1", "markowitz=0.0001,"),
                                 (0, "noblk_m2", "markowitz=20,"), (0, "noblk_p1", "minimal_solving_periods=1,"))
            body = replace(bc_data("block_ls2003.mod"), "perfect_foresight_solver(no_homotopy," => "perfect_foresight_solver(no_homotopy, $opts")
            head = "@#define block = $blk\n@#define bytecode = 1\n@#define use_dll = 0\n@#define solve_algo = 2\n@#define stack_solve_algo = 0\n@#define preconditioner = \"\"\n"
            r = bc_pf(bc_build(body; macros=head))
            @test r.endo_simul ≈ bc_mat(BC_OCT["options"][key]) rtol = 1e-6
        end
    end
    @testset "stack_solve_algo 2 and 3 (GMRES/BiCGStab, three preconditioners) against Octave 8.4 (rbc_det5 without the bytecode option)" begin
        txt = replace(bc_data("bytecode_rbc_det5.mod"), "model(block,bytecode,cutoff=0)" => "model(cutoff=0)")
        # (options, Octave's Capital at columns 151 and 301, its iterations and final error)
        cases = (("stack_solve_algo=2", 20.872168692846902, 20.893052394205544, 4, 3.87419e-6),
                 ("stack_solve_algo=3", 20.872168669290513, 20.893052393419538, 4, 5.63978e-6),
                 ("stack_solve_algo=2, preconditioner=block_diagonal_lu, block_diagonal_lu_nperiods=20", 20.872168697533724, 20.89305239429007, 4, 4.79325e-6),
                 ("stack_solve_algo=2, preconditioner=incomplete_lu", 20.872168672359905, 20.893052393519248, 4, 5.6961e-6),
                 ("stack_solve_algo=3, preconditioner=incomplete_lu", 20.872168672359905, 20.893052393519248, 4, 5.6961e-6))
        for (opts, c151, c301, iters, err) in cases
            m = bc_build(replace(txt, "perfect_foresight_solver;" => "perfect_foresight_solver($opts);"); name="itm")
            r = bc_pf(m)
            @test r.iterations == iters
            @test r.max_residual ≈ err rtol = 1e-4
            @test r.endo_simul[1, 151] ≈ c151 rtol = 1e-11
            @test r.endo_simul[1, 301] ≈ c301 rtol = 1e-11
        end
        # Octave also stops on BiCGStab with the block-diagonal preconditioner (same message)
        m = bc_build(replace(txt, "perfect_foresight_solver;" => "perfect_foresight_solver(stack_solve_algo=3, preconditioner=block_diagonal_lu, block_diagonal_lu_nperiods=20);"); name="itm")
        @test_throws JDyn.PerfectForesightError bc_pf(m)
    end
end

end
