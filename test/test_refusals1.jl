# Refusals pass 1 (docs/REFUSALS.md items 4, 6, 1, 8, 13). The .mod files are Dynare 7.2's tests (test/ref_refusals1); several check
# themselves against a hand-made solution inside the file (strict equality), so running them without error is the test.
include("common.jl")

const RF1 = joinpath(@__DIR__, "ref_refusals1")

function rf1_dir(files...)
    d = mktempdir()
    for f in files
        cp(joinpath(RF1, f), joinpath(d, f))
    end
    d
end
rf1_dyn(d, f) = with_logger(NullLogger()) do
    JDyn.dynare(joinpath(d, f))
end
rf1_run(files...) = rf1_dyn(rf1_dir(files...), first(files))

@testset "refusals1" begin
    @testset "#4 pfwee learnt_in as a date (first/last_simulation_period of the setup)" begin
        for f in ("pfwee_learnt_in_dseries.mod", "pfwee_learnt_in_dseries_bare_1st_period.mod")
            ws = rf1_run(f, "pfwee_learnt_in.inc")
            @test size(ws.oo_.endo_simul, 2) == 9
        end
    end

    @testset "#6 initval_file(series=, first_obs=, last_obs=, nobs=, first/last_simulation_period=) and histval_file" begin
        # dseries of the workspace with dates for first/last_simulation_period; the file checks nothing itself, so look at the path
        ws = rf1_run("ramst_initval_file_with_dseries.mod")
        @test size(ws.oo_.endo_simul, 2) == 202                  # 200 quarters between 2000Q3 and 2050Q2, one lag, one lead
        @test ws.oo_.deterministic_simulation.status == true
        # the file's own checks: oo_.initval_series dates and values, and the simulation against the auxiliary-variable version
        d = rf1_dir("sim_exo_lead_lag.mod", "sim_exo_lead_lag_initvalf.mod")
        rf1_dyn(d, "sim_exo_lead_lag.mod")
        ws = rf1_dyn(d, "sim_exo_lead_lag_initvalf.mod")
        @test ws.oo_.deterministic_simulation.status == true
        # histval_file (fs2000, the file smoother2histval/fs2000_simul with M_.params and the histval file of Dynare's own run): the file
        # asserts that endo_simul(:, 1) holds y(0) and the lag auxiliary variable holds y(-1)
        ws = rf1_run("fs2000_simul_params.mod", "fs2000_histval.mat")
        @test size(ws.oo_.endo_simul) == (18, 102)
        @test ws.oo_.endo_simul[13, 1] ≈ 1.066154947121841 atol = 1e-10      # Dynare 7.2 (Octave) gives this to 3e-14
        @test ws.oo_.endo_simul[13, 51] ≈ 1.0266699675395434 atol = 1e-8
    end
    @testset "#1 pac.print / var_expectation.print write the .inc files that substitution.mod includes" begin
        d = mktempdir()
        for f in ("example1.mod", "substitution.mod")
            cp(joinpath(RF1, "ve6", f), joinpath(d, f))
        end
        rf1_dyn(d, "example1.mod")
        d2 = joinpath(d, "example1", "model", "var-expectations")
        @test isfile(joinpath(d2, "varexp-parameters.inc")) && isfile(joinpath(d2, "varexp-expression.inc"))
        ws = rf1_dyn(d, "substitution.mod")      # includes the files and asserts the simulation matches
        @test ws !== nothing
    end
    @testset "#8 get_ar_ec_matrices / get_companion_matrix_legacy, feval of <fname>.trend_component_ar_a0" begin
        # each file checks oo_.var / oo_.trend_component .ar, the companion matrix and the generated function against the matrices it drew
        for f in ("legacy_vm1.mod", "legacy_tcm1.mod", "tcm6.mod")
            d = mktempdir()
            cp(joinpath(RF1, "tcm", f), joinpath(d, f))
            ws = rf1_dyn(d, f)
            @test ws !== nothing
        end
    end
    @testset "#13 marginal linearization with expectation errors runs (status true, 202 columns)" begin
        ws = rf1_run("pfwee_homotopy_marginal_linearization.mod", "pfwee_homotopy.inc")
        @test size(ws.oo_.endo_simul, 2) == 202
        @test ws.oo_.deterministic_simulation.status == true
    end
end
