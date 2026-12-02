# Run all test files in one Julia session (each in its own module, as when run alone):
#   julia --project=. test/runtests.jl [file ...]      (or Pkg.test())
const ALL_TESTS = ["test_matlab.jl", "test_first_order.jl", "test_examples.jl", "test_loop.jl", "test_moments.jl",
                        "test_auxiliary.jl", "test_loglinear.jl", "test_review.jl", "test_plotting.jl", "test_korder.jl", "test_moments_order2.jl",
                   "test_occbin.jl", "test_occbin_options.jl", "test_estimation.jl",
                   "test_perfect_foresight.jl", "test_smoother.jl", "test_shock_decomposition.jl", "test_results.jl", "test_matlab_driver.jl", "test_review_findings.jl", "test_review2_findings.jl", "test_results_estimation.jl", "test_perf_seeds.jl",
                   "test_forecast.jl", "test_option_policy.jl", "test_optimizers.jl", "test_optimizers_exact.jl", "test_occbin_estimation.jl", "test_acceptance_smoke.jl",
                   "test_nonlinear_estimation.jl", "test_pac.jl", "test_optimal_policy.jl", "test_dseries.jl", "test_posterior.jl", "test_samplers.jl", "test_refusals2.jl",
                   "test_parity_steady.jl", "test_parity_homotopy.jl", "test_parity_moments3.jl", "test_parity_varexo_det.jl", "test_parity_epilogue.jl", "test_parity_corrmat.jl", "test_parity_het.jl", "test_parity_external.jl", "test_dsge_var.jl", "test_identification.jl", "test_plots.jl", "test_plots_auto.jl", "test_matlab_graphics.jl", "test_gaps_interp.jl", "test_gaps_data.jl", "test_gaps_ramsey_constraints.jl",
                   "test_parity2_occbin.jl", "test_parity2_dseries.jl", "test_parity2_results.jl", "test_parity3_loglinear.jl", "test_gaps_backward.jl", "test_gaps_ep.jl", "test_parity5.jl", "test_steadystate_jl.jl",
                   "test_obc.jl", "test_obc_news.jl", "test_obc_ho.jl", "test_obc_estimation.jl", "test_occbin_memo.jl", "test_obc_horizon.jl", "test_obc_formulation.jl", "test_obc_regime_ho.jl", "test_obc_cubature_rule.jl", "test_parity6.jl", "test_refusals1.jl", "test_bugs1.jl"]
failed = String[]
for f in (isempty(ARGS) ? ALL_TESTS : ARGS)
    println("=== ", f)
    mod = Module(Symbol(splitext(f)[1]))
    Core.eval(mod, :(include(x) = Base.include($mod, x)))
    try
        Base.include(mod, joinpath(@__DIR__, f))
    catch e
        push!(failed, f)
        println("FAILED: ", first(sprint(showerror, e), 500))
    end
end
isempty(failed) || (println("failed: ", join(failed, ", ")); exit(1))
println("all passed")
