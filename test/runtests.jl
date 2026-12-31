# Run all test files in one Julia session (each in its own module, as when run alone):
#   julia --project=. test/runtests.jl [file ...]      (or Pkg.test())
const ALL_TESTS = ["test_matlab.jl", "test_mech3.jl", "test_first_order.jl", "test_examples.jl", "test_loop.jl", "test_moments.jl",
                        "test_auxiliary.jl", "test_loglinear.jl", "test_review.jl", "test_plotting.jl", "test_korder.jl", "test_moments_order2.jl",
                   "test_occbin.jl", "test_occbin_options.jl", "test_estimation.jl",
                   "test_perfect_foresight.jl", "test_smoother.jl", "test_shock_decomposition.jl", "test_forecast_decompositions.jl", "test_results.jl", "test_matlab_driver.jl", "test_review_findings.jl", "test_review2_findings.jl", "test_results_estimation.jl", "test_perf_seeds.jl", "test_kalman_default.jl", "test_gc_policy.jl", "test_file_readers.jl",
                   "test_forecast.jl", "test_option_policy.jl", "test_option_fields.jl", "test_optimizers.jl", "test_optimizers_exact.jl", "test_occbin_estimation.jl", "test_occbin_fast.jl", "test_command_sequences.jl", "test_large_model.jl", "test_occbin_smoother_opts.jl", "test_occbin_lines.jl", "test_occbin_plots.jl", "test_occbin_ppf.jl", "test_occbin_is.jl", "test_occbin_posterior_bands.jl", "test_tape.jl", "test_tiles.jl", "test_parallel_chains.jl", "test_acceptance_smoke.jl",
                   "test_nonlinear_estimation.jl", "test_nonlinear_corrected.jl", "test_pac.jl", "test_optimal_policy.jl", "test_dseries.jl", "test_datainputs.jl", "test_posterior.jl", "test_posterior_density_repeats.jl", "test_ports7.jl", "test_r5.jl", "test_r4.jl", "test_samplers.jl", "test_refusals2.jl",
                   "test_parity_steady.jl", "test_parity_homotopy.jl", "test_parity_moments3.jl", "test_parity_varexo_det.jl", "test_parity_epilogue.jl", "test_parity_corrmat.jl", "test_parity_het.jl", "test_parity_external.jl", "test_dsge_var.jl", "test_identification.jl", "test_identification_order.jl", "test_white_spectrum.jl", "test_ident_checks.jl", "test_draw_arrays.jl", "test_third_order.jl", "test_max_rule_size.jl", "test_bvar.jl", "test_heterogeneity.jl", "test_ms_sbvar.jl", "test_bgp.jl", "test_reporting.jl", "test_semistructural.jl", "test_skewed_shocks.jl", "test_skewed_moments.jl", "test_partial_info.jl", "test_gsa.jl", "test_plots.jl", "test_plots_auto.jl", "test_matlab_graphics.jl", "test_gaps_interp.jl", "test_gaps_data.jl", "test_gaps_ramsey_constraints.jl",
                   "test_parity2_occbin.jl", "test_parity2_dseries.jl", "test_parity2_results.jl", "test_parity3_loglinear.jl", "test_gaps_backward.jl", "test_gaps_ep.jl", "test_parity5.jl", "test_steadystate_jl.jl",
                   "test_o1.jl", "test_obc.jl", "test_obc_news.jl", "test_obc_ho.jl", "test_obc_estimation.jl", "test_occbin_memo.jl", "test_pkf_gaps.jl", "test_regime_ties.jl", "test_scaled_solution.jl", "test_obc_horizon.jl", "test_obc_formulation.jl", "test_obc_regime_ho.jl", "test_obc_cubature_rule.jl", "test_obc_accuracy.jl", "test_obc_irf.jl", "test_obc_pf.jl", "test_obc_ahead.jl", "test_obc_enkf.jl", "test_obc_lean.jl", "test_parity6.jl", "test_refusals1.jl", "test_bugs1.jl", "test_ports1.jl", "test_fidelity1.jl", "test_fidelity2.jl", "test_dynare_bugs.jl", "test_ports2.jl", "test_octave_quantiles.jl", "test_bytecode.jl", "test_ports4.jl", "test_fidelity4.jl", "test_ports5.jl", "test_fidelity5.jl", "test_compile.jl", "test_ports6.jl", "test_blocks.jl", "test_analytic.jl", "test_discretion.jl", "test_r6.jl", "test_r2.jl", "test_r3.jl", "test_m2.jl", "test_m1.jl", "test_m3.jl", "test_o2.jl", "test_r3b.jl", "test_toolbox_refusals.jl", "test_model_cache.jl", "test_dsave.jl", "test_precompile_list.jl", "test_complex.jl", "test_eis.jl", "test_dynare_functions.jl", "test_interp_oo_values.jl", "test_bugs3.jl", "test_dynare_review.jl", "test_review_est.jl", "test_review_sol.jl", "test_bugs4_est.jl", "test_user_report.jl", "test_dynare_callable.jl", "test_bugs4.jl", "test_rulings4.jl", "test_rulings5.jl", "test_sampler_fields.jl", "test_zero_step.jl", "test_block_status.jl", "test_mex_memory.jl", "test_mom.jl", "test_mom_rulings.jl", "test_options_estimation.jl",
                   "test_optrest.jl", "test_optrest_dseries.jl", "test_optrest_shockdec.jl", "test_optrest_run.jl", "test_smc_samplers.jl", "test_nonlinear_options.jl", "test_pruned_moments.jl", "test_endogenous_prior.jl", "test_rulings_29dec.jl", "test_rulings_29dec_b.jl", "test_rulings_29dec_c.jl", "test_rulings_29dec_night_b.jl", "test_palettes.jl", "test_rulings_30dec.jl", "test_het_bound_filters.jl", "test_rulings_30dec_midday.jl", "test_mom_standard_errors.jl", "test_report25.jl", "test_rulings_30dec_afternoon.jl", "test_slice_tied_states.jl", "test_smoothed_initial_state.jl", "test_audit2_b.jl", "test_rulings_31dec.jl", "test_polynomial_rules.jl"]
# Memory: JIT-compiled code is never freed, so one process running every file grows to 3.5 GB (docs/MEMSAVE.md). With no arguments the
# files run in a few child processes in turn: a child stops after the file that takes its resident memory above JDYN_TEST_RECYCLE_MB
# (default 1500) and the next child continues. JDYN_TEST_RECYCLE_MB=0 runs everything in this process (the old behaviour); with file
# arguments everything runs in this process.
_vmrss_mb() = (for l in eachline("/proc/self/status"); startswith(l, "VmRSS") && return parse(Int, split(l)[2]) / 1024; end; 0.0)
const RECYCLE_MB = parse(Float64, get(ENV, "JDYN_TEST_RECYCLE_MB", "1500"))
const IS_CHILD = haskey(ENV, "JDYN_TEST_CHILD")
function _run_chunked()
    todo = copy(ALL_TESTS); bad = String[]
    while !isempty(todo)
        st = tempname()
        cmd = addenvs(`$(Base.julia_cmd()) --project=$(Base.active_project()) $(@__FILE__) $todo`,
                      "JDYN_TEST_CHILD" => st, "JDYN_TEST_RECYCLE_MB" => string(RECYCLE_MB))
        run(ignorestatus(cmd))
        isfile(st) || (push!(bad, "child process of " * todo[1]); break)
        done, failed_here = let l = readlines(st); (parse(Int, l[1]), l[2:end]); end
        append!(bad, failed_here)
        rm(st)
        todo = todo[done+1:end]
    end
    isempty(bad) || (println("failed: ", join(bad, ", ")); exit(1))
    println("all passed"); exit(0)
end
addenvs(cmd, kv...) = setenv(cmd, merge(Dict{String,String}(ENV), Dict{String,String}(kv...)))
isempty(ARGS) && !IS_CHILD && RECYCLE_MB > 0 && Sys.islinux() && _run_chunked()
failed = String[]
done = 0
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
    if IS_CHILD && RECYCLE_MB > 0 && Sys.islinux()
        mod = nothing; GC.gc()
        global done += 1
        if _vmrss_mb() > RECYCLE_MB && done < length(ARGS)
            println("--- ", round(Int, _vmrss_mb()), " MB resident after ", f, ": the next file runs in a new process")
            break
        end
    end
end
if IS_CHILD
    open(ENV["JDYN_TEST_CHILD"], "w") do io; println(io, done); foreach(f -> println(io, f), failed); end
    exit(0)
end
isempty(failed) || (println("failed: ", join(failed, ", ")); exit(1))
println("all passed")
