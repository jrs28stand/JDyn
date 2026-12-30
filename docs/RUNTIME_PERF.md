# Runtime performance and memory (branch runtime-perf, from main 8ee0d22)

Rule kept throughout: bit for bit, or behind an option that defaults to Dynare's behaviour. Everything below is bit-identical to main.
Machine: 2 cores, 7 GB; one Julia process at a time; benchmarks single-threaded (`OMP/OPENBLAS/JULIA_NUM_THREADS=1`).

## What changed
1. **MCMC memory blow-up (Trend_prefilter_MC, Trend_prefilter_first_obs_MC, Trend_loglin_no_prefilt_first_obs_MC).** Not the Metropolis run
   (400 draws take 5 s) and not the 100 stored smoother draws (2.6 MB each). The posterior stage computed, for every smoothed/updated/
   constant/trend/filtered series, the 512 x 2 x T kernel density (`moments_posterior_density.indicator` is on by default): 82 MB per
   variable at T = 10,000, about 27 series, held twice (SeriesDistribution plus the copy in `oo_`) plus permutedims temporaries.
   Fix (src/posterior_moments.jl): `LazyDensity <: AbstractArray{Float64,3}` keeps the draws (draws x periods) and computes the identical
   array on first read (one cached); used only when 2*gridpoints*T >= 2e6 elements, shorter series stay ordinary arrays. The acceptance
   worker (like Octave's `accept_save`) drops arrays over 5e6 elements without materialising them. Draw stacking is done in place
   (no cat/permutedims/index copies). Side effect: the 100 x 10,000 posterior smoother stage no longer spends ~75 s on densities nobody reads.
2. **Kalman filter** (src/kalman.jl `kalman_filter`, no missing data, 2-d QQ): preallocated work matrices/vectors, same BLAS calls
   (`mul!` on plain `Matrix`; `T*X*Tt` is `(T*X)*Tt`, as `_tri_matmul` does for square operands).
3. **steady_state_reuse** (default on, exact; `JDyn.STEADY_STATE_REUSE[] = false` or env `JDYN_STEADY_STATE_REUSE=0` to recompute at
   every evaluation). JDyn's steady state does not warm-start from the previous evaluation (it starts from initval / steady_state_model),
   so the steady state and first-order solution are a function of (model parameters, exo steady state, initval, qz options) and are reused
   when only shock / measurement-error parameters move (coordinates of numerical gradients and Hessians, Gibbs-type steps). Little effect
   in RWMH (all parameters move).
4. `JDYN_MEMTRACE=1` prints live/max-RSS checkpoints (/tmp/memtrace.log) in the MCMC stage and the posterior smoother.

## Exactness checks
* Trend_prefilter_MC reduced (20 draws, P_obs, steps 1,2; 193 oo_ entries incl. 21 lazy density arrays): bitwise equal to main
  (only the optimiser runtime differs).
* kalman_filter on 5 random systems (plain, missing data, 3-d QQ): bitwise equal lik vectors.
* B11/B13/B14 fingerprints (loglik, mode, posterior mean): sha1 of the bits equal before and after.
* Full test suite on the branch (default workload, fresh process): all passed.

## Memory (accept worker, fresh process, peak RSS of the whole worker incl. warm-up)
| file | main | branch |
|---|---|---|
| Trend_prefilter_MC | killed (OOM) after ~370 s, 4.6-6.2 GB | ok, 2.08 GB |
| Trend_prefilter_first_obs_MC | killed, 4.8 GB | ok, 1.68 GB |
| Trend_loglin_no_prefilt_first_obs_MC | killed, 4.9-5.5 GB | ok, 1.73 GB |
| other Trend_*_MC (run with --all) | n/a | ok, 1.8-2.1 GB |
| filter_step_ahead/fs2000_filter_step_ahead_bayesian | 1.51 GB | 1.34 GB |
| smoother2histval/fs2000_smooth | 1.53 GB | 1.47 GB |
| TaRB/fs2000_tarb, fs2000ns_uncorr_ME | 0.74, 0.85 GB | 0.78, 0.86 GB |

About 1.6-1.9 GB of every number is the worker's JIT compile footprint (the first estimation call compiles for 100+ s), not data.
Verdicts of the three files stay `wrong` for `posterior_std_at_mode` NaN fields (not chased).

## Tier-2 benchmarks (bench/rperf/bench.jl; cold = first call in fresh process, warm = median)
| bench | main cold / warm / alloc | branch cold / warm / alloc |
|---|---|---|
| B11 Smets-Wouters 2007 loglik (40 states, 7 obs, 230 per.) | 4.6 ms / 4.4 ms / 10.7 MB | 3.0 ms / 2.8 ms / 1.8 MB |
| B13 fs2000 posterior mode, dynare() end to end | 7.59 s / 0.648 s / 347 MB | 8.61 s / 0.586 s / 121 MB |
| B14 fs2000 RWMH 2 x 20,000, dynare() end to end | 28.5 s / 19.57 s / 27.0 GB | 22.9 s / 11.73 s / 7.3 GB |

(B14 cold is dominated by compilation; Octave re-timing not done.) B11 needs three unused SW parameters set (ccs, cinvs, crdpi are
NaN in the file; JDyn rejects NaN parameters, Dynare's own run accepts them): the bench sets them to 0.

## Full acceptance sweep (--jobs 1, Octave RNG) vs /home/claude/accept_perf2, same scope
Verdicts (846): match 360 -> 363, wrong 137 = 137, partial 74 -> 73, port-error 36 -> 34. No lost matches. Changes:
Trend_prefilter_MC port-error -> wrong (now runs; NaN std fields), OSR_planner_objective, osr_example_param_bounds wrong -> match,
osr_obj_corr_algo_9 port-error -> match (not touched by this work; earlier-sweep noise/other main changes), optimizers/fs2000_9
partial -> wrong: main 8ee0d22 gives the same output as the branch sweep; the mode_compute=9 (CMA-ES) run is not reproducible
(one rerun gave log density 1210.7 instead of 1115.5), so it is noise, not a regression.
Tier-1 timing (571 files with a first_s in both): sum first_s 2371 s -> 1465 s (mostly the three Trend files, 249/352/killed ->
40/25/26 s, and a lower compile load on the run order); sum second_s 636 -> 602 s. Warm gains: fs2000ns_uncorr_ME 17.9 -> 0.8 s (earlier
sweep ran it concurrently), fs2000_tarb 9.3 -> 5.3, fs2000_8 3.8 -> 1.8. A/B on kalman_initial/fs2000_kalman_initial (main vs branch vs main):
33.1 / 31.7 / 31.3 s second_s, i.e. the apparent +15% on the smoother-heavy files in the table is run-to-run noise.
Slowest by first_s now: fs2000_filter_step_ahead_bayesian 42 s, Trend_prefilter_first_obs_MC 40, fs2000_kalman_initial 40, dynrbc 39,
NKM_0_std_shocks 36, fs2000_smooth 33, Trend_prefilter_MC 26, Trend_loglin_no_prefilt 25, ls2003_bayesian 19, rbcii 17 (full list in the sweep json).

## Tried / not done
* parallel_workers: done in December 2026 with Julia threads (see the round perf48 below).
* Rewriting `_smoother_multivariate` (allocates ~400 MB per 10,000-period draw: P as a 3-d array, per-period matrices) and the
  per-draw `smooth()` result: not done; exactness risk and no longer the bottleneck after the density fix.
* Lyapunov back-substitution, Schur caching, GIRF batching: did not appear above ~7% in profiles (B14), not done.

## Further ideas seen in profiles
1. Smoother over draws: preallocate P/a/L per call (400 MB garbage per call), reuse across draws.
2. `_forecast_error_inverse` with pp >= 3 does two LU factorisations per period (`inv` then `det`); one shared LU is bit-identical for non-triangular F (B11: ~8%).
3. `first_order`/`solve_linear_re` allocate ~150 KB per call (B14: 36% of time is solve); in-place QZ/Jacobian buffers.
4. First-call compile is 100+ s for an estimation file in a fresh process; widening the precompile workload (prefilter, smoother, MH paths) would cut cold times and the 1.6 GB compile footprint.
5. `dynare()` interprets the MATLAB data generation in the Trend files (~18% of their warm time).


# Round perf1 (16 Dec 2026): profiling round's easy wins and the in-process model cache

Rule kept: bit for bit in both modes (default and Octave mode, `JDYN_OCTAVE_EXACT=1`). Profile: `/home/claude/work/tools/docs/jdyn-profile-16dec.md`.
Fixes 1-7 (one commit each) change no arithmetic; fix 8 is the model cache below. Evidence and timings: "Measurements" at the end of this section.

## The model cache (fix 8)
`load_model_functions` (src/model.jl) evaluates the preprocessor's Julia output into a fresh module per `dynare()` call, and each generated
function (`SparseDynamicG1!`, `G2`, `G3`, their `TT` functions, the static ones) is compiled on its first call: 50-80% of a warm call of
a small model was this compile (fs2000k3_p 79%, fs2000_ssfile 56-72%, use_dll 53%). The modules are a pure function of the generated
text, so they are now kept and reused:
* **Key**: the names and contents of every `*.jl` file of the preprocessor's `julia/` folder (dynamic and static functions, their
  derivatives, `SteadyState2.jl`, the parameter derivatives), the mode (default / Octave), and in Octave mode the contents of the model's
  `octave_m` files that are translated into the residual and Jacobian functions; two independent 64-bit hashes of that list.
* **Value**: the model module and the steady_state_model module (and whether the Octave-mode translation was missing, so its warning is
  given again on a hit). `ModelFunctions`, the sparse layouts, parameters, steady state, options and every other input are per run.
* **Not cached**: a model with MATLAB helper functions passed into the generated code (`helpers`) or with external functions (the
  `_EXT` rewrite binds run-time objects); the precompile workload (`_generating()`). MATLAB function files that the steady_state_model block
  calls and `_steadystate.m` files are read at run time as before, so an edit of them is seen by the next run (tested).
* The planner objective's functions (`planner_objective`, `objective_sparse_derivs`), which `discretionary_policy`, `ramsey_model` and
  `evaluate_planner_objective` compile from the `static_model_simple` block, are cached the same way, keyed by their generated source text
  (up to 4n entries).
* **Size**: `JDYN_MODEL_CACHE=<n>` (read when the package is loaded; default 32; `0` = off), `set_model_cache_size!(n)` (a smaller value
  evicts down to it at once, least recently used first), `clear_model_cache!()`, `model_cache_info()` (size, entries, hits, misses);
  `release!()` empties it. A changed `.mod` file, a different `-D` macro define or another model gives other generated text and misses.
* With `@nospecialize` on `_pf_eval_periods!` / `_po_call` (fix 2), a cache hit compiles nothing: `@timed` compile time of the second and
  third calls is 0.000 s for fs2000_ssfile (both modes), fs2000k3_p and use_dll (it was 0.50, 1.50 and 0.13 s).
* During development with Revise, a change of `MODEL_ARITH_DEFS`/`RUNTIME_DEFS` is not seen by cached modules: call `clear_model_cache!()`.

Tests: test/test_model_cache.jl (hit, miss on an equation edit, a parameter-only edit hits and gives the new results, Octave mode cached
apart, sizes 0 / 1 (a second model evicts the first) / 32, shrinking evicts, `release!()`, a helper .m edit is seen, results bit for bit
those of an uncached run in both modes).

## Fixes 1-7 (one commit each)
1. **libm** (src/octave_arith.jl): `_gexp/_glog/_gpow/_glog10/_glog2` call glibc through typed `Ref{Ptr{Cvoid}}` pointers set in `__init__`
   (`_init_libm!`), instead of a `Ref{Any}` tuple read and a generic `ccall` per call (263 ns -> 9.7 ns for pow). Same glibc functions in
   both modes (Jacob, 16 Dec: Julia's Base functions were measured slower than typed glibc, pow 19-24 ns vs 9.7 ns, so glibc stays the
   default). Follow-up commit: the wrappers are `@noinline`, because inlined `ccall`s at every exp/log/pow of the generated derivatives
   made them slower to compile (FV2011 +0.36 s per load) without a run-time gain.
2. **`@nospecialize`** on the generated-function arguments of `_pf_eval_periods!` and `_po_call`: no recompilation of these helpers for
   every model load (the generated functions are still called once per period; the dynamic call costs far less than their evaluation).
3. **Reduction solvers** (src/reduction.jl, src/reflapack.jl): `cycle_reduction` and `logarithmic_reduction` work in place (views of
   column blocks, `mul!`/`ldiv!`/`_rdgemm!` into buffers swapped between iterations, `lu!` + `getrs` as `lu` + `\` did, the block norm on a
   copied `Matrix` as before so the reduction order of `sum(abs, ...; dims=1)` is unchanged). `_rdgemm`, `_rdgemv`, `_rdgemm_acc` no longer
   copy a `Matrix{Float64}` operand; `_rdgemm`'s output is `undef` (the reference dgemm with beta = 0 sets C to zero itself, also for k = 0).
4. **Identification spectrum** (`_id_get_jacobians`): the `[:, :, j]` slices of dA, dB, dC, dD, dVarinov (and `-dA`) are taken once,
   outside the frequency loop; `-inv_` once per frequency. The expressions (and Julia's three-factor `*` association) are unchanged.
5. **Conditional forecasts**: `k`, `inv(A)`, `mv[k, :]`, `mu[:, k]` and the targets of each constrained period are computed once per
   forecast (`_cf_period_data`) instead of once per replication.
6. **MEX marshalling** (src/mex.jl): `_msym` caches the `dlsym` pointers per library handle; `Vector/Matrix{Float64}` arguments are passed
   to `jdyn_mx_double` (which copies) without a Julia-side copy. The fixed `ghx`, `ghu` of `_simulate2_octave`'s matrix-vector products are
   no longer copied per period either (fix 3's `_rdgemv`).
7. **`disclyap_fast`** (both modes): buffers swapped each sweep, `mul!(AP, A0, P0); mul!(APA, AP, A0')` = Julia's `(A0*P0)*A0'`,
   `max |P1 - P0|` without the temporary (NaN-propagating as `maximum`); Octave mode: `_rdgemm!`/`_rdgemm_acc!` into buffers.

Not done (next week): tiered compilation of generated code, the interpreter's `oo_` deepcopy, the persistent arithmetic module.

## Measurements (perf1)
**Bit identity.** (a) Old-vs-new on the functions themselves, the base commit's definitions evaluated under other names in the same session
and the same inputs, compared with `reinterpret(UInt64, ...)`: cycle and logarithmic reduction (n = 1, 2, 3, 5, 17, 60, 180, three seeds,
`check` on and off, a singular A1, a max_it stop, both modes) plus `_rdgemm`/`_rdgemm_acc`/`_rdgemm!`/`_rdgemv` on 28 shapes: 348/348;
`disclyap_fast`/`disclyap_fast_octave` (n = 1-120, three tolerances, NaN input, both modes): 135/135; `_conditional_forecast_core`
(4 random problems, 50 replications, NaN targets): 28/28 outputs; glibc wrappers against direct glibc calls on 1e5 draws x 5 functions
(edge cases: negative bases, infinities, NaN, signed zeros), both modes: identical. (b) End to end: `oo_`, `M_.params` and every
`.mat` file the run writes (the identification files, including `dSPECTRUM` and `STO_dSPECTRUM`) of the 10 flagged files, default mode
and Octave mode with Dynare's bugs reproduced, before (af16917) and after: all entries bit-identical (with fixes 1-7; again with fix 8,
first call = cache miss and second call = cache hit; again with the fix-1 follow-up on 6 files).

**Warm calls** (median of 3-7 after one warm-up, dev runner, 2-core machine otherwise idle; one session for the first five columns;
walsh from earlier sessions). "f1" = fix 1 only (its first, inlined form: compile of FV2011/example2 inflated); "1-7" = fixes 1-7 with
the model cache off; "cache" = all fixes, cache hit.

| file (mode) | base | f1 | 1-7 | cache | main effect |
|---|---|---|---|---|---|
| ep/rbc2 (default) | 1.442 s | 0.813 | 0.924 | 0.617 | fix 1: -44%; fix 8 |
| ep/rbc2 (Octave) | 1.509 | 0.921 | 0.915 | 0.627 | fix 1: -39% |
| steady_state_operator/use_dll | 0.298 | 0.283 | 0.226 | 0.061 | fix 2: compile 0.20 -> 0.12 s; fix 8 |
| discretionary_policy/dennis_1 | 0.182 | 0.166 | 0.189 | 0.057 | fix 2 no change (objective compile); fix 8 |
| stochastic_simulations/pruning/fs2000k3_p | 1.618 | 1.668 | 1.635 | 0.125 | fix 8 (G3 compile 1.2 s) |
| identification/.../forward_looking_varobs_x | 1.474 | 1.462 | 1.139 | 1.004 | fix 4: -22%, 631 -> 488 MB |
| identification/.../fs2000_corr (Octave) | 10.54 | 11.01 | 8.50 | 6.97 | fix 4: -20%, 8.47 -> 7.55 GB |
| conditional_forecasts/6/fs2000_cal | 1.183 | 1.153 | 1.141 | 0.511 | fix 5: within noise (816 -> 733 MB); fix 8 |
| stochastic_simulations/example2_simul_replic (Octave) | 1.424 | 1.525 | 1.236 | 0.834 | fix 6 (+3): -13%, 1300 -> 1057 MB |
| decision_rules/third_order/FV2011 | 1.685 | 1.938 | 1.528 | 1.003 | fix 7: -9%, 948 -> 739 MB; fix 8 |
| decision_rules/first_order/walsh (default) | 43.2 | 45.1 | 23.9 | 19.8 | fix 3: -45%, 27.6 -> 9.3 GB |
| decision_rules/first_order/walsh (Octave) | 99.6 | | 65.9 | | fix 3: -34%, 40.6 -> 10.4 GB |
| steady_state/fs2000_ssfile (default / Octave) | | | 0.721 / 0.977 | 0.093 / 0.261 | fix 8 |

Compile share on the third call (cache off -> on): fs2000_ssfile 56% -> 0% (Octave mode 46% -> 0%), fs2000k3_p 79% -> 0%, use_dll 55% -> 0%.

# Round perf48 (23 to 25 December 2026): repeat calls and first calls

Loading and first calls are in `docs/BUILD_PERF.md`, section 12. This section is about the running time of code that is already compiled. The default mode may differ
from Octave mode in the last digits where a formula was regrouped; Octave mode keeps Dynare's order of operations and its bits.

## What changed

| Where | Change | Effect |
|---|---|---|
| Garbage collection | Full collections wait until memory has really grown | up to half of a run's time |
| `stack_solve_algo=7`, block models | A block evaluates only its own periods; UMFPACK's analysis is kept between Newton steps | Smets-Wouters file 9.8 to 1 s |
| Simulations at orders 2 and 3 (default mode) | Folded tensors, whole blocks of periods | 3 to 15 times faster |
| OccBin | One compiled function per constraint for all periods, kept with the model cache | same bits |
| Particle and ensemble filters with a bound | See `docs/OBC_PARTICLE.md`, Speed | 1.5 to 3 times faster, 65% less memory |
| Identification, spectrum criterion | One real matrix product for all parameters at a frequency | `fs2000_corr` 5.5 to 3.4 s |
| Backward models | Only the Jacobian of the current variables is built | `shock_decomp_backward` 2.6 to 2.0 s |
| HP filter of long series | Five-diagonal solver written out (`_penta_solve!`) instead of a general sparse Cholesky factorisation | 2.5 million observations in 0.1 s and 80 MB |
| OccBin likelihoods (piecewise Kalman filter and inversion filter) | A solver of their own (`occbin_fast.jl`): rules with the states' columns only and from a system of the size of the states, a guess tested on the variables that the constraints read, guesses as bits, the periods after the last binding one from one product. Same regimes and error codes as `simulate` (`test/test_occbin_fast.jl`) | NKM, 120 periods: 80 to 280 ms down to 3.3 to 4 ms (22 ms where the guesses need 3,300 rules); two constraints: 240 to 7 ms |
| Extended path, stacked systems | LU factorisation written for their structure (`stacked_lu.jl`, after pydyn's), kept between Newton steps; the Jacobian's temporary terms are used for the residuals too; non-zeros placed directly | `ep/hybrid/rs` 25.8 to 7.0 s |
| Cycle reduction, logarithmic reduction | Only the columns of the predetermined and lead variables are carried | `walsh` 32 to 17 s on a busy machine |
| Kalman filter | Covariance update `P - W'W` with the Cholesky factor of the forecast error covariance | same speed; errors against a 256-bit filter 3 to 45 times smaller where that covariance is badly conditioned |
| Likelihood at first order: Kalman filter | The products of the covariance recursion and the small Cholesky factor with their sums kept in registers (`tiles.jl`); `P` is kept as one triangle | Smets-Wouters 2007 (40 variables, 230 periods): filter 1.2 to 0.7 ms |
| First-order solution | The eigenvalues are ordered by JDyn's own swaps after dgges (`qz_reorder.jl`, after pydyn's), small QR and LU steps written out | same model: 0.60 to 0.37 ms; a whole likelihood 2.1 to 1.4 ms |
| MCMC | The chains run in Julia threads if there are several (README) | two chains on two cores 1.65 times faster |
| `steady_state_model` that sets parameters | Interpreted for 2,000 calls, then compiled if that gives the same bits (before: always interpreted) | 9 to 0.2 microseconds for a small block |
| Kalman smoother (posterior statistics) | Forward pass with the same products | one run 7.2 to 6.2 ms |
| `sample_autocovariance`, `max`, `min`, `conv`, `filter` in MATLAB lines | Loops in functions of their own, so that Julia knows the types | 10 to 200 times faster |

`moments/example1_hp_test` (simulations of 2.5 million periods) needed more than 5.7 GB and was stopped by an 8 GB machine; it now needs 2.9 GB and 7 s on a repeat call. In Octave mode the HP filter built the whole sparse matrix
(about 570 bytes for every observation) until 29 Dec 2026 and the file needed 5 GB; it now builds only the band (56 bytes), with the same bits.

**Identification rank.** Dynare counts rounding error as identified parameters in the spectrum criterion; the default mode corrects it (bug `ident-spectrum-rank-rounding` in the README).

## Figures (30 December 2026)

Smets and Wouters (2007) with its 231 quarters of data, 2 shared cores, single-threaded, best of several calls. "Built in": the SVG writer. "Plots": Plots.jl with GR,
png or eps. Octave draws with gnuplot, the only toolkit without a display; Dynare 7.2 writes eps. pydyn is main a8d3df1 with matplotlib, eps.

Time per figure once everything is compiled:

| figure | built in | Plots before | Plots now | pydyn | Octave |
|---|---|---|---|---|---|
| Impulse responses, 9 panels | 0.3 ms | 32 ms | 30 ms | 0.25 s | 0.55 s |
| Shock decomposition, 8 components | 2.2 ms | 880 ms | 26 ms | 1.3 s | 23 s |
| the same with `detail_plot`, 8 panels | 4.6 ms | 700 ms | 92 ms | refused | |
| Decomposition with 25 components | | 6.1 s | 52 ms | | |
| Identification pattern, 36 x 36 cells | | 430 ms | 28 ms | | |
| Priors, posteriors, mode check, convergence, Bayesian IRFs, 9 panels | 0.4 to 3 ms | 30 to 60 ms | the same | 0.4 s (the whole run with its figures) | |
| Smoothed variables with deciles, 7 to 9 panels | 5 to 6 ms | 95 to 160 ms | the same | | |
| Trace of a chain of 100,000 draws | 57 ms | 164 ms | the same | | |
| Three `bar`/`plot` figures and one more of a MATLAB script | | 330 ms | 110 ms | | |
| Report of 10 pages, 40 graphs, 10 tables (LaTeX source) | 82 ms | | | | |

What belongs to the figures but is computed:

| | before | now |
|---|---|---|
| Brooks-Gelman series of 36 parameters and the posterior, 2 x 2,600 draws | 2 x 0.55 s | 0.05 s |
| the same, 2 x 100,000 draws (0.30 s and 0.055 s a series) | 2 x 11 s | 2.4 s |
| Figures of an estimation with mode check, 35 files, built-in writer | 1.7 s | 0.85 s, nearly all of it the 760 likelihoods of the mode check |

First calls of a session:

| | before | now |
|---|---|---|
| First Plots figure | 3.7 s | 0.3 s |
| First report made from Julia | 5.6 s to build | 3.5 to 4 s; 0.6 s with the proposed statements |
| First `dynare()` with built-in figures (IRFs; five sets of decompositions) | 1.2 s; 5.3 s | the same; 0.8 s; 2.7 s with the proposed statements |
| First `dynare()` **without** figures after `using Plots` (IRFs; decompositions; estimation) | 13 to 17 s; 23 s; 38 s | the same; 0.5 s; 1.1 s; 9.4 s with the extension's list (default) |

What was changed:

- **Plots extension.** Every bar was a series of its own, and Plots spends about half a millisecond on each: 8 components over 231 quarters are 1,800 series. The bars of a component
  (and the cells of a pattern, and the bars of MATLAB's `bar`) are one series now, a list of boxes. GR receives the same calls, so png, eps, svg and pdf files are the same (compared
  byte for byte without their dates, svg and pdf as pixels). One exception: with hatched bars (more than eight components) the hatch is drawn after all bars of the component and not
  after each: 69 of 255,500 pixels, on the common edge of two bars, differ faintly.
- **Brooks-Gelman series** (`_bg_series`). About 100 windows of the chains were each sorted three times. The draws are sorted once, and each window is picked from the sorted list: the same
  numbers in the same order, so the same bits in every mode. `estimation` hands the diagnostics to the figures; they were computed twice.
- **Extension compiled ahead.** When Julia compiles the extension (once, at the first `using Plots` after an installation) it draws two small figures, 36 s instead of 8 s.
- **Reports.** The options of `r.addGraph(...)` reach the methods as one plain list, not with a type for each combination, which Julia compiled again each time.

**`using Plots` discards compiled code.** The packages that Plots loads add methods to functions of Base (`show`, `merge!`, `mapreduce_impl`, ...). Julia then throws away all code that was
compiled on the assumption that those methods do not exist: 7,200 compiled methods of JDyn, among them `dynare` and `estimation` themselves. This happens in every session, whichever package is
loaded first, and costs 13 to 40 s at the first commands, with or without figures. Code compiled in the extension, with Plots loaded, stays valid. `ext/precompile_statements.txt` lists the 145
methods that cost most over twelve model files; the extension compiles them at the first `using Plots` (levels `estimation`, the default, and `full`). Once: 5 minutes, 3.4 GB of memory, 87 MB on disk; then 0.6 s more at each `using Plots`.
Without Plots nothing changes: the built-in SVG files need none of this. `ENV["JDYN_PRECOMPILE_WORKLOAD"] = "order1"` before the first `using Plots` leaves it out; JDyn itself is not rebuilt.

Left: the rest of a Plots figure is Plots and GR themselves (tick search 25%, png encoding 25%, text measurement); the mode check is its likelihoods.

## Rules that came out of it

- A loop over data inside a function registered with `bi!` or in a closure is slow if the array comes from `farr` (its type is not known there): put the loop in a function
  of its own that takes the array as an argument.
- Look at the whole test corpus, not only the benchmark files: the slowest and the most memory-hungry file were not among the 80.

## Tried and left

- KLU instead of UMFPACK for the perfect foresight systems: no gain overall.
- The k-order library (Dynare's C++ code): its time is the computation itself. Two threads help from order 6 (4.2 instead of 5.4 s at order 7) and cost time below.
- First-order solution of small models inside an estimation (`optimizers/fs2000_2`): spread over LAPACK's QZ (15%), the Kalman filter, Lyapunov equation and steady state; no single place left.
- Estimation with analytic derivatives: spread evenly over many small products.


# Toolboxes and options (30 December 2026, branch perf-toolboxes)

Processor time on a machine of two cores, one thread, repeat calls, the best of several; the ranges show how much it varied. pydyn: a8d3df1. Octave: 8.4 with Dynare 7.2, first call.
In Octave mode the checked results are the same bits as before (filters with a bound, piecewise Kalman filter, OccBin particle filter, Metropolis-Hastings with the smoother, Markov-switching,
`krusell_smith_1998`). In the default mode the last digits differ where the table says so.

| What | before | now | pydyn | Octave | default mode |
|---|---|---|---|---|---|
| Ensemble filter, order 1, `regime` / `lcp` (ms, `bench/filters`) | 470 / 196 | 53 / 66 | 38 / 37 | - | 1e-14 of the log likelihood |
| Ensemble filter, order 2 (ms) | 1,030 | 144 | 171 | - | 1e-14 |
| Particle filter with a bound, order 1, 500 particles (ms) | 1,110-1,440 | 490-580 | 370-490 | - | 1e-11 |
| Particle filter with a bound, order 2, 200 particles (ms) | 1,620 | 1,000 | 740 | - | 1e-10 |
| Inversion filter with news shocks (ms) | 5.3 | 4.3 | 4.3 | - | same bits |
| Piecewise Kalman filter with `likelihood_periodic_solution` or a finite `likelihood_max_check_ahead_periods` (ms) | 82 | 5.8 | 5.5 | - | 1e-14 |
| OccBin particle filter (`swpkfppf`, two evaluations, whole file, s) | 5.5 | 1.05 | 2.7 | - | the Kalman part 1e-14, given equal draws 1e-10 |
| `ks` / `hank_1a` (s) | 0.9 / 1.0 | 0.47 / 0.58 | 0.51 / 0.50 | 21 / 23 | same bits |
| `krusell_smith_1998` / `hank_one_asset` (s) | 0.60 / 0.90 | 0.28 / 0.47 | 0.26 / 0.49 | 12 / 57 | same bits |
| `analytical_rbc_2capital` (s) | 10.3 | 3.5 | 2.9 | - | same bits |
| Markov-switching VAR: marginal data density of `BVAR_contemp_reduced_form` (s) | 20 | 1.6 | 3.4 | - | 5e-13 |
| dseries `hptrend` of 1,200 periods | 170 ms, 61 MB | 0.1 ms, 0.2 MB | band | - | 1e-11; Octave mode: now Octave's band solver |
| `dime_mcmc` (4,500 + smoother) / `hssmc` (5 stages of 1,000) (s) | 3.4 / 4.0 | 3.0 / 3.7 | 3.0 / 3.9 | - | same bits (compared on `hssmc`) |
| `online` with 400 particles / `dsmh` with 10 levels of 1,000 (small New Keynesian model, s) | 5.5 / 8.8 | not changed | more than 21 / 15 | - | |
| `endogenous_prior`, `smoother_redux` with 2,000 draws (s) | 0.9 / 3.3 | 0.8 / 2.8 | 1.2 / 2.9 | 44 / - | same bits |
| GMM with `analytic_standard_errors` (`AFVRR_MFB`) / `RBC_MoM_Andreasen` (s) | 0.35 / 1.5 | not changed | 0.44 / 3.7 | - | |
| Balanced growth (`nk`, `fs2000`), report builder without figures (`cases.mod`) (s) | below 0.05 | not changed | 0.05-0.1 | - | |

## What was found

- **Settings that switched a fast solver off without a word.** `periodic_solution = true` or a finite `max_check_ahead_periods` sent every period of the piecewise Kalman, inversion and particle
  filters of OccBin to the general simulation. They only matter where guesses alternate or reach the limit; only those periods go there now (`_FastGiveUp`).
- **Members of an ensemble without a solution** each cost a linear programme that only served the text of an error nobody read. The text is now worked out when it is read. The same with
  `obc_milp_time_limit = 0`, the default in estimation, in the `lcp` formulation: three integer programmes were set up and stopped at once.
- **What a filter carries.** The model's own paths and those of past news shocks follow one rule, so the states, the observed variables and those that the solver reads are enough.
- **Normal equations, applied twice,** in place of a singular value decomposition for the orthogonal draws; the decomposition stays for directions near the damping.
- **Sparse matrices were made full** when the results file was written (`ks_results.mat`: 518 MB, now 28 MB); **copies** of responses, densities and draws that were only read.
- **`[x; number]` in MATLAB loops** went through eight arrays for each number; joining doubles now has a path of its own.

## First calls

What the first command of a session compiles (s, traced over the build): filters with a bound 50 of 63, heterogeneous agents 17 of 25 (`ks`: 16 s for the first call, 0.5 for the next), Markov-switching 10 of 17,
the OccBin particle filter, reports, balanced growth and GMM with analytic standard errors 22 of 59 seconds: 139 methods that the precompile lists did not have, because the
corpus of `tools/precompile` has no file of these toolboxes. They are in `src/precompile_statements.txt` since this branch (its last commit, which can be left out).

## Left

- The absolute tolerance of the active-set solver and the ensemble smoother: done, see the next section.

# Filters with a bound, second round (30 December 2026, branch perf-filters2)

Milliseconds of processor time per likelihood (smoother: per run), one thread, repeat calls. The three programs ran in turn, the best of all runs counts; the machine was busy with the test
suite, so compare within a row. Large: `bench/filters` (39 variables, 16 states, 10 shocks, 10 series, 110 quarters). Small: a New Keynesian model with 6 variables, 5 series and 150 quarters.
400 members; 500 particles at order 1, 200 at order 2. pydyn: main 7cf8411.

|  | large: before | now | pydyn | small: before | now | pydyn |
|---|---|---|---|---|---|---|
| ensemble, order 1, `regime` | 53.9 | 30.6 | 36.3 | 22.9 | 11.2 | 18.0 |
| ensemble, order 1, `lcp` | 49.3 | 26.6 | 32.7 | 27.7 | 12.9 | 25.3 |
| ensemble, order 2, `regime` | 178 | 142 | 167 | 33.7 | 20.1 | 27.6 |
| ensemble smoother, order 1 | 640 | 231 | 444 | 121 | 51 | 90 |
| particle, order 1, `regime` | 459 | 156 | 399 | 300 | 135 | 230 |
| the same, look-ahead (two series with gaps) | 486 | 161 | 387 |  |  |  |
| particle, order 1, `lcp` | 405 | 168 | 376 | 294 | 141 | 236 |
| particle, order 2, `regime` | 915 | 503 | 750 | 331 | 176 | 216 |
| inversion filter, news shocks | 6.4 | 3.5 | 3.4 |  |  |  |
| inversion filter, OccBin's solver | 4.2 | 3.9 | not timed |  |  |  |
| piecewise Kalman filter | 4.9 | 4.1 | 4.2 | 1.5 | 1.2 | 1.2 |

The two rows at order 2 on the large model were taken a few minutes after the others, when the machine was slower (the three programs again in turn).

The same draws give the same log likelihood to 1e-12 (ensemble), 2e-13 (inversion), 1e-10 (particle filter: the margin to the bound is no longer a numerical derivative) and the same bits (piecewise
Kalman filter, inversion filter with OccBin's solver). Octave mode: the same bits as before in all of them. The smoother's means differ by about 1e-9.

## What was found

- **Particle filter.** Most of its time went to work that is the same for all particles or that nobody reads. Now only the state variables are carried (the filtered means of all variables are found by
  the general code when they are read); the series are whitened once; the paths that decide the regimes come from one matrix product for 32 particles; derivatives are formed only at points that are
  kept, at order 1 once for each regime; the factor of a proposal's covariance is a rank-one change of the regime's factor, made only for particles that are drawn from (`obc_pf_lean.jl`).
- **Ensemble filter.** The orthogonal draws come from one matrix of cross products where the directions are well determined (else as before). The effect of the data uses the measurement errors'
  share, one small eigenvalue problem in place of two. Periods in which no member can reach the bound (triangle inequality with the largest input of the members) are not computed. Second-order terms
  have low rank (8 for 300 products and 39 variables: few equations are not linear), so they are two thin products (`_lean_lowrank`, cut at 1e-15 of every row).
- **LCP formulation.** Its search works on bits like the one of the regimes, one member after the other, with the solution of every binding set kept (`_lean_lcp!`).
- **Ensemble smoother.** The deviations of all 117 to 156 carried rows span 26 to 51 directions. A basis of these (normal equations with pivots, what they leave column by column) replaces the
  singular value decomposition of all rows; where a direction is near the cut-off (1e-9) the small matrix is decomposed as before. The mean is taken out of every
  basis vector again: with means of the size of 1e2 its rounding error was the largest part of the difference.
- **Inversion filter.** A trial point of the news solvers needs one path and the kept rule of its regime (`obc_ivf.jl`); one factorisation for each Newton step. With OccBin's solver the rules within a spell are computed for
  the variables that are read (`occbin_fast.jl`).
- **Piecewise Kalman filter.** Matrices were copied that are only read; candidate updates that lose need no covariance; the constraints were parsed at every likelihood.
- **Variables that are assigned again and used in a block of a loop** are boxed in Julia: 14% of the particle filter in one line. Such blocks are functions of their own now.

## Units

A fast path must not depend on the units of the model. At order 2 it did: whether the model and the effects of past news follow one rule was tested with 1e-10 times `max(1, .)`, and with coefficients of
760,000 the two solvers involved agree to 4.5e-10 only, so the general code ran without a word. `_one_rule` now tests to 1e-7 of each variable in units of the variables' own spread (1e-10 of the spread
where no state matters), and there is a message when the general code has to run. The rank test of `occbin_fast.jl` works on scaled columns. Checked in five sets of units, up to coefficients of 760,000:
all fast paths run, with the same likelihood. Still dependent on units, because a change would be one of tolerances: the slack `1e-8 max(1, max|q|)` and the tests `1e-9 max(1, .)` in very small units, and
the one scale for the gaps of two constraints in very different units. The first-order solution itself declines ranges of 1e12 (Dynare's test of zero roots).

## Tolerance of the active-set solver

1e-10 relative to `max(1, max|q|)`, `q` the gaps without wedges (`_lcp_scale`), in place of absolute: the problem is tested as if divided by its size. Approved on 30 December 2026. Up to gaps of 114 on the
benchmark every solution has the same bits. At 11,400, 150 of 190 binding members were left open with the absolute tolerance, 107 with the relative one: the same 107 as at ordinary size, so 43 were
rounding errors only. The rows beyond the horizon are tested in the same way. Dynare has no such solver, OccBin's own does not use it. `solve_news` (the integer programme) and `solve_minnorm` keep their
absolute tolerance.

# pydyn's performance cases, third round (30 December 2026, branch round41-b)

Milliseconds of processor time, one thread, repeat calls, best of several, on a shared machine (runs vary by 10 to 20 per cent). pydyn: main b2d9329. Models: `n` countries with capital, technology and
spending each, all linked (`28`: 12 states, 5 shocks; `112`: 42 and 15; `119`: 51 and 18; `120`: 24 states, 9 shocks and 64 static or forward-looking variables). Smets-Wouters 2007 for the ordinary filter,
`bench/filters` (39 variables, 110 quarters) for the filters with a bound. Default mode; Octave mode has the same bits as before.

| | before | now | pydyn |
|---|---|---|---|
| Order 2, 28 / 112 / 119 variables (`stoch_simul(order=2)`) | 1.9 / 248 / 472 | 0.7 / 23 / 29 | 1.7 / 28 / 33 |
| Order 2 with `k_order_solver` (filters, method of moments), 119 variables | 160 | 30 | 41 |
| Order 3, 28 variables | 79 | 5 | 10 |
| Order 3, 120 variables, pruning | not measured (more than 3 GB) | 204 | 317 |
| `identification(order=1)`, 28 variables, 11 parameters, groups of two, whole file | 414 | 93 | 220 to 265 |
| `identification(order=2)`, the same | 2,920 | 2,700 | 3,100 to 3,400 |
| `identification(order=3)`, 18 variables, 6 states | 8,080 | 7,920 | 13,000 |
| GMM, order 2, 28 variables, one step with standard errors, whole file | 86 | 45 | 106 |
| GMM, order 3 | 2,250 | 560 | 500 to 570 |
| GMM, order 3, `analytic_standard_errors` | stopped by the system at about 4.8 GB | 530 to 590 | 410 to 500 |
| SMM, order 3 | 2,350 | 380 to 440 | 450 to 520 |
| Likelihood with `heteroskedastic_filter` (without: 1.0) | 4.4 | 1.2 | 1.5 to 1.7 |
| Particle filter with a bound and `heteroskedastic_filter`, order 1, 500 particles / order 2, 200 | 450 / 990 | 160 to 220 / 460 | 390 / 720 |

What was changed:

- **Orders 2 and 3 by matrix products** (`third_order.jl`, after pydyn): the equations of Dynare's k-order library and of dyn_second_order_solver.m, with the sparse derivatives contracted one index at a time
  and the Sylvester equation solved by doubling. Agrees with the library to 1e-10 or better. Octave mode runs Dynare's code, and so does order 2 without `k_order_solver` below 12 states. Where the products give
  no answer the library runs, and its error is reported.
  The ensemble and particle filters with a bound gain nothing from it at order 2 (39 variables). Their log likelihood moves by 1e-9 to 5e-8: the two solutions differ by 3e-13, and with Dynare's library alone
  the same likelihood moves by 9e-9 when the parameters change by one part in 1e15.
- **Parameter derivatives of the pruned moments** (`_pm_derivatives`): the tensor equations of `pruned_moments.jl` with a parameter's direction on the imaginary axis. The stacked state space (2,052 states at order
  3 for 12 states of the model) is no longer solved; its matrices are formed only for the spectrum.
- **Collinearity in `identification`**: the multiple cosines of all parameters and pairs from two QR decompositions; a least-squares problem each only where the condition number may exceed 1e8.
- **`heteroskedastic_filter`**: one `R Q R'` for each different covariance matrix, and the filter without allocations takes a path of them. The fast particle filter for a bound keeps one set of rules for each.
- **`filter_covariance` and `smoothed_state_uncertainty`** after a Metropolis-Hastings run: the matrices of all draws are kept once, and in a temporary file when they take more than 1 GB (Smets-Wouters: 2.9 MB for each
  draw and option, 3.5 GB for the default 1,200 draws, all in memory before).
- **Cache of k-order solutions**: at most 64 MB (eight solutions of order 3 with 120 variables took 320 MB and as many garbage collections).

**A heap hint costs time.** `--heap-size-hint` switches JDyn's own garbage collection policy off (`gc_policy.jl`). With 900 MB the cases above ran up to five times longer, 85 to 95 per cent of it in the collector.

Left: the identification spectrum at order 3 still forms the stacked matrices and their derivatives, 1 GB and more from 12 states on.

# A model with more than a hundred variables (30 December 2026)

`bench/filters/make_big.jl` writes a test model of 126 variables, 61 states, 40 shocks, 10 series, 110 quarters and one bound. One thread, processor time of a log likelihood, best / median in ms;
"before" is round41 without this section's changes, pydyn is 897a90b. The runs shared the machine with others: read differences below a tenth as nothing.

| case | before | after | pydyn | allocation before, after (MB) |
|---|---|---|---|---|
| solution alone | 4.4 / 4.7 | 4.5 / 4.7 | 4.4 / 4.5 | 4.0, 2.9 |
| linear model | 10.6 / 11.1 | 9.2 / 9.5 | 8.2 / 8.6 | 7.1, 4.4 |
| inversion filter | 22.6 / 23.0 | 16.2 / 17.3 | 11.2 / 11.7 | 19.0, 17.2 |
| piecewise Kalman filter, bound binds | 41.6 / 66.9 | 31.8 / 46.2 | 38.3 / 53.0 | 57.4, 47.4 |
| the same, bound never binds | 22.9 / 23.6 | 21.5 / 22.3 | 19.8 / 20.4 | 25.3, 22.7 |
| ensemble filter, 400 members, order 1 | 192 / 217 | 188 / 205 | 456 / 466 | 125, 124 |

- **OccBin's rules**: from 32 states on by LAPACK and matrix products (61 states: 0.18 ms a rule in place of 0.40); smaller systems keep the loops.
- **Exactness of the rules**: the equations are divided by their size (a power of two) before the variables that are not states are eliminated. In a model whose equations differ in size by nine orders the
  rules had relative errors of 5e-9 to 3e-8, now of 1e-12 to 6e-12 (against 200 bits); its log likelihood was 4e-6 from `simulate`'s, now 1e-10.
- **Rule tree**: its arrays double when they are full and are handed on to the next likelihood (at most 32 MB a thread).
- **Lyapunov equation**: a complex pair of eigenvalues by one complex shifted Hessenberg solve; the full system of order 2i only where the pair is close to two equal real eigenvalues.
- **Lean ensemble filter**: where the normal equations do not settle which directions to remove, the eigenvectors of the cross products (divide and conquer) in place of a singular value decomposition.
- **Solution**: fewer copies. LAPACK's dgges3 was slower than dgges for the pencil of order 89 (2.9 against 2.4 ms).

Left: the inversion filter and the order-2 ensemble are behind pydyn at this size; the piecewise filter copies the covariance matrices of each period (13 of its 47 MB), which a likelihood never reads.
