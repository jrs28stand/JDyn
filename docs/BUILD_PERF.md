# JDyn build and first-call performance: measurements, offenders, fixes, split design

Phase 1 (measurement and design). No file under `src/` was changed; everything below is measured from a scratch copy
(`/root/jl/prof/jdyn`) or from the clone as it is. Tools and raw logs: `tools/perf/` (see "Reproduce" at the end).
Source state: branch `build-perf` = main `cef99e8` (parity5 merged), 45.5k lines in 83 included files under `src/`.
Julia 1.12.7, 2 cores, 8 GB box (cgroup limit ~5 GB).

## 0. Summary

1. **Bug in `src/precompile.jl` (one line).** The last line `ccall(:jl_generating_output,..) == 1 && _precompile_workload()`
   makes Julia compile `_precompile_workload` and therefore infer the whole static call tree of `dynare()` *even when
   `JDYN_PRECOMPILE_WORKLOAD=none`*, and even when the package is not being precompiled (30 s on any `include`). With the
   call skipped for `none`, JDyn's precompile goes from **114 s to 14-17 s** (peak RSS 2.1 GB to 0.55 GB, load 1.5 s to
   0.55 s). The price: the first `dynare()` of a session goes from 60 s to 110 s (the accidental inference was worth
   50 s). For development (`none` + Revise) this is the single biggest win.
2. **The first-call cost is inference, not LLVM.** First `dynare()` with no workload: 60-110 s, 99.5 % of it compile time;
   95,000 method instances (MIs) are inferred for `dynare("w.mod")` (RBC, 3 variables), 98,000 for an estimation. 49 % of the inference time is in
   Base/stdlib specializations (Base.Broadcast alone: 17.5k MIs, 16 s) and 34 % in JDyn's own methods.
3. **`dynare()` is a hub.** `_run_in_place!` (src/results.jl) is an `if kind == ...` chain of direct calls into every
   feature, so inference of one `stoch_simul` reaches perfect_foresight, optimal_policy, occbin, estimation,
   identification, forecast, MCMC, ... Roughly 35 % of the first-call inference of a plain RBC lands in files the run never
   executes. Cutting those static edges with `Base.invokelatest` (experiment E5, 20 call sites) measured: order1 precompile **279 s to 159 s**
   (peak RSS 3.4 to 2.2 GB), no-workload first call 110 s to 79 s, first `dynare(w.mod)` after order1 +2 s, but the first
   `estimation` +57 s (it was being precompiled as a side effect of the static reach). So the cut has to come with an
   explicit, optional estimation workload.
4. **Splitting into packages does not pay for itself on these numbers** (section 5): the compile time is in the
   workloads, not in the 13 s of module evaluation, and the workload that matters (`dynare()`) sits on top of everything,
   so it is rebuilt after every edit anywhere below it. Gains would be Pkg progress lines and, at best, ~30 % shorter
   rebuilds after edits in leaf packages. The 72 of 75 files that make up one cyclic cluster at identifier level would
   need ~35 real name-level cuts (86 candidate names). The cheap fixes below give more for much less risk. Also, `[sources]` does not work for
   `Pkg.add(url=...)` of a single package (tested): installs would need a multi-spec `Pkg.add`, or a registry.
5. **The development runner works** (section 6): edit to result in 3-4 s, same process, Revise picks the edit up.

## 1. Method and hygiene

- Every timing is a fresh process. Wrapper `tools/perf/timeit.py` records wall, user+sys CPU, max RSS of the process
  tree, `loadavg` at start and the number of julia processes at start (`julia_procs_at_start=2` is the `pgrep`
  call's own shell: no other julia ran; `loadavg` about 1.0 = this one single-threaded job). CPU and wall differ by under 2 %
  everywhere, so wall numbers below are also CPU numbers; both are in `tools/perf/timings2.log`.
- The post-merge baselines were taken after parity5 finished (the coordinator confirmed no other julia on the box).
  The only pre-merge run is the fresh-depot install (`log_deps_fresh_none.txt`, loadavg 1.0-1.6 at start).
- Fresh depot `/root/jl/perfdepot` = symlinks to the shared package sources and an empty `compiled/`, so dependency
  precompiles are real; JDyn's cache is deleted before each precompile measurement. The `JDYN_PRECOMPILE_WORKLOAD` value is
  not part of Julia's cache key, so a changed value needs the cache deleted (done).
- Harness trap found on the way: a test script that calls `dynare(...)` in a compiled closure makes Julia infer the
  whole `dynare` tree when compiling the closure (24 s). All cases call it through `Base.invokelatest`.
- Case models (`/tmp/perfmods`, built by hand from the Dynare 7.2 tests): `w` = src/precompile_fixture/w.mod RBC
  (3 endogenous), `sw` = tests/minimal_state_space_system/sw_minimal.mod (linearised Smets-Wouters, ~40 equations, order 1), `fs` = fs2000.mod
  (15 endogenous) as `stoch_simul` order 1 and 2, `fs_est` = fs2000 with `estimation(order=1, mode_compute=4, mh_replic=0)`. `w_o2` is w.mod at order 2.

## 2. Baselines

All numbers are seconds of wall time, quiet box, JDyn at main cef99e8, dependencies already precompiled.

### 2.1 Building the JDyn image

| step | `none` (as is) | `order1` (default) | `none` with fix 1 |
|---|---|---|---|
| JDyn precompile (`Pkg.precompile`) | 114.0 (cpu 115.8) | 279-289 (cpu 276-286) | 13.8-19.6 |
| peak RSS of the precompile | 2.1 GB | 3.4 GB | 0.55 GB |
| size of the cache | 81 MB | 158 MB | 16 MB |
| `using JDyn` (in process) | 1.5-1.6 | 2.5-3.2 (`@time_imports`: 2.08 s of it JDyn itself) | 0.55-0.68 |
| `E2` core-only workload for comparison | | 135 | |

Fresh install of everything into an empty depot, `none` workload, 1 precompile task (pre-merge): 477 s wall / 468 s cpu,
of which JDyn 122 s, the JSON stack (JSON 23 s, StructUtils, Parsers 32 s) 59 s, the MAT/HDF5 stack (HDF5 10 s, MAT 2 s, HDF5_jll, three MPI jlls, Hwloc, ...)
34 s plus ~7 s of aws_* jlls, the NLsolve stack (NLsolve, NLSolversBase, LineSearches, FiniteDiff,
DifferentiationInterface, ...) 24 s, SpecialFunctions 8 s, and ~195 s of stdlib recompiles (Pkg alone 120 s) that appear
only because the depot is empty; a normal install may find them in the system image or already compiled, which I did not measure.

### 2.2 First call in a fresh process (compile time share is 99.5 % in every row)

| case | `none` as is | `order1` default | `none` fix 1 | order1 + E5 hub cut |
|---|---|---|---|---|
| `dynare(w.mod)` order 1 | 60.0 | 9.8 (8.8 with the better harness) | 109.6 | 10.7 |
| `dynare` w order 2 | 61.3 | 15.7 | | |
| `dynare` sw_minimal order 1 | 60.6 | 16.7 | | |
| `dynare` fs2000 order 1 | 59.1 | 13.7 | | |
| `dynare` fs2000 order 2 | 65.8 | 16.7 | | |
| fs2000 `estimation` (mode only) | 101.3 | 25.1-27.5 | 163.7 | 83.8 |

Peak RSS of those first calls: 1.8-2.0 GB (`none`), 0.67-0.78 GB (`order1`), 2.2 GB (`none` fix 1, estimation). Second call in the
same process: 0.3-0.4 s (w), 0.5 s (sw), 0.6 s (fs o1), 1.0-1.3 s (fs o2, est). Raw: `tools/perf/results/run_b3.txt`, `run_b5.txt`, `run_b8.txt`, `run_b10.txt`.

Reading: a default install pays ~290 s of precompile for a first `dynare()` of 9-17 s; a `none` install pays 114 s (15 s with fix 1) for a first call of
60-110 s. The default workload also leaves a 25 s first estimation.

## 3. Where the time goes

### 3.1 The workload line (see summary 1)

Per-file timing of `include` during precompile (tools: copy of the repo with each `include` wrapped, `/root/jl/prof/jdyn`): module evaluation
(parse, lowering, method definition, const evaluation) totals **12 s** for the 83 files, the rest of the 114 s is the
accidental inference and code generation of the `dynare()` tree. Heaviest files: `matlab/builtins.jl` 2.4 s (not examined; something heavy runs at include time), `matlab/dseries.jl` 0.8, `matlab/graphics.jl` 0.8, `matlab/dates.jl` 0.6, `option_policy.jl` 0.3-0.6, `matlab/parser.jl` 0.5, `estimation.jl` 0.3-0.5. Everything else is under 0.45 s. No file is a compile-time outlier except builtins.jl, so
file-level surgery is not where to look. (And there are no giant functions: 7 functions over 200 lines, the largest 257; 42 over 100.)

### 3.2 First-call inference (SnoopCompile, `tools/perf/snoop_inf.jl`, `snoop_owner.jl`; outputs in `tools/perf/results/`)

`none` fix-1 cache, first `dynare(w.mod)`: 141 s of exclusive inference time over **94,856 MIs**:

| module root | s | MIs |
|---|---|---|
| Base (broadcast, iteration, sort, dict, array) | 68.6 | 77,327 |
| JDyn | 48.0 | 5,321 |
| LinearAlgebra | 4.8 | 2,128 |
| HDF5 + MAT | 6.4 | 1,001 |
| NLSolversBase + NLsolve | 5.0 | 1,461 |
| JSON, Printf, TOML, SparseArrays, Random | 4.7 | |

Within Base: `Base.Broadcast` 17.5k MIs / 16 s, `copyto!` 849 specializations 5.4 s, `iterate` 2.6k MIs 3.7 s, `_sort!` 327 MIs 2.1 s, `grow_to!`/`collect` 3.2 s.
The same attribution for `fs_est` (188.7 s, 97,749 MIs) is in `owner_none_fs_est.txt`.

**Hub effect.** Attributing each MI to the nearest JDyn ancestor method (inference time that file causes, including the Base specializations it needs), for a plain RBC first call:

| file | s | | file | s |
|---|---|---|---|---|
| steady.jl | 10.5 | | occbin_filter.jl | 4.9 |
| matlab/dseries.jl | 8.9 | | steady_algos.jl | 4.4 |
| **perfect_foresight.jl** | 8.4 | | **occbin.jl** | 3.2 |
| perturbation.jl | 6.6 | | **estimation.jl / identification.jl** | 3.3 / 3.2 |
| **optimal_policy.jl** | 6.3 | | forecast, shock_decomposition, smoother | 2.8 / 2.7 / 2.7 |
| matlab/session.jl | 5.9 | | posterior_moments, extended_path, samplers, mcmc_driver | 1.9 / 1.9 / 1.3 / 1.0 |
| moments.jl | 5.3 | | no JDyn ancestor | 11.3 |

The bold files and the lines after them (about 50 s of 141 s, ~35 %) belong to features a `stoch_simul` run never executes; they are inferred because `_run_in_place!` (results.jl:1004-1094), `stoch_simul!` and
`dynare()` call them directly. For `fs_est` the same unrelated files cost about 45 s of 189 s.

Largest single owners: `_mat_struct` 8.0 s (dseries/oo_ to MATLAB struct conversion), `_solve_static_robust` 6.0, `sample_mcmc` 5.6 (not run: mh_replic=0), `solve_linear_re` 4.4, `_setup_parameters!` 4.2, `read_mode_file` 4.1 (not run), `cmaes` 3.1 (not run), `_smoother_multivariate` 2.6.

### 3.3 What remains after the default workload

`order1`, first `dynare(w.mod)` = 8.7-9.8 s, all inference (6k MIs): `dynare(::String)` itself 3.2 s (the workload calls it with
`_json_dir`, a different keyword signature), MAT/HDF5 writing of `*_results.mat` 2.5 s (7 `m_write` specializations), JSON parse 1.5 s, TOML parse 1.6 s
(Base.TOML, from artifact/preprocessor lookup), `run_preprocessor`/`find_preprocessor` 0.8 s, and ~1.5 s of broadcasts. Adding `save_results_mat` to the workload (E3)
saved only 1 s, so the remainder is spread thin and the workload cannot be made to cover the preprocessor path without the binary.
First `estimation` after `order1` (24 s of inference): smoother 2.1, results_estimation 1.6, estimation 1.3, optimizers 1.0, perturbation (loglinearize etc.) 1.0, kalman 0.7, ...

### 3.4 Invalidations, load time, dependencies

- Loading the dependencies invalidates **778 MIs** (`tools/perf/results/invalidations.txt`): HDF5 `convert(::Type{T}, ::HDF5.BlockRange)` 269, HDF5 `write(::Dataset, x)` 146, StringEncodings `convert` 131, SparseArrays `eachindex(::ReadOnly)` 112. JDyn itself invalidates 6 MIs (`convert(::Type{_IdDual}, ...)`, identification.jl:615-616): negligible. Nothing to fix in JDyn; trimming MAT/HDF5 would remove most of it.
- `using JDyn` after `order1`: 2.1 s for JDyn, the rest of the dependencies 0.6 s (SparseArrays 0.19 s, JSON 46 ms, HDF5 32 ms). The 2 s is the cost of restoring a 158 MB image; it drops with a smaller workload (1.65 s after E5, 0.55 s for `none`).
- Type stability: 414 `Dict{..,Any}`/`Vector{Any}`/`::Any` sites (identification 57, model 41, perfect_foresight 34, matlab/interp 28, occbin_filter 20). The interpreter and the results layer being dynamic is by design; it makes inference of those paths cheap but the specializations of Base that they call with changing types is what produces the 77k Base MIs. No single site is dominant.
- `@eval`/`eval`/`@generated`: about 25 source lines, none showed up in the profile.

## 4. Cheap fixes, ranked (all phase 2; savings measured where marked M, estimated where E)

1. **precompile.jl: do not call the workload function when the level is `none`** (M). Replace the last line by
   `ccall(:jl_generating_output, Cint, ()) == 1 && !(lowercase(get(ENV, "JDYN_PRECOMPILE_WORKLOAD", "order1")) in ("none","0","false","off")) && Base.invokelatest(_precompile_workload)`.
   `none` precompile 114 s to 14-17 s, 2.1 to 0.55 GB, load 1.5 to 0.55 s, Revise-runner start-up 121 s to ~20 s, edit-then-recompile for anyone developing with `none` 114 s to ~15 s. Cost: first `dynare()` in `none` mode 60 to 110 s (documented as what `none` means; `order1` unaffected).
2. **Cut the static edges from `_run_in_place!` and the results glue into features with `Base.invokelatest`, and give each feature an optional mini-workload** (M for the cut: E5, `tools/perf/experiments/hubcut_patch.py`). `order1` precompile 279 to 159 s (-43 %), RSS 3.4 to 2.2 GB, `none` first call 110 to 79 s; first `dynare(w.mod)` unchanged (+2 s). Without a replacement workload the first estimation goes 27 to 84 s, so add `JDYN_PRECOMPILE_WORKLOAD=estimation` (a fs2000-sized simulated-data estimation on the fixture; I expect +60-90 s precompile, E) or put it into `full`. The same cut applies to `stoch_simul!`, `dynare()` epilogue, `_apply_matlab_options!` and the `pf_functions`/`plots_hooks` registrations (more of the 35 %: E, another 10-20 s of first-call inference).
3. **Stop inference of `Core.kwcall` and Base specializations in the interpreter/results paths with `@nospecialize` and concrete returns** (E, 5-10 % of first-call inference; start with `_mat_struct`, `assign_index`, `ev_multi`, `_with_options`, `_store_dr!`, the `Dict{String,Any}` builders in results.jl). Measure per function with `snoop_owner.jl` before and after; unproven, do it only where the owner table says the time is.
4. **Make the default workload match the real call** (E, -2 to -3 s on the first `dynare()`): use the same keyword signature as `dynare(path)` (the 3.2 s `dynare(::String)` root), run the TOML/artifact lookup, parse the fixture JSON through the same `JSON.parse` method as `load`, write the `.mat` into a temp dir (E3 alone: -1 s). Low value per second of precompile; do after 2.
5. **Trim dependencies at install** (E): drop MAT/HDF5 from the hard dependencies (weak dep + extension for `.mat` read/write): -34 s -7 s fresh install, -6 s first-call inference, 778 fewer invalidated MIs, but `*_results.mat` and `datafile=*.mat` then need `using MAT` (a behavior change; decide with Jacob). JSON 1.x + StructUtils + Parsers cost 59 s of fresh precompile for one use (reading preprocessor JSON); a 200-line reader would remove them (also -1.5 s first call). Neither is needed for the speed targets; list them as options.
6. **`matlab/builtins.jl` 2.4 s of module evaluation** (M): look at what runs at include time (E: saves ~2 s per rebuild in every mode; it is 15 % of the fixed 14 s).

Order of work: 1 (immediately, trivial), then 2 with the estimation workload, then 4/6, then 3 per owner table, 5 only if wanted.
Expected result for defaults: install precompile 280 s to ~160-250 s depending on how much workload is kept; development rebuild 114-290 s to ~15 s.

## 5. Split design

### 5.1 Dependency structure (static, `tools/perf/depgraph.py`, `partition.py`)

Julia lets files call each other regardless of order, and this code base does: at identifier level (an edge when file A
mentions a name only defined in file B) **72 of the 75 files form a single strongly-connected component**. Keeping only
edges with at least three shared names leaves three clusters: (A) the interpreter and the model (matlab/* + model.jl + session + pac + external, 12 files), (B) steady, perturbation, moments,
optimal_policy and the whole estimation stack incl. samplers/mcmc/posterior/dsge_var (13 files), (C) results, results_policy, pf_functions, plots_hooks, matlab_driver (5 files).
The hubs: `results.jl` is used by 18 files (`DynareWorkspace`, `_col`, `_getpath`, `_optb/_optf/_opti`, `_SOLVE_KINDS`, `_current`, `_with_options`, `_store_*`); `model.jl` by almost all; `estimation.jl` by 20.

### 5.2 Proposed packages (all in this repo, under `packages/`)

| package | files | lines | depends on |
|---|---|---|---|
| **JDynCore** | `matlab/*` (values, parser, builtins*, nd, charmat, rng, interp, extern, dates, dseries, objects, graphics), octave_rng, model, session, option_policy, model_functions, dmperm, steady, steady_algos, homotopy, perturbation, simulate, korder, fft, moments, moments_order3, seeds, external, varexo_det, epilogue, pac, priors, kalman, **new `workspace.jl`** (DynareWorkspace, MStruct helpers `_col/_getpath/_optb..`, `_SOLVE_KINDS`, option plumbing moved out of results.jl, statement registry) | 18.5k | JSON, MAT, NLsolve, SpecialFunctions, TOML, Artifacts |
| **JDynFilters** | heteroskedastic, nonlinear_filters, occbin, fminsearch_octave, occbin_filter, sobol, occbin_forecast | 4.1k | Core |
| **JDynEstimation** | estimation, nonlinear_estimation, optimizers (could be its own small package: also used by osr), smoother, shock_decomposition, dsge_var, identification, mh_files, samplers, mcmc_driver, smc, posterior*, mcmc_diagnostics, pac_estimate, occbin_estimation, forecast + their `!(ws)` glue split out of results_estimation/mcmc_stage/posterior_stage/estimation_internals | 12.9k | Core, Filters |
| **JDynPolicy** | perfect_foresight, optimal_policy, extended_path, backward, pf_functions + glue from results_policy | 5.1k | Core (+ Optim) |
| JDynPlots / ext | figures, plotting, plots_* (already an extension for Plots) | 1.0k | Core, Estimation |
| **JDyn** | `dynare()`, `_run_in_place!` (now table-driven), matlab_driver, results.jl remainder, precompile | ~2k | all |

### 5.3 What has to be cut (measured by `partition.py --names`: 86 back-edge names; real ones about 35, the rest are shared generic names)

- Estimation to results: 33 names across 13 file pairs (forecast.jl, posterior*.jl, mcmc_diagnostics.jl, occbin_estimation.jl use `DynareWorkspace`, `_col`, `_cellcol`, `_getpath`, `_flat_options`, `_take_options!`, `_optb/_optf/_opti`, `_mval`, `_store_params!`, `_sync_model!`). Fix: move the workspace type and the 15 option/struct helpers to Core (`workspace.jl`, ~400 lines out of results.jl); each feature package keeps its own `foo!(ws)` and registers it: `JDynCore.register_statement!("estimation", _estimation!)`; `_run_in_place!` becomes a table lookup. This is also fix 2 of section 4 (the hub cut), so the two should be done together.
- Core to later layers (a handful): `steady.jl -> optimal_policy.jl` (`is_ramsey`, `ramsey_steady_state`, `_aux_rows`), `moments.jl -> optimal_policy.jl` (`_hessian_eq_zero_dynare`), `seeds.jl -> mcmc_driver.jl` (`set_mcmc_rng!`), `varexo_det.jl -> forecast.jl` (`_dr_dict`), `matlab/session.jl -> matlab_driver.jl` (`_PRESET_VARS`), `external.jl -> estimation.jl` (`hessian`): move the helpers down or pass a function.
- Filters to Estimation (13 names): occbin_filter uses `EstimationError`, `SmootherError`, `covariances`, `squeeze_shock_decomposition`, `_asnum`; occbin_forecast uses `Estimation`; resolved by moving the two error types and `covariances` to Core, or Filters after Estimation in the order (then occbin_estimation must go with it).
- Policy and Estimation: forecast.jl and pac_estimate.jl call into perfect_foresight/pf_functions (`_pf_replay`, `_PF_HOST_WS`); perfect_foresight, optimal_policy call estimation's optimizers: Optim as its own small package below both.
- Cross-package method extension (e.g. `simulate`, `irf`, `show`) needs one owner of the generic function: define in Core, extend elsewhere.

### 5.4 Mechanics

- Layout: `packages/JDynCore/Project.toml` etc. (own uuids), root `Project.toml` (JDyn) lists them in `[deps]` and `[sources] JDynCore = {path = "packages/JDynCore"}`. `[sources]` needs Julia >= 1.11 (the root's `compat julia = "1.10"` becomes "1.11"; JDyn is tested on 1.12). On 1.10 nothing would resolve.
- **Tested** (mock repo, 3 packages, Pkg 1.12): in a checkout, `julia --project=JDynX; Pkg.instantiate()` resolves the sibling packages through `[sources]` and precompiles them one by one (`✓ JDynCoreX`, `✓ JDynEstX`, `✓ JDynX`, i.e. the per-package progress Jacob wants). But `Pkg.add(url=REPO, subdir="JDynX")` **fails** ("JDynEstX has no known versions"): `[sources]` of a dependency is ignored. A user install needs `Pkg.add([PackageSpec(url=REPO, subdir="JDynCore"), PackageSpec(url=REPO, subdir="JDynEstimation"), ..., PackageSpec(url=REPO, subdir="JDyn")])` (tested: works, all four precompile with progress), or registering all packages in a (private) registry. The README install line would become that multi-spec call.
- Tests: root `test/runtests.jl` stays the integration suite (needs everything). Each package gets a small `test/` for its own layer (Core: interpreter and numerics tests from today's test_matlab/test_first_order/...; Estimation: test_estimation/... ), run by `Pkg.test` per package. The 40 test files under `test/` map one-to-one by feature.
- Precompile workloads: whichever package runs the end-to-end workload stores the specializations of everything it reaches, so workloads per package are required for the saving below: Core runs steady/first_order/irf/moments on the fixture (E2 measured 135 s precompile for just this, incl. the 14 s of module code; first `dynare(w.mod)` after it is still 56 s because the interpreter/results path is uncovered), JDyn runs `dynare(w.mod)` (the 145 s that E1 adds over E2), Estimation an estimation, and so on.

### 5.5 Estimated recompile saving (E: model from the measured numbers; module eval ~0.3 s per 1k lines + ~1.5 s fixed per package; workloads as measured)

| edit in | today, `none` | split, `none` | today, `order1` | split with per-package workloads |
|---|---|---|---|---|
| Core (steady, interpreter, model) | 114 s (15 s with fix 1) | all packages: ~20 s | 280 s | everything rebuilds: ~290 s (worse by the per-package overhead) |
| Estimation | same | Estimation + JDyn: ~7 s | 280 s | Estimation workload (est. 30-60 s) + JDyn workload (145 s): ~175-205 s |
| Policy | same | Policy + JDyn: ~5 s | 280 s | Policy wl. + JDyn: ~170 s |
| JDyn top (results, dynare) | same | JDyn: ~2 s | 280 s | JDyn workload: 145 s |

With fix 1 the monolith rebuilds in `none` mode in ~15 s anyway, so a split buys 8-13 s for edits outside Core. For `order1`, the top package always carries the `dynare()` workload (145 s), whatever is below changes; edits in Core rebuild everything. Install time: Pkg precompiles independent packages in parallel, but the chain Core, Estimation, JDyn is serial and the 145 s `dynare()` workload sits at the end; Filters, Policy and Plots can overlap with Estimation on a machine with 3+ cores, saving at most the shorter of them (~15-40 s). First-call latency is unchanged.

Risks: the ~35-cut (86 candidate names) refactor is a large mechanical refactor on a code base that three agents edit concurrently (merge cost, regressions caught only by the long acceptance sweeps); cross-package type ownership and method extension invalidations (extending Base or Core generics from several packages invalidates more than a single package does); `[sources]`/Julia 1.11 requirement and the multi-spec install line; workloads per package make precompile more fragile (a failing package workload is currently a warning in one place); more `Project.toml`/compat maintenance and the registry question if JDyn is ever registered.

### 5.6 Verdict

Not worth it now. Measured: module evaluation is 12 s of a 114 s (and 14 s after fix 1) build; the 280 s default is the `dynare()` workload, which cannot be split from the top. Cheap fixes 1 and 2 cut the install by ~45 % and the development rebuild by ~85-90 % for a few dozen lines; a split adds, at best, ~30 % shorter rebuilds after edits to leaf packages in the default mode, and Pkg progress lines. If the progress lines are the real goal, the lower-risk route is a coarse 2-package split (JDynCore with the interpreter/model/numerics and a thin JDyn with the rest) done after fix 2, because fix 2 already removes the `results.jl` hub, which is the hard part. If it is ever done, order of work: (1) fixes 1-2 in the monolith, (2) `workspace.jl` + statement registry inside the monolith, (3) move the helpers of 5.3 to Core inside the monolith, (4) re-run `partition.py` until back-edges are zero, (5) only then move files into packages, one package per PR starting with Plots/Policy leaves, (6) per-package workloads and tests last.

## 6. Development loop: the Revise runner

`/home/claude/work/tools/jdyn_runner.jl` + `jr` work as documented, no fix needed. Started from this clone with
`JDYN_PRECOMPILE_WORKLOAD=none JULIA_LOAD_PATH="@:/root/jl/devenv:@stdlib"` (start-up 121 s because JDyn had to precompile in the shared depot; ~20 s once fix 1 is in). Tests:

- Edit `_ssm_atan2` in src/model.jl, resubmit a one-line job: same pid, new value (0.785 to 1000.785) in **3.0 s** (1 s of that is the runner's polling).
- `dynare("w.mod")` job: first call 67.6 s (cold compile); edit `irf(::FirstOrderSolution, ...)` in src/perturbation.jl (`out` to `2 .* out`) and resubmit: result changed 0.586 to 1.173, whole job **2.2 s** for dynare + 4.0 s submit-to-output; unchanged resubmit 1.0 s; reverting the edit restored 0.586 (the edits were reverted in the clone afterwards, `git status` clean for `src/`).
- Revise cannot handle struct/const redefinitions (standard Revise limit); those need a runner restart (20 s after fix 1).

So an edit-test cycle for function-level changes is 3-4 s, against a rebuild-and-restart of 114-290 s today.

## 7. Reproduce

`source tools/perf/env.sh`; `tools/perf/timeit.py LABEL cmd...` (wall/cpu/RSS/load); `tools/perf/case.jl` + `bench.sh LABEL WORKLOAD CASE...`
(first-call cases; `PROJ=` selects the project, `DEPOT=` the depot); `snoop_inf.jl`, `snoop_owner.jl`, `inv.jl` (need
`JULIA_LOAD_PATH="@:/root/jl/perfenv:@stdlib"`, SnoopCompile lives only in that environment); `depgraph.py`, `partition.py`, `funcsizes.py` (static analysis);
`experiments/E1-E3.jl` (precompile.jl variants, E1 = baseline with fix 1, E2 core-only workload, E3 + results.mat) and `experiments/hubcut_patch.py` (E5). Logs: `timings2.log`, `results/`.
Not measured: `JDYN_PRECOMPILE_WORKLOAD=full`, 4+ core precompile parallelism, a normal (non-empty) depot install, Julia 1.11.

## 8. Development loop (for agents and developers)

Edit `src/`, run code, no recompile, no restart. The runner is `/home/claude/work/tools/jdyn_runner.jl` (one long-lived Julia
session with Revise and JDyn loaded) with the client `/home/claude/work/tools/jr`.

```sh
export PATH=/root/jl/env/bin:$PATH JULIA_PKG_SERVER="" DYNARE_PREPROCESSOR=/root/ref/pp-standalone/src/dynare-preprocessor JDYN_REF=/home/claude/work/pydyn-latest/reference GKSwstype=100
cd <your clone>
JDYN_PRECOMPILE_WORKLOAD=none JULIA_LOAD_PATH="@:/root/jl/devenv:@stdlib" setsid nohup nice julia --project=. \
    /home/claude/work/tools/jdyn_runner.jl /tmp/jr-<name> > /tmp/jr-<name>.log 2>&1 &     # ready when /tmp/jr-<name>/ready exists (about 20 s with `none`)
/home/claude/work/tools/jr /tmp/jr-<name> 'ws = dynare("/tmp/m.mod"); println(ws.oo_.dr.ghx)'      # a one-liner
/home/claude/work/tools/jr /tmp/jr-<name> -f job.jl                                                 # a file (runs in a fresh module with `using Test, JDyn`)
touch /tmp/jr-<name>/stop                                                                             # stop it (also before memory-heavy measurements)
```

- Every job first runs `Revise.revise()`, so an edit to a function body (any file under `src/`) is live in the next job: 3-4 s from edit to output,
  1 s for a repeated warm job. Measured in phase 1 and again for phase 2 (edit in `perturbation.jl`/`moments.jl`, same pid, new value).
- The first `dynare()` of the session pays the full compile (about 2 minutes with `none`); later ones are warm (0.3-1 s for the small models).
- Revise cannot redefine structs or consts: restart the runner for those (about 20 s).
- One Julia process at a time on this box (2 cores, about 5 GB per process before the cgroup kills it): stop the runner before timing runs.
- The runner uses the default depot, so its JDyn image is separate from the measurement depot (`/root/jl/perfdepot`) used by `tools/perf/pc.sh` and `bench.sh`.

## 9. Phase 2 results (branch build-perf2)

Changes (all compile-time only; no numeric code touched): fix 1 `src/precompile.jl` (workload not called for `none`); fix 2 `results.jl:_run_in_place!`
(20 feature calls through `Base.invokelatest`) plus workload level `estimation` (`src/precompile_fixture/e.mod`, `e_data.m`, `e/model/`; second
workload module `_WorkloadModel2` in `model.jl`); fix 4 `dynare()` is a thin wrapper over `_dynare` whose keyword values are `@nospecialize`d (the workload and a user's call
share one method instance; first `dynare(w.mod)` -3.3 s); fix 3 `moments.jl` order-3 call and `values.jl:assign_index` not inferred statically (sw_minimal first call -2.4 s, fs2000 order 2 -1.6 s).
Pitfall found: a workload step that `include`s generated model files from a temp directory makes the image stale on every load (the files are recorded as dependencies); the estimation step therefore reads the model files from the fixture and only copies `e.mod` and the data into a temp dir.

Measured on the shared 2-core box (load 1-2 from other agents; CPU seconds, max RSS of the process). Phase-1 column = main ad50aee behaviour.

| | phase 1 `none` | now `none` | phase 1 default (`order1`) | now `order1` (default) | now `estimation` | now `order1` vs phase 1 |
|---|---|---|---|---|---|---|
| precompile JDyn | 114 s, 2.1 GB | 19 s, 0.54 GB | 276-286 s, 3.4 GB | 150 s, 2.2 GB | 269-271 s, 3.0 GB | -46 % |
| `using JDyn` | 1.5 s | 0.6 s | 2.5-3.2 s | 1.5-1.6 s | 1.9-2.0 s | |
| first `dynare(w.mod)` | 60 s | 78 s | 8.8-9.8 s | 7.6 s | 6.0-6.5 s | |
| first sw_minimal (medium, order 1) | 61 s | | 16.7 s | 12.2 s | 10.0 s | |
| first fs2000 order 1 / order 2 | 59 / 66 s | | 13.7 / 16.7 s | 9.4 / 12.1 s | / 11.0 s | |
| first fs2000 estimation | 101 s | 147 s | 25-27 s | **70 s** | **10.0 s** | |
| peak RSS of first calls | 1.9-2.0 GB | 1.5-1.8 GB | 0.67-0.78 GB | 0.55-0.59 GB (1.6 GB estimation) | 0.62-0.65 GB | |

`none` is now a true "nothing precompiled" mode: install 19 s and a first call of 78 s (phase 1: 114 s and 60 s, because the unwanted inference was half-useful).
**Default level.** The estimation step costs about 120 s of precompile (the estimation stack is large) and brings the first estimation from 70 s to 10 s.
Decision (Jacob, 2026-12-01, after seeing the 70 s): the default is `estimation`; `order1` is available via
`JDYN_PRECOMPILE_WORKLOAD=order1` for quicker installs. Reasons: `estimation` precompiles in 269-271 s, about the phase-1
default's 279 s, so installs are no slower than before, while the first estimation is 10 s instead of 25-27 s (phase 1) or
70 s (`order1`), and every other first call is faster than phase 1; estimation is part of the core workflow. The level is read from `JDYN_PRECOMPILE_WORKLOAD` at install time, so changing the default is a one-word change in `_precompile_level()` (src/precompile.jl).

### 9.1 Suite and acceptance sweep on the changed tree

- Full test suite, fresh process, default (`order1`) workload: all passed.
- Cross-port sweep (`--jobs 1`, `JDYN_ACCEPT_RNG=octave`, `ACCEPT_TAG=perf2`, out `/home/claude/accept_perf2`, 724 results): match 360, partial 74, wrong 137, refused 68, port-error 36, excluded 70, dynare-failed 61, xfail 28, no-comparison 12.
  Compared per file with `/home/claude/accept_parity5_rng` (main 017b5bb) using the same scope file: 46 verdicts differ, **no match was lost**. Re-running those 46 ids on a worktree of ad50aee (main before the perf changes)
  gives the same verdict as perf2 for all of them (arima/mod1b-2c, kalman_filter_smoother/algo*: wrong to partial, optimiser end points; z_check_inversion: port-error to match; the others are parity5-era OOM port-errors that now run, and files fixed on main after 017b5bb). So the differences come from main's changes since 017b5bb, not from the compile-time work.

## 10. Two-package split (branch `pkgsplit`): JDynCore + JDyn

Section 5 predicted a split would not pay for itself in build time. This is a different split with a different aim: not faster rebuilds but a
lower peak of resident memory when installing, by precompiling in two processes one after the other. Julia 1.12.7, 2 cores, 8 GB box
(quiet), stacked depot `JULIA_DEPOT_PATH=/tmp/split_depot:/root/.julia`, JDyn's cache deleted before each build, `tools/split/pcmeasure.py`
(samples `/proc` every 0.25 s; peak = largest VmHWM of one precompile process), main f334cac as the baseline (`git archive` copy in `/tmp/mono`).

### 10.1 Layout

- `JDynCore/` (own `Project.toml`, uuid): everything that was under `src/` (plus `deps/korder`, `Artifacts.toml`), module `JDynCore`, order-1 workload.
- `JDyn` (repository root): `src/JDyn.jl`, 85 lines. `using JDynCore`; every name of JDynCore, exported or not, is imported
  (`JDyn.x === JDynCore.x`, so tests and docs that use `JDyn.<internal>` and the Refs they set work unchanged); the exported names are re-exported.
  `[sources] JDynCore = {path = "JDynCore"}`, `julia = "1.11"`. Its precompile step runs the estimation workload. `ext/JDynPlotsExt.jl` is unchanged
  (`function JDyn._render_plots` extends the forwarded binding; checked with Plots loaded: PNG and SVG written).
- Levels: `none` = nothing; `order1` = JDynCore's workload (JDyn adds nothing); `estimation` (default) and `full` = JDynCore's workload plus JDyn's step.
- Source edits: the module name and the `JDyn.qz_criterium`-style self-references (now `JDynCore.`), `_WORKLOAD_MODULE_OVERRIDE` in `model.jl`
  (while JDyn is precompiled the second workload model must be evaluated into a module JDyn owns; evaluating into JDynCore's `_WorkloadModel2` is lost),
  `precompile.jl` (the order-1 part only). Two test files that read `../src` read `../JDynCore/src`.

### 10.2 What a first attempt got wrong, and the fix

A plain split (JDyn runs `dynare(e.mod)` after JDynCore's order-1 build) gave a JDyn image of 5 MB and a first estimation of 93 s instead of 12 s.
Cause, reproduced with a two-package toy (A defines `h`, `m`; B's workload calls them): **Julia keeps in a package's image the specializations of
another package's methods only if they were inferred statically from that package's own code or named in a `precompile` call.** A call
by runtime dispatch, or through `Base.invokelatest`, compiles the callee but the image drops it (`A.n(::Any)` was kept, `A.n(::Int)` was not). Methods
a package owns are always kept, which is why the monolith never saw it, and `dynare()` reaches almost everything by runtime dispatch and the 20 `invokelatest` calls
of `_run_in_place!`. The fix is `src/precompile_statements.txt`: 490 `precompile(Tuple{...})` lines, what a process that loaded only the
precompiled JDynCore compiles while running the estimation workload (generated by `tools/split/gen_statements.jl`; statements about types of the generated model
module are dropped), executed in JDyn's precompile step together with the workload and an explicit `precompile` of `_estimation!`. All 490 apply.
Maintenance: after a change to JDynCore that alters signatures on the estimation path, regenerate the file (a statement that no longer applies prints a notice at
install and costs nothing but the lost caching; nothing breaks).

### 10.3 Results

Peak = largest resident set of a single precompile process (VmHWM); wall = time of that package's step as Pkg prints it. JDynCore then JDyn run one after the other:
Pkg started JDyn's process in the same second JDynCore's finished (no overlap), so the peak of the install is the larger of the two.

| level | monolith (main) | split: JDynCore | split: JDyn | split peak (largest) |
|---|---|---|---|---|
| `none` | 0.58 GB, 24 s | 0.58 GB, 23 s | 0.39 GB, 2 s | 0.58 GB (same) |
| `order1` | 2.79 GB, 255 s (earlier run 2.83 GB, 231 s) | 2.82 GB, 237 s | 0.48 GB, 3 s | 2.82 GB (same) |
| `estimation` (default) | **3.72 GB, 413 s** | **2.83 GB, 237 s** | **2.25 GB, 193 s** | **2.83 GB (-24 %)**, total 430 s (+4 %) |
| `estimation`, `JULIA_HEAP_SIZE_HINT=1500M` | 3.20 GB, 392 s | 2.35 GB, 254 s | 1.98 GB, 204 s | **2.35 GB (-27 % vs 3.20)**, total 458 s |
| `estimation`, fresh user install (`Pkg.add` of both specs, empty depot above the shared one) | | 2.84 GB, 242 s | 2.17 GB, 183 s | 2.84 GB |

The peak of the default install drops by a quarter and does not reach the 2.5 GB target: it is JDynCore's order-1 workload (2.8 GB, the same as the
monolith's `order1`), and the split cannot go below the order-1 build because that is one process. JDyn's step (the whole estimation stack) is 2.25 GB. The heap hint
(`JULIA_HEAP_SIZE_HINT`, read by the precompile child processes from the environment, so it is something the installer sets, not the package) lowers both
steps by 0.5-0.6 GB for 6-8 % more time; with it the split is below 2.5 GB, and the monolith is at 3.2 GB.

First calls (fresh process, `tools/perf/case.jl`, default level `estimation`; the monolith column is the build measured on the same day):

| | monolith | split |
|---|---|---|
| `using JDyn` | 2.3-2.7 s | 2.6-3.2 s (the several thousand forwarded names) |
| first `dynare(w.mod)` | 7.6 s | 4.0-4.2 s |
| first fs2000 order 1 | 9.9 s | 5.7-6.5 s |
| first fs2000 estimation | 12.1 s | 11.2-12.4 s |
| at `order1`: w.mod / fs2000 order 1 / fs2000 estimation | 8.5 / 12.9 / 105 s | 8.0 / 11.0 / 94 s |

First calls are not worse (the explicit statements make the first `dynare()` faster: they also cover the interpreter and results path that the monolith's workload left to runtime).
`using JDyn` costs up to 0.5 s more (thousands of `import` bindings and a second image to map).

### 10.4 Install

Pkg ignores the `[sources]` of a package added by URL, so one call with both specs (tested on branch `pkgsplit` from a clean project): `Pkg.add([PackageSpec(url=REPO, subdir="JDynCore"), PackageSpec(url=REPO)])`;
`Pkg.add(url=REPO)` alone fails with "JDynCore has no known versions". A clone needs only `Pkg.instantiate()`. The progress output shows `✓ JDynCore` and `✓ JDyn`
as separate steps. Julia 1.10 cannot read `[sources]`, so the root package requires 1.11 (`compat julia = "1.11"`); JDynCore alone has no 1.11-only code that is known of,
but 1.10 was not run here.

### 10.5 Costs and risks

- Edits in JDynCore rebuild both packages (the order-1 workload in JDynCore, then JDyn's step, about 190 s at the default level); an edit confined to `src/JDyn.jl` rebuilds JDyn only. For development use `none` as before.
- `src/precompile_statements.txt` is generated and can go stale (see 10.2); the level semantics do not depend on it.
- The root `[deps]` keeps all of the old dependencies besides JDynCore, so that `julia --project=. test/runtests.jl` runs unchanged.

## 11. Cold calls: what they compile, and the install-time list (22 December 2026)

**Measurement.** `bench/tier2/cold_probe.py` runs one file in a fresh process under `--trace-compile-timing`; `cold_report.py` sorts the
compiled methods into three classes. Over 22 cold runs (16 files, 6 of them also in Octave mode) compilation was 57-99% of the call. The part
that depends on the user's model (its residuals, derivatives, and what is specialised on them) was 0.05-1.2 s; the rest was JDyn's methods and
Base's and the libraries' methods on ordinary types, the same for every model. Compiling the model code in tiers (first quickly, later
fully) would therefore gain almost nothing, and was dropped; JDyn's own code can be compiled at install.

**The list.** The traces of 178 files over all feature areas (37 also in Octave mode) name about 5,400 methods, 500 s of compilation. The core (the first
16 files, and what three or more later files need: 3,700 methods) is compiled by default; the rest only with `JDYN_PRECOMPILE_WORKLOAD=full`.
- *Named, not run.* Running a workload in the wrapper package keeps only what is inferred statically (section 10), so the methods are named.
- *Stable names.* Julia numbers closures and keyword functions through the module, so any edit shifts them. The list stores stem and rank, or
  file and hashed source line. After the edits of this round 11 of 3,737 statements were stale; with raw numbers it was 386 of 3,414 in one half alone.
- *Three packages.* Everything in JDyn's image took 4.1 GB; split over JDynWarm and JDyn each step stays at about 3.0 GB.

**Files never traced** (`tools/precompile/held_out.txt`), first `dynare()` call in a fresh process, seconds, same quiet machine:

| file | before | after |
|---|---|---|
| `fs2000/fs2000_calib` | 15.4 | 2.5 |
| `conditional_forecasts/2/fs2000_est` | 33.1 | 12.1 |
| `optimal_policy/OSR/osr_example` | 17.3 | 5.5 |
| `var-expectations/3/example1` | 7.4 | 0.7 |
| `deterministic_simulations/rbc_det5` | 21.3 | 1.3 |
| `identification/kim/kim2` | 35.1 | 4.9 |
| `steady_state/fs2000_ssfile` | 9.0 | 2.0 |
| `model-inversion/nk-1/simulate` | 15.3 | 2.5 |

`using JDyn` takes about 0.6 s longer (3.7 to 4.3 s): most of a load is Julia checking the compiled code. XLSX.jl (0.6 s) is now loaded by
the first spreadsheet read. Install (three steps, same machine): 265 + 283 + 278 s, against 265 + about 200 s before.

**Left.**
- 0.5 to 2 s per first call: methods of Base and HDF5 on ordinary types (broadcasts, `view`, `haskey`, ...). They are on the list, but another
  package's image already holds them inferred, without native code, and Julia then does not store the native code compiled here. Tagging
  them as PrecompileTools does (`jl_tag_newly_inferred_enable`) made no difference. A custom system image would remove this and most of the load time.
- `simulate` (OccBin) and `smooth` are compiled once per combination of options (8 and 18 variants in the traces, up to 5 s each):
one normalised inner function would serve all of them.

## 12. Loading and cold calls, second round (23 and 24 December 2026)

**Packages that are loaded on demand.** Loading a package can invalidate compiled code. `using JDyn` threw away 2,954 compiled methods, among them parts
of Julia's own compiler (FillArrays' method of `any`, through Distributions) and of its logging and package loading (HDF5's and StringEncodings' methods
of `convert`, through MAT); Julia compiled them again in every session. Distributions (the unseeded gamma, beta and Weibull draws), MatrixEquations (`lik_init=4`)
and MAT are now loaded by the first model that needs them, as XLSX before. 54 invalidated methods are left, and 61 packages are loaded instead of 141.
MAT-files of levels 5 and 7 are read and written by JDyn itself (`JDynCore/src/matv5.jl`: the reader gives what MAT.jl gives on the 1,319 files at hand, and
Octave and scipy read what the writer writes); MAT.jl remains for version 4 files and MATLAB's own objects.

**But a package loaded during a run costs far more than one loaded at the start.** At the start its methods are there before JDyn's compiled code is
checked in; during a run they invalidate code that is in use. Counts of JDynCore's compiled methods thrown away: XLSX 21,700, Distributions 20,000, HDF5 10,000,
MAT 14,000 with HDF5, MatrixEquations 6,100, HDF5_jll 0. `occbin/filter/NKM_0_std_shocks` (a 7.3 data file) went from 8 to 64 s on its first call this way, all of it
compilation. So the common cases no longer load any of them (24 December): version 7.3 files are read through the HDF5 C library alone (`matv73.jl`),
spreadsheets by `xlsx_cells.jl`, and the gamma, beta and Weibull samplers are in `replay.jl`, bit for bit those of Distributions.jl. Left: MatrixEquations
(`lik_init=4`), MAT.jl and XLSX.jl for unusual files. `test/test_file_readers.jl` checks that a run loads none of them.
A library (`*_jll`) adds no methods and is free. Any new dependency on demand should be checked with the call below.
To list invalidations: `ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)` before `using JDyn`.

**No garbage collection while loading.** Everything read is compiled code that stays; the two or three collections took a quarter of the loading time. JDynStart, loaded first,
switches the collector off, and JDyn's `__init__` switches it on again.

**Base's methods.** About half of the traced statements are methods of Base on Base's own types. Named in JDyn's list, most were not kept:
Julia does not store the code of a method that a package loaded before already holds without native code. The image of a package without dependencies has no such
neighbours, so JDynStart compiles them (`JDynStart/src/precompile_statements.txt`).

**Own copies of what Julia's image holds without machine code** (24 December). Julia's system image contains many methods of Base type-inferred but not compiled, such as
`in(::String, ::Set{String})`. `precompile` finds the inferred code, and the native code made for it is not saved, because it belongs to another image; a copy made
while the package is built is dropped at load ("we already got a code instance"). About 80 such methods were compiled in nearly every session, 0.5 s or more
of each first call. `own!` in `JDynStart/src/statements.jl` infers a copy of its own, which the package keeps in a vector and saves with its machine code; `register!`, called
from `__init__`, passes the copies to `Base.StaticData._insert_backedges`, the check Julia applies to any package's code, and puts the valid ones into the method caches.
They are discarded like all other code when a method they use is redefined (`test/test_precompile_list.jl`). JDynWarm and JDyn do the same for what the images before them hold
uncompiled. This uses internals of Julia 1.12: other versions skip it and compile at run time, as before. Registering 300 copies takes 0.2 ms.

**One body for every set of keywords.** A function with keywords is compiled again for each set of names and types. `Estimation(m; ...)` got the options of the
estimation command as keywords, so every new command cost 5 seconds or more; `first_order`, `smooth`, `posterior_mode`, `newrat`, `csolve` and `_dynare_solve` a second
or more for each combination or each caller's closure. They now collect the keywords (`_kwdict`) or wrap the function (`_Fn`) and run one compiled body.
The rule for new code: options that come from the user's file go into a dictionary, not into keywords.

# 13. Generated model functions run before they are compiled (`src/tape.jl`, 24 December 2026)

What a first call still compiled after section 12 was mostly the user's own model: the preprocessor writes its residuals and derivatives as Julia functions, new for
every model, and Julia needs about 0.1 to 0.2 ms for each operation in them (`walsh`: 4 s; the fourth derivatives of `ep/hybrid/rs`: 3 s, for one call).
These functions are plain lists of assignments, so they are translated when the model is loaded into instructions for a small register machine: no compilation, and
the same operations in the same order, so the same bits (`test/test_tape.jl` compares them with the compiled functions on ten of Dynare's models).

| | operations | evaluator | compiled | compilation saved |
|---|---|---|---|---|
| `walsh`, residuals | 1,906 | 12 us | 14 us | 1.1 s |
| `walsh`, Jacobian | 4,540 | 57 us | 35 us | 3.0 s |

A function is compiled after 20,000 calls (`JDyn.JDynCore.TAPE_CALLS[]`; 0: at the first call, as before). Compiled at once: functions with comparisons or
functions the evaluator does not know, models with external functions, Octave mode, and any call with other arguments than `Vector{Float64}` (dual numbers).
