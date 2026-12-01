# Higher-order news OBC (obc_order = 2) and cubature: progress log

Branch `obc-ho` (pushed to `origin wip/obc-ho`), based on `wip/obc` at 5f0d3a0. Specification: pydyn's prototype
`pydyn/obc_ho.py` (`HigherOrderNews`), design in pydyn `docs/OBC_PROGRESS.md` and `reference/dynareobc_octave/README.md`.

## State / next step

TASK 4 (started 2026-12-01; spec: pydyn branch `obc` at 6c285af, docs/OBC_REGIME_HO.md section 9). Step 1 (merge `main`, all 11 OccBin/OBC test files pass) DONE and pushed (d4c18e4).
Step 2 (port: integer search default 0 for the regime formulation / 0.1 s for the LCP formulation; split failure rule = whole-run limit `obc_cubature_undecided_tolerance` + per-period limit
`obc_cubature_undecided_period_tolerance` + `obc_cubature_undecided_run_start` + floor; scope/partial/running totals; one warning) DONE: `src/obc_cubature.jl` (rule, errors, `_cub_run_check`,
`_cub_results`), `src/obc_ho.jl`, `src/obc_regime_ho.jl`, `src/occbin.jl`, `src/obc_filter.jl`; tests `test/test_obc_cubature_rule.jl`. Docs `OBC_CUBATURE_FAILURES.md`, `OBC_DYNAREOBC_DIFFERENCES.md` copied from pydyn.
Remaining: step 3 (cross-port runs, `bench/obc_cross_regime_ho.jl` extended, results in `bench/results/obc_cross_regime_ho.md`), step 4 (cost table, `bench/obc_cost_regime_ho.jl`), JDyn timings into the docs, final report.
Resume: `source /root/jl/jdyn_env.sh; julia --project=. test/<file>.jl`; Revise server: see the task notes (`/root/jl/devenv/revise_server.jl`). Push only to `origin obc-ho:wip/obc-ho`.

(Older state, TASK 3:)
TASK 3 (started 2026-11-25): Part A (split cubature failure rule) DONE and tested; Part B (order 2 and cubature for the regime formulation, `src/obc_regime_ho.jl`) DONE and tested
(`test/test_obc_regime_ho.jl`, 2497 checks). Remaining: cross-port runs against pydyn (`bench/obc_cross_regime_ho.jl`), cost table (`bench/obc_cost_regime_ho.jl`), move the earlier scratch
scripts into `bench/`, write the section "Task 3" below with the numbers, final report. Main merged at 1bb4530.

MAINTENANCE TASK (three jobs, started 2026-11-25). Job 1 (bound the OccBin rule memo): DONE, see "Rule memo budget" below. Job 2 (news-filter "horizon too short" status, opt-in
`obc_horizon_max`): DONE, see "Horizon too short" below. Job 3 (merge `main` into `obc-ho`, tighten the `bf` replay): merged, see "Merge of main" below.
Resume: `source /root/jl/jdyn_env.sh; julia --project=. test/<file>.jl` (one file at a time; first run after a `src` edit precompiles for ~4 minutes). Push only to `origin obc-ho:wip/obc-ho`.

(Older state, cubature port:)

CUBATURE PORT (current task; spec: pydyn docs/OBC_HO_PERF.md). Steps 1-6 DONE (full average with cached factorisations; defaults full average + level 11; up-front M diagnostic; failure handling; two
constraints at higher order; regions = k with DynareOBC's splitting, validated against ref_o2cub4.mat). Cross-port checks vs pydyn done for steps 1, 4, 5. NEXT: final report to the coordinator (see the sections
"Step 1" timing table, "Steps 4 and cross-port checks", "Step 5", "Step 6" below).

State: H1, H2, C1 done. Follow-up (rule 7, regime selection, end-to-end estimation) done, see docs/OBC_ESTIMATION.md. Task 1 (mod-file/workspace/keyword routes and refusals for the higher-order options) and Task 2 (estimation under obc_method, steps a-d, docs/OBC_ESTIMATION.md) done; test_obc_ho.jl (85), test_obc_estimation.jl and the existing OccBin/OBC suites pass.
Next step: review by the coordinator; the cubature step is untouched (being redesigned elsewhere).
Perf items from pydyn docs/OBC_HO_PERF.md adopted (affine state-to-gap map, Cauchy-Schwarz skipping with norm-sorted points, mean-point
identity, Sobol cache). Active-set singular-block guard added (src/obc_solvers.jl, `OBC_PIVOT_RTOL`).
Next (optional): wire obc_order & co into mod-file options / results.jl; several regions; tied-wedge class; order 3.
To resume cold: `source /root/jl/jdyn_env.sh; julia --project=. test/runtests.jl test_obc_ho.jl` (first run precompiles JDyn: ~4 minutes).
Quick iteration without precompiling: load JDyn, then `Base.include(JDyn, "src/obc_qmc.jl"); Base.include(JDyn, "src/obc_ho.jl")`.

## Files
- `src/obc_ho.jl`: `ObcHO`, `obc_ho(ob; ...)`, `obc_ho_simulate`, `ho_expected_path`, `ho_gap_path`, `ho_conditional_root`, `ho_news_shocks`,
  `_simulate_obc_ho` (entry point), option parsers `_obc_order`, `_obc_int_option`.
- `src/obc_qmc.jl` + `src/obc_sobol_data.jl`: Dynare's unscrambled Sobol generator (direction-number tables generated from
  `mex/sources/sobol/sobol.f08`) and Dynare's inverse normal CDF; `qmc_normal_points(dim, level)`.
- `src/occbin.jl` (`simulate`): new keywords `obc_order=1`, `obc_cubature=false`, `obc_periods_of_uncertainty=16`, `obc_qmc_level=10`,
  `obc_cubature_regions=1`; routed to `_simulate_obc_ho` when `obc_order != 1` or `obc_cubature`. `src/JDyn.jl`: two `include`s.
- `test/test_obc_ho.jl` (registered in `test/runtests.jl`), data in `test/obc/ho/` (DynareOBC output copied from pydyn's
  `reference/dynareobc_octave`, plus `scipy_x.mat`: SciPy's unscrambled Sobol points mapped to normals, for one comparison).

## Design notes
- State (y1, y2, o) as in the prototype; everything in declaration order (decision-rule rows are permuted once).
- The expected path and the gap along it are affine in (y1, y2, kron(y1s, y1s), o_pre) and in the first period's lag and shock, so the map
  (`qc, Q1, Q2, Qw, Qo`) is built once (`_ho_build_q_map!`); a period costs five matrix-vector products, the LCP and, with cubature, one
  N x npoints product. `ho_expected_path` / `ho_gap_path` (the recursion itself) are kept as the reference the map is tested against.
- LCP: `solve_active_set` on the T x T block, then the rows beyond the horizon are checked, then `solve_news` with `Mb`, `qb`
  (horizons T/4, T/2, T) as in the order-1 loop. Trivial test as in the prototype: all q >= -1e-8 max(1, max|q|) gives zero wedges.
- One constraint, a complementary pair (the class `obc_system(...; method = :news)` accepts). Tied-wedge (regime formulation) is not done.
- `simulate(...)` through the new loop solves every period (zero shock rows are real zero draws); `piecewise` = with bound, `linear` = the
  pruned simulation without bound. `obc_raise = false` is not supported there (an `ObcError` is always raised).
- Not done: order 3, several regions, CATCH, mod-file / results.jl wiring of the new options.

## Results (nk model, horizon 32, check ahead 32, 300 shocks)
- order 1 / order 2 vs DynareOBC: 4.4e-16; M: 8e-17; R R' vs Rcc Rcc': 3.7e-19 (R columns are in the same order as Rcc, signs differ).
- cubature, DynareOBC's root and points injected: 6.7e-16. Own root with signs aligned to Rcc and own Dynare-Sobol points: ~1e-15.
- Sobol: `qmc_normal_points(12, 9)` equals `sob_o2cub.mat` to 1.8e-15 (Dynare's own generator ported, not SciPy's).
- Own root, unaligned eigenvector signs: 1e-5 to 1.4e-4 (QMC error of the one-region rule: depends on the arbitrary signs). pydyn's 1.49e-6 is
  reproduced exactly (1.4878498e-6) with pydyn's sign pattern and SciPy points: the pydyn "< 5e-6" is luck of the signs, not a property of the rule.
- us per period (min of 5, 300 periods): order 1 1.3, order 2 1.5, cubature level 9 80, level 10 200; pydyn same machine: 26, 39, 372, 677.
- Singular active-set block (simple1_occ.mod, shock -0.02): the old solver returned :ok with wedges of 1.8e14 (and `simulate` then died with
  SingularException); now :no_solution (ObcError), as pydyn.


## Cubature port, step 1: the full average (`obc_cubature_regions = all`)

Option: `obc_cubature_regions = all` (also `:all`, `"all"`, `0`; mod file `options_.occbin.obc_cubature_regions = 'all';`), internally `regions = 0`; `1` keeps working; k > 1 is refused
until step 6. The result is `(sum over relevant points of y) / (number of points)`; points that need no wedge contribute zero. Code: `src/obc_cubature.jl` (point solver, cache, lockstep
solver), `_cub_all!` and `ho_news_shocks` in `src/obc_ho.jl`. `h.cub.mode` selects the solver: `:scalar` (the existing `solve_active_set` per point), `:cache` (default), `:group`.

* `:cache`: the same scalar guess-and-verify iteration (same sequence of sets per point, hence the same solution when there are several), but the linear solve uses an LU of
  M[A, A] cached by the set A (packed key), memory-capped at 256 MB (cleared when exceeded), with the pivot guard of `_complementary_solution` applied once when the entry is made (a block
  that fails the guard fails the iteration at that point, as in the scalar code). LU instead of a stored inverse: in Julia a solve with a stored LU is O(k^2) and has the accuracy of the scalar
  solve, so no conditioning threshold is needed (pydyn applies its inverse only when cond_1 <= 1e4).
* `:group`: the points of a period in lockstep; points with the same set are solved with one multi-right-hand-side `ldiv!` against the cached LU. Sets up to 128 wedge periods.
* Verified column by column (test_obc_ho.jl, 4,400 assertions): 1,500 gap paths, ok flag and wedges equal `solve_active_set` (cached iteration and lockstep, <= 1e-12); a 20 kB cache that is cleared
  repeatedly changes nothing; the three modes give the same simulation (<= 1e-12); the average equals a hand-written loop over the relevant points; vanishing variance gives the solution at q.

Timing (microseconds per period of `obc_ho_simulate`, order 2, horizon 40 + check-ahead 40, 100 periods, minimum of 5 repeats, one BLAS thread, `cache` figures are cold start
including building the cache over the 100 periods; shared 2-core machine with a soak test running at nice 19, load average 1.6-1.9 during the run; script /tmp/ho/bench1.jl, not in the repository).
nk = test/obc/ho/nk_occ.mod with the DynareOBC shock sequence (100 periods: all bind); NKM = test/ref_occbin/occest_nkm.mod (Dynare's tests/occbin/filter) with shocks 5 sd, seed 3
(93% of the periods have wedges at level 11). "relevant" = average relevant points per period.

| model | level | points | relevant | loop only (existing scalar solver) | + cache | + grouping | pydyn (full average, level 11; its figures: nk ~14 ms, NKM ~3.5 ms) |
|---|---|---|---|---|---|---|---|
| nk | 9 | 1,023 | 735 | 4,950 | 1,455 | 1,651 | 4,270 (L9, regions all, nk) |
| nk | 11 | 4,095 | 2,943 | 20,217 | 5,820 | 6,199 | ~14,000 |
| nk | 13 | 16,383 | 11,744 | 79,748 | 23,359 | 25,163 | - |
| NKM | 9 | 1,023 | 370 | 2,569 | 589 | 563 | 1,958 (L9) |
| NKM | 11 | 4,095 | 1,484 | 9,728 | 2,261 | 2,285 | ~3,500 (65% relevant there; here 36%) |
| NKM | 13 | 16,383 | 5,939 | 38,137 | 9,459 | 9,948 | - |

Per relevant point: nk 6.9 us (loop), 2.0 us (cache); NKM 6.6 us (loop), 1.5 us (cache). The cache buys 3.4-4.2x over the loop; grouping buys nothing in Julia (it is 0-10% slower on nk, equal on NKM)
because the per-point solve is already a few microseconds; the default is `:cache`. Sets in the cache after 100 periods: nk 2,931 / 6,418 / 12,362 (levels 9/11/13), NKM 655 / 1,129 / 1,806.
Maximum difference of the simulated wedges between the three modes: 1.7e-16.
Note: the NKM rows are not at pydyn's shock scale (pydyn has 65% of points relevant): per relevant point the NKM cost is ~1.5 us against pydyn's ~2.4 us (3.5 ms / ~2,660 points).

### Steps 2 and 3
Defaults with cubature on: `obc_cubature_regions = all`, `obc_qmc_level = 11` (4,095 points); `obc_ho(...; qmc_level=11, regions="all")`. Tests that relied on one region at level 9/10 now pass `regions = 1` (and the level) explicitly; the DynareOBC checks (regions 1, level 9,
injected root and points) are unchanged and hold. The M diagnostic: `cub_m_diagnostic(M, n_c; level)` reuses `m_diagnostics` (level `:s`: S-matrix LP and one leading P block, `is_p = nothing`; `:full`: exact P tests); key = hash of M. It is one-way: a non-S matrix means some paths have no
solution; an S-matrix does not guarantee that every path has one (pydyn's borrowing-constraint example is S and still has failing points).


### Steps 4 and cross-port checks
Failure handling (`_cub_classify`, `_cub_all!`, `_cub_one!`, `CubLP`, `CubatureFailure` in src/obc_cubature.jl and src/obc_ho.jl): as pydyn's `_classify`: LP on the head rows (class a), LP on all rows (class b), then the MILP at horizons T/4, T/2, T
(`solve_news(...; diagnose=false)`, new keyword) with one time budget per point (`obc_cubature_milp_time_limit`, default 1 s; 0 gives class c at once), a solution returns y, a time-out is class c, otherwise b if the head-rows MILP at
horizon T finds a solution, else a. Tolerance 1e-6 max(1, |p|); an LP feasible by less than that goes to the MILP. The two LPs are native HiGHS models built once per parameter set (`CubLP`: only the row lower bounds change per point,
HiGHS keeps the basis), through the C API already used in src/highs.jl. `ObcError` gained a `detail` field (the `CubatureFailure` payload: period, n_failed (lower bound when the search stopped early), n_relevant, n_points, counts a/b/c,
n_active_set_failed (upper bound on the failures; `nothing` for one region), tolerance, advice); the 3-argument constructor is unchanged. Tolerance mode: result = (sum over solved relevant points) / (P - F); F > tolerance x (relevant points)
raises; `obc_ho_simulate` returns `dropped` and `relevant` per period, one warning per simulation, per-period counts in `news.infos`, class totals in `stats` (`failed_a/b/c`, `dropped_points`, `dropped_periods`).
What (b) does not prove: it says that no y >= 0 meets the gap conditions on all N rows while the head rows alone can be met; it does not establish that a longer horizon has a solution (on borrcon with horizon 96 + 96 no point fails; that is evidence, not proof).
One-way diagnostic note: an S-matrix M (borrcon) does not guarantee that every path has a solution.

Cross-port against pydyn run directly (pydyn 0abe8e7), the same root R and points xi injected from JDyn, the same gap paths q from JDyn's simulation (20 per case), full average, horizon 40 + 40 (nk, NKM) or 32 + 32:
| case | max abs difference of the wedges (tolerance 0) | tolerance 0.95: wedges / dropped counts | tolerance-0 failure payload (a, b, c, n_failed, lower bound, active-set failures, relevant) |
|---|---|---|---|
| nk level 9 | 1.5e-16 | 1.5e-16 / - | no failures |
| nk level 11 | 7.8e-16 | 7.8e-16 / - | no failures |
| NKM level 9 | 4.4e-13 | 4.4e-13 / - | no failures |
| NKM level 11 | 4.4e-13 | 4.4e-13 / - | no failures |
| borrcon level 5 (class b) | all 20 q raise in both | 6.9e-17 / dropped counts equal in 20 of 20 | identical in 20 of 20 |
| sw_cp level 5 (class a) | all 20 q raise in both | 1.9e-13 / dropped counts equal in 20 of 20 | identical in 20 of 20 |
(NKM: 4e-13 is the difference of the two ports' M and q, not of the solvers.) Script: /tmp/ho/xport_jl.jl + xport_py.py (not in the repository).

Failure-handling costs (level 11, 4,095 points, 8 periods, minimum of 5 repeats, one BLAS thread, shared machine, load average 1.6-1.9; pydyn's figures from its doc in brackets):
| model | mode | JDyn | pydyn |
|---|---|---|---|
| borrcon (13% of points fail, class b) | raise (tolerance 0) | raised in period 1 after 33 ms (526 active-set failures) | 359 ms |
| | tolerance 0.2 / 0.7 | 114 / 110 ms per period; 4,318 of 32,760 relevant points dropped (13.2%) | 2.5 s per period; 13.1% (4,275 of 32,749) |
| sw_cp (class a) | raise | raised in period 1 after 4 ms (1,341 active-set failures) | 42 ms |
| | tolerance 0.2 | raised in period 1 after 76 ms (>= 450 failed points counted) | 1.14 s (507) |
| | tolerance 0.7 | 268 ms per period; 12,905 of 22,512 dropped (57%) | 3.5 s per period; 58.2% |
Per classified point (tolerance mode, everything included): 0.17-0.21 ms, against pydyn's 2.3-5 ms. No MILP was needed in these runs (as in pydyn); the MILP step is tested by forcing it (an always-feasible LP).


### Step 5: two constraints at higher order
`obc_ho` accepts every model with complementary pairs (OccBin allows two constraints). Layout: wedge vector `nT = nc T` stacked constraint by constraint (as `sys.M`); the rows of `q`: the head rows (`nT`, constraint-major) then the rows
beyond the horizon (`nc (N - T)`, constraint-major) = the layout of `Mf = [M; Mb]`; `h.rows[t, c]` is the row of constraint `c` in gap period `t`, `h.aC/aB/aA/aJ` are `nc x n` (`nc x nx`), `h.a0` a vector, `h.nT`, `h.NR`.
The root is built per constraint (the gap i periods later responds like the gap now to a shock now). Single-constraint results are unchanged (the layout reduces to the old one; all earlier tests pass).
Tests (test/test_obc_ho.jl, obc_zlb2.mod, horizon 24 + 24, shocks 5 sd): order 1 equals JDyn's own order-1 news simulation (levels 1.0e-14, wedges 1.4e-14 at 100 periods, both constraints bind together in 46); the affine map of q equals the recursion + gap
definition for both constraints (< 1e-12); the three cubature modes agree (<= 9e-16), the full average equals the loop over the relevant points. Cross-port, pydyn with the same root and points, level 7, 20 gap paths: 1.8e-15.
Timing, zlb2 (two constraints), per period, 100 periods, minimum of 5: level 9: loop 22.1 ms, + cache 6.0 ms, + grouping 6.7 ms (764 relevant points, 15,579 sets cached); level 11: loop 81.1 ms, + cache 26.0 ms, + grouping 26.0 ms
(3,053 relevant, 42,657 sets); pydyn's figure for zlb2 at level 11: 99.8 ms. As pydyn found, the sets hardly repeat with two constraints (the cache still gives 3x here: 15,579 sets for 76,400 solves).

## Step 6: regions = k (DynareOBC's splitting)
`obc_cubature_regions = k > 1` (`_split_regions`, `_cub_regions!`, `_cub_unit` in src/obc_ho.jl): the relevant paths are described by their direction and the direction of their negative part, reduced by Gram-matrix principal components
(components below pruning_cutoff x the largest variance dropped, at most max_cubature_dimension kept), the region with the largest within-sum-of-squares is split at Otsu's threshold along its first principal axis until there are k regions;
each region contributes (its size) x (solution at q + R mean(xi of the region)); failures classified as for points, a failed region counts all its points (`unexamined` = regions not yet solved). Fewer relevant points than regions: each is its own region.
Not default; like one region it does not price tail risk (documented). Validation (test_obc_ho.jl "four regions", nk, horizon 32+32, level 9, regions=4, DynareOBC's root and points injected, ref_o2cub4.mat): periods agreeing to < 1e-12 are counted against
the reference (JDyn: 294 of 300 agree to < 1e-12, six differ up to 0.0061; pydyn: 294 of 300, six differ by up to 0.006 from near-ties of the Otsu split); the test requires >= 290 and max < 0.01.


## Rule memo budget (maintenance job 1)
Background (pydyn soak test, `soak/repro/occbin_rule_trie_memory.py`): at extreme parameter vectors the inversion filter's root search visits hundreds of thousands of distinct regime
guesses and `_RuleTrie` memoised them all. Reproduced in JDyn: NKM (Dynare's tests/occbin/filter, `occest_nkm.mod`), vector (109.65435, 2.234926, 0.645373, 0.660980, 0.9999999229, 0.78819, 0.0042891, 0.0101122, 6.0573e-05), news not involved
(`obc_method = occbin`), inversion filter: **231,173 nodes, `Base.summarysize` 1,294 MB, peak RSS 2.3-2.6 GB, 15-23 s, ends with code 304** (pydyn: 232,740 nodes; the count varies with the random root search).
Note: pydyn builds `Occbin` with its own default `qz_criterium` (1 + 1e-6), JDyn passes the estimation's (1 - 1e-6, Dynare's choice for lik_init 1); at the vector above rhos = 0.99999992 exceeds
1 - 1e-6, so JDyn stops with a Blanchard-Kahn failure (code 3) unless `qz_criterium` is set to 1 + 1e-6 as in the reproducer (done in the test and the scripts). A difference between the ports, not changed.

Change (`src/occbin.jl`): `OCCBIN_RULE_MEMO_BYTES` (a `Ref`, default 128 MiB) is the budget per Occbin object, counted as 8 (n^2 + n n_exo + n) bytes per stored rule. A rule that would exceed it is computed
by the same arithmetic and used, but not stored; the rest of that guess is computed the same way (the parent is not a node), as the un-memoised code. `_RuleTrie` gained `bytes` and `refused`;
`rule_memo_stats(ob)` gives `(nodes, bytes, refused)`; `_RULE_MEMO_PEAK`/`reset_rule_memo_peak!()` the high-water mark of one trie. Nothing else changed.
The Python port (read only) has the same idea with a byte budget of 384 MiB (`rule_memo_bytes`); JDyn's default is 128 MiB (see below), the semantics are the same.

Numbers (machine shared with another agent, load average 2-3 on 2 cores, noted per measurement):
- Largest trie of any Occbin object over `test/test_occbin_memo.jl`'s battery (NKM 4 vectors, small NKM 3, rbc two constraints with PKF and smoother, bf 6 vectors, simulations of rbc_occbin, obc_zlb, nk_zlb2, obc_zlb2): **858 nodes, 0.52 MiB**.
  Over 300 NKM evaluations in a random walk (1% perturbations): 15-16 nodes (80-86 kB) per evaluation. Default 128 MiB = 245x the largest ordinary trie (>= 20x asked); about 24,000 nodes at the NKM's 5.4 kB per node.
- Extreme vector, one evaluation (including the same random search; times vary by +-30% with it): before 15.5 s / peak RSS 2,338 MB; default 128 MiB 11.1 s / 951 MB; 16 MiB 19.4 s / 737 MB (3,120 nodes);
  budget 0 (no memo at all) 39.8 s / 746 MB. The baseline RSS of a JDyn session is about 700 MB, so the memo adds at most the budget plus garbage. The memo still pays off (no memo is 3x slower),
  so the budget is not set small. The failure itself (code 304) still takes 11 s: the budget fixes memory, not the length of the search.
- Lifetime: `_RULE_TRIES` is a WeakKeyDict on the Occbin object, and the filter builds a new Occbin per evaluation, so tries are released with it: after 300 evaluations (full GC every 50) live tries 0, GC live bytes flat at 36.6 MB, RSS flat at 714 MB. No accumulation.
- Normal path, one `log_posterior` (min of 5, ms, NKM vectors 1-4 / small NKM 1-3), before (f477d7d) vs after, load average about 2: 68.9 75.2 65.0 69.2 / 47.2 46.8 48.7 against 78.1 63.8 64.1 67.6 / 43.7 48.0 47.9: no measurable difference (noise +-10%).
- Bit for bit: `test/test_occbin_memo.jl` (12 + 3 + 3 assertions, ~2 min) runs the whole battery (57 results: log posterior and its failure code, every field of the inversion filter result with a fixed `rng`, PKF result, smoother, simulations)
  under the default budget, budget 0, 40 kB (about 7 nodes) and 400 kB, and compares with `same` (Float64 bit patterns, `isequal` structure): all identical, and the trie never exceeds the budget. The last testset is the reproducer
  (budget 16 MiB: code 304, trie <= 16 MiB, 12 s). It is not "fast" (the failing search itself takes 11-12 s); the whole file takes about 2 minutes.


## Horizon too short in the news inversion filter (maintenance job 2)
Semantics follow what pydyn's other agent implemented (pydyn-soak commit 68826e3: `pydyn/obc_filter.py`, `tests/test_obc_horizon_cause.py`), ported to JDyn.

Failure causes of a trial point (`OBC_FAILURE_CAUSES`, src/obc_filter.jl): `:horizon_too_short` (LCP: the linear programme on all rows is infeasible while the one on the head rows is feasible; regime solver / integer programme:
its own status), `:no_solution` (proved: the head rows cannot be met either; regime solver: no solution, integer programme attempted), `:undecided` (active set did not decide, no integer programme run, the default; or the
integer programme found nothing without a proof), `:milp_timeout`, `:numerical` (code 311). The numeric code of the filter stays 313 per trial point and 304 for the period; defaults, values and codes unchanged (news log posteriors at
all stored NKM / small NKM vectors compared bit for bit with commit f477d7d: identical, also the filter paths and the extreme vector's -Inf/304).
- `_SolverStats` (`solver.stats`) gained `causes` (cumulative), `period_causes`, `retries`, `retried_ok`, `retry_seconds`, `period`, `last_cause`.
- `InversionFilterResult.failure` (new last field, `nothing` unless code 304 with a news solver): `ObcFailure(period, primary, counts, horizon, horizon_max, advice)`. `primary` = `:horizon_too_short` if any trial point of the failing
  period failed so, else the most frequent cause, or `:root_search` when no trial point failed in the solver. `advice` e.g. "news horizon 40 too short at period 66: try obc_horizon >= 80 (or set obc_horizon_max to retry with a doubled
  horizon)" (pydyn's wording; JDyn adds "(obc_horizon_max = X was tried)" when a maximum was set).
- Estimation: `obc_failure(est)` returns it (`nothing` after a success and for obc_method = occbin); `est.last_info` becomes "inversion filter failed in period 66 (info 304); news solver: undecided (...)" (only for the news solver);
  `est.last_info_code` is still 304. `begin_period!(solver, t)` / `failure_info(solver)` are the hooks of `inversion_filter` (no-ops for OccBin's own solver).
- `obc_horizon_max` (default off = 0): a trial point that fails with `:horizon_too_short` or `:undecided` is solved again with the horizon doubled (40 -> 80 -> ... up to the maximum, `check_ahead = max(h, check_ahead)`), by a larger
  solver built once and kept in `solver.retry.big` (per parameter vector, since the solver is rebuilt with the Occbin object); a retried success is not counted as failure (errors[313] and causes decremented, as pydyn),
  `retries`, `retried_ok` and `retry_seconds` (time in retries, building the larger solvers included) report the cost. A retry stops when the larger solver fails for another cause. Routes: keyword `obc_horizon_max=` of `Estimation`,
  `occbin=Dict("obc_horizon_max" => 80)`, native `options_.occbin.obc_horizon_max = 80;`, `set_obc!(est; horizon_max=80)` (0 = off). Refusals (ArgumentError): not a positive integer or 0, below `obc_horizon` (also when the
  horizon is raised later), a model without constraints (EstimationError). It is not an option of `simulate` (a simulation raises `:horizon_too_short`).
- Test: `test/test_obc_horizon.jl` (13 + 10 + 28 + 279 assertions, ~35 s).

Numbers (load average ~2). pydyn's A#75 vector (NKM): OccBin -210551.27794614976 (pydyn's: ...947312, difference 1.2e-6 = 5e-12 relative: the ports' arithmetic); news horizon 40: -Inf, code 304 at period 66 (pydyn: period 66), cause
`undecided` for all 110 failed trial points (pydyn: horizon_too_short or undecided); `obc_horizon_max = 80`: -210551.27794476267, **|news - OccBin| = 1.4e-6 = 6.6e-12 relative**, 161 retries all solved, 0.04 s in retries (0.27 s for the
evaluation). `obc_horizon_max = 160` at the four stored NKM vectors: bit for bit the default's values. borrcon (long binding spells), horizon 20, 400 random trial points: 121 failures, all `horizon_too_short`, in the LCP and in the regime
solver alike; with `obc_horizon_max = 80`: 28 failures left, 93 of 192 retries solved.
Not proved: that `undecided` at the extreme vector is a horizon problem (it is the empirical finding that horizon 80 solves them); the status does not say so because the cheap checks cannot decide it.
Differences from pydyn: the integer-programme outcomes `:horizon_too_short` / proved `:no_solution` are used when `obc_milp_time_limit > 0` (pydyn counts them `undecided`); `ObcFailure` has `horizon_max`; `retry_seconds`.
Not aligned: pydyn builds `Occbin` with its default `qz_criterium` (1 + 1e-6) in the estimation, JDyn with the estimation's (1 - 1e-6 for lik_init 1, as Dynare).


## Merge of main (maintenance job 3)
Merge commit of `origin/main` 493b529 (76 commits since a487e5d). Conflicts: `src/JDyn.jl` (export list: kept both), `test/runtests.jl` (test list: kept both, plus the two new test files), `src/occbin_estimation.jl`
(OccBin smoother's inversion filter: main's `rng=_ivf_rng(m)` together with this branch's news `solver=` hook and `horizon_max`). Everything else merged automatically (`occbin_filter(est, theta; rng=_ivf_rng(est.model))` merged cleanly with the failure bookkeeping).
One fix of main's code, needed by a test (src/estimation.jl, 2 lines): blank bounds in `estimated_params` are NaN and main's `est.lb, est.ub = max.(plb, lb), min.(pub, ub)` propagated NaN, so `sample_posterior` (which now checks proposals against `est.lb/est.ub`)
rejected every proposal (acceptance 0.0 in the small-NKM chain test; chain stuck at its start). Now NaN means "use the prior bound". Main's session should take or replace this.
`occbin_solver` refusing `loglinear`: no OBC/OccBin test sets loglinear except `test_occbin_estimation.jl`, which already expects the refusal.
`obc_method = occbin` is bit for bit main's own OccBin: log posterior (hex) and filter results (filtered shocks, states, residuals, regimes, code; fixed rng) at the 4 NKM, 3 small-NKM stored vectors and 6 bf vectors, 26 comparisons, identical between main 493b529 and the merge.
bf replay in `test/test_obc_estimation.jl`: `nmis <= 10` tightened to `nmis == 0`; it holds (0 disagreements in 'fails or not' over the 100 replayed states) now that each evaluation's random search is seeded.
Tests after the merge (each file alone, `julia --project=. test/<file>.jl`, or `test/runtests.jl <files>`): all pass for test_occbin, test_occbin_options, test_occbin_estimation, test_obc, test_obc_news, test_obc_estimation, test_obc_ho, test_occbin_memo, test_obc_horizon,
and (runtests.jl) test_matlab, first_order, examples, loop, moments, auxiliary, loglinear, review, korder, moments_order2, estimation, perfect_foresight, smoother, shock_decomposition, results, review_findings, review2_findings, results_estimation, perf_seeds,
forecast, optimizers, acceptance_smoke (0 tests), nonlinear_estimation. test_plotting.jl: environment error (opens /root/jl/src/Dynare.jl/test/models/example1/example1.mod, absent here), not a test failure. NOT run: the files that came with main
(test_pac, optimal_policy, dseries, posterior, samplers, parity_*, dsge_var, plots, plots_auto).
State: all three jobs done and pushed. TASK 2 (obc_formulation, step 0-4): done, see "Cost of the regime formulation" below and docs/OBC_ESTIMATION.md; nothing open.


## obc_formulation (task 2): cost of the regime formulation
Machine: 2 cores shared, load average 0.8-1.1 during the measurements. Min of 7-9 evaluations; scripts /tmp/ho/cost.jl, cost2.jl (not in the repository). Likelihood evaluation, ms:
| model | OccBin | LCP | regime before profiling | regime after | regime / LCP | OccBin / regime |
|---|---|---|---|---|---|---|
| NKM (full, 9 parameters), stored vectors 1-3 | 65.3 / 67.2 / 57.6 | 4.4 / 3.6 / 3.6 | 11.9 / 9.6 / 10.0 | 4.3 / 4.1 / 4.0 | 1.2x | 15x |
| small NKM, vectors 1-3 | 58.7 / 70.3 / 66.7 | 2.8 / 2.9 / 2.7 | 12.2 / 12.6 / 12.4 | 3.7 / 3.5 / 3.5 | 1.3x | 19x |
| zlb2m_0 (two constraints, exact, d = 0; auto = LCP) | 48.7 | 2.3 | 10.5 | 3.7 | 1.6x | 13x |
| zlb2m_1e-2 (two constraints, zlb approximate d = 0.0100; auto = regime) | 107.8 | 2.3 | 19.1 | 4.9 | 2.1x | 22x |
(pydyn: regime ~1.3x LCP, 2x with two constraints, 3-4x faster than OccBin.) Small-NKM mode search (mode_compute = 4): OccBin 9.8 s (99 evaluations), LCP 0.5 s (118), regime 0.5 s (99; before profiling 1.2-1.5 s).
Chains 2 x 300: OccBin 49 s, LCP 2.7 s, regime 3.0 s (before profiling 7-8.7 s); draws and acceptance (0.367, 0.373) identical in all three. bf (regime solver) chains 2 x 150 now 3.6 s (5.6 s before). Simulation, NKM, 300 periods, 3 shocks: OccBin 64 us per
period, LCP 7.5, regime 5.0 (before profiling 23.6) us.
What was slow: the regime iteration evaluated OccBin's bind and relax conditions (compiled functions held in an untyped field, called through dynamic dispatch) for every period of the horizon and check-ahead, both tests where one is needed. Fix: one test per
(period, constraint) (bind where the guess is slack, relax where it binds) and a function barrier. The flags, hence all results, are unchanged.

Tests (task 2): test/test_obc_formulation.jl (new, registered; about 1.5 min), test/test_obc_estimation.jl (mkest asks for the LCP explicitly on NKM/NKMS where a test is about the LCP solver: `LCPFilterSolver`, its statistics, selection, 2.8 s chains), test/test_obc_news.jl (NKM_0_std_shocks:
LCP pinned for the forced-integer-programme variant, which is slow in the regime formulation; default run asserted regime = OccBin), test/test_obc_horizon.jl (NKM tests pin the LCP; new testset for the regime behaviour at the extreme vector).

## Task 3: the split cubature failure rule and the regime formulation at order 2 and with cubature

Specification: pydyn (branch `obc`, 9164d34) `docs/OBC_CUBATURE_FAILURES.md`, `docs/OBC_REGIME_HO.md`, `pydyn/obc_ho.py` (`cubature_limits`, the failure classes, warning and error texts), `pydyn/obc_regime_ho.py`
(`HigherOrderRegime`), `pydyn/obc.py` (`RegimeOBC._search`, `lcp_from`, `_solve_lcp_core`), `tests/test_obc_regime_ho.py`. User guide of the failure rule: `docs/OBC_CUBATURE_FAILURES.md` (copied and adapted;
every measured number on that page was measured in the Python port, the cross-port runs below reproduce the counts by class on the JDyn side).

### Part A: the rule (src/obc_cubature.jl, src/obc_ho.jl)
Per period with `nrel` relevant points: `n_a` (class a: proven no solution by an infeasible linear programme or by an integer programme that finishes infeasible at every horizon, see "Deviations"),
`n_b` (horizon too short), `n_c` (undecided). `a_lim = obc_cubature_failure_tolerance nrel`, `u = max(obc_cubature_undecided_tolerance nrel, obc_cubature_undecided_min_points)` if the undecided tolerance is positive
(else 0), `total_lim = max(a_lim, u)`; the period is acceptable iff `n_a <= a_lim` and `n_a + n_b + n_c <= total_lim` (`cubature_limits`). Defaults: failure tolerance 0, undecided tolerance 0.005, floor 3 points, MILP
time limit 0.1 s per point (was 1 s). Dropped points leave the sample: `(sum over solved points) / (P - F)`. The search stops as soon as the outcome is decided; `CubatureFailure.lower_bound` says whether the counts are
complete (nothing left to examine) or lower bounds. One warning per simulation (`cubature_warning`: totals by class, largest share in one period, tolerance and floor, advice per class, pointer to the user page); the error text
(`_cub_failure`) carries the same advice and the pointer. Per period `relevant`, `dropped`, `dropped_a/b/c` (also in `result.news.info[t]`), totals in `stats` (`:relevant_points`, `:dropped_points`, `:dropped_periods`,
`:failed_a/b/c`). Undecided tolerance 0 is the previous strict rule exactly (`a_lim = total_lim = failure_tolerance nrel`): the existing strict tests pin it. Options (`obc_cubature_undecided_tolerance`,
`obc_cubature_undecided_min_points`, next to `obc_cubature_failure_tolerance`, `obc_cubature_milp_time_limit`) go through the `simulate` keywords, `occbin_solver!`/`occbin=Dict`, mod-file lines
(`options_.occbin.<name>`; `_obc_flat_options`), `obc_ho` / `obc_ho_regime` keywords (without the `obc_` prefix); invalid values are `ArgumentError`s.

### Part B: `ObcHORegime` (src/obc_regime_ho.jl, `obc_ho_regime`, `obc_hor_simulate`)
New design with no external reference for the classes that are not exact complementary pairs (as pydyn's): the structure of `obc_ho` with the search of `RegimeOBC`. Per period the inputs of the search (alternative residuals `a`
of every switched equation over T periods, condition-variable path `Ycv` over N periods) are affine in `z = (y1 + y2, kron(x1, x1), o_pre)`, precomputed per parameter set by the adjoint recursion for any list of functionals
(`_hor_affine_maps`, generalising `_ho_build_q_map!`); the response to the wedges stays first order (`R`, `Wcv`, `V0` of `RegimeOBC`). `RegimeOBC`'s step was split (`_regime_search` on given inputs with `lcp_fn` / `milp_fn`
closures; `_lcp_from`, `_solve_lcp_core`, `_regime_milp_core` on given inputs and time limit), the order-1 path calls the same functions with the same arithmetic (all OccBin/OBC tests unchanged). Cubature: root `R` on the
gap-like functional of each constraint (`s_g` times the alternative residual of a complementary pair, so an exact model has the LCP's root to 1e-13; else the sign-normalised alternative residual of the primary/tied equation), the other
acceptance quantities perturbed by `Ro xi` with `Ro = Cov(other, gap) pinv(R')`; a point is relevant when its reference-regime path fails OccBin's bind test (iteration 0 of the search); relevant points go through a batched
guess-and-verify grouped by regime guess (one LU per distinct guess, many right-hand sides); points it does not settle go one by one through the complete search (tied LCP with LP proof, big-M integer programme, per-point time limit
`obc_cubature_milp_time_limit`); classes: horizon too short = b, no solution with an LP certificate = a, everything else = c (an infeasible integer programme is not a proof). Regions 1 and k as in `obc_ho`.
Routing (`simulate`, `_resolve_formulation`): `auto` = regime for approximate-class and non-complementarity constraints at order 2 / cubature, LCP for exact pairs (unchanged, bit for bit); `regime` forces it; `lcp` on a model
that is not one exact pair per constraint is an `ArgumentError` listing the classes. The one-time `info` note and `news.note` are as at order 1.

### Refused, and why
`obc_formulation = hybrid` (not implemented, as at order 1); `lcp` on a non-complementary-pair model (the LCP theory does not apply: error names the constraint classes); `obc_selection != occbin`, `obc_raise = false`, `obc_fast_path = false`,
`obc_solver_options` at order 2 / cubature (as before: the loop does not support them, refused not ignored); order 3; invalid values of the four cubature options; an equation whose version depends on two constraints jointly
(`RegimeOBC`'s `ModelError`, as at order 1). `obc_m_diagnostic` is accepted and has no effect with the regime formulation (there is no single `M`; pydyn also skips it).

### Deviations from pydyn
1. The proof flag of class (a) travels as `ObcError.detail === :proof` (and `info.proof` of a failed search) instead of an attribute of the exception.
2. The weights of the quadratic part of the affine maps use all `ns^2` columns (kron) instead of the folded upper triangle: the same numbers, more columns.
3. Wedges of a guess come from `lu(...; check = false)` plus a finiteness test (JDyn's `_regime_wedges`, the same as at order 1), not pydyn's pivot-ratio test `_solve_checked`.
4. The condition tests are evaluated point by point (JDyn's compiled conditions, bind only where the guess is slack, relax only where it binds: the same flags as evaluating both), not vectorised over points: the regime
   cubature of NKM costs 1.3 s for 60 periods at level 9 in JDyn and 1.0 s in pydyn (same load).
5. The LCP class keeps pydyn's classification: class (a) is the LP proof OR an integer programme that finishes infeasible at every horizon and on the head rows (pydyn `HigherOrderNews._classify`); only the regime
   formulation restricts (a) to LP certificates. If class (a) should be LP-only for the LCP class too, the last line of `_cub_classify` returns `:c` instead of `:a`.
6. `milp_time_limit` of the one search of a period without cubature: JDyn's `REGIME_MILP_TIME_LIMIT` (30 s, as pydyn's `RegimeOBC.milp_time_limit`).

### Results (Task 3)
Tests (one file at a time, load 0.2-1.0): `test_obc_ho.jl` all testsets pass (incl. split failure rule 29/29, route test 9/9); `test_obc_formulation.jl` all pass (HO routing, mode search and chains); `test_obc_regime_ho.jl` 2497/2497.
Cross-port (pydyn run directly, same root and points injected; `bench/obc_cross_regime_ho.jl` + `bench/obc_cross_regime_ho_pydyn.py`, table in `bench/results/obc_cross_regime_ho.md`), max abs path difference, relevant counts and
dropped-by-class counts identical in every case: nkm o2 2.5e-14; zlb2m o2 2.4e-17; nkm o2 cubature 9 7.7e-13 (dropped a/b/c 0/0/6); zlb2m o2 cubature 9 5.2e-17 (0/0/3); nk o2 cubature 9 5.6e-16; nkm LCP cubature 9 6.7e-13;
zlb2 LCP cubature 7 3.1e-15 (0/28/0).
Cost (ms per period, min of 2, load 0.45-1.07, `bench/results/obc_cost_regime_ho.md`; cubature cells with undecided tolerance 0.02): nkm regime 0.017 (o2) / 11.6 (c9) / 27.0 (c11), lcp 0.004 / 0.14 / 0.68; zlb2m regime 0.010 / 46.1 / 166.3,
lcp 0.009 / 1.78 / 6.98; bf regime 0.006 / 252.6 / 1142.7, lcp refused. The regime cubature is 26-80x the LCP's: the profile (`bench/obc_profile_regime_ho.jl`) shows the time is in the time-limited integer programmes of the
undecided points (0.1 s each), not in the batched part. bf and zlb2m periods need an undecided tolerance of about 0.02 (default 0.005 raises in 6 of 1023 points-periods = 0.59% at level 9).
Exact class unchanged: SHA1 of order-1 news paths identical (nk, zlb, zlb2, borrcon) between 753d210 and now; order 2 and cubature cells identical except `nk order2` and `borrcon order2_cub5_regions1`, which are the
cells whose hash flips between two values from run to run in BOTH trees (k_order build nondeterminism, ~1e-20 in ghxx as pydyn notes; old run 1 = new run 2 and old run 2 = new run 1). The magnitude was not measured
separately, so "bit for bit" is claimed for order 1 and the other cells only (`bench/obc_exact_bits.jl`).

### Not done / not verified
No external reference for the non-LCP classes (approximate, multi_equation, inconsistent) at order 2 and with cubature: only the exact LCP class has one (Holden-type formulation); the regime results there are checked against
the Python port and internal consistency, not against an independent solver. The numbers on the user page are measured in the Python port. Class (a) in the LCP class follows pydyn (open point 5 above). Order 3 refused.
`_obc_flat_options` docstring and `CubatureFailure.lower_bound` docstring not updated. `bench/earlier_scripts/` has hard-coded /tmp paths.


## Task 4 (1-2 Dec 2026): split failure rule and integer-search default (port of pydyn docs/OBC_REGIME_HO.md sections 9 and 10, pydyn `obc` at 6c285af)

**Merge of `main`** (d4c18e4): conflicts only in `Project.toml` (kept `HiGHS_jll` from this branch and `Artifacts`, `TOML` from main, deps and compat) and `test/runtests.jl` (main's list plus this branch's eight OBC files). Every OccBin/OBC test file passed after the merge
(`test_occbin`, `_options`, `_estimation`, `_memo`, `test_obc`, `_news`, `_estimation`, `_horizon`, `_formulation`, `_ho`, `_regime_ho`; 2497 checks in the last).

**What was ported.**
- `src/obc_cubature.jl`: `resolve_period_tolerance`, `_cub_rule_options` (validation of all five options), `cubature_limits` (the PER-PERIOD rule; the caller passes the resolved per-period tolerance), `cubature_run_limit`, `_cub_run_check` / `_cub_run_failure`
  (whole-run rule), `_cub_results` (the named tuple incl. `run_relevant`, `run_dropped_bc`, `run_share`), `_cub_warn_drops` / `cubature_warning` (one warning: whole-run share against its limit, largest per-period share against its limit and floor, by class, pointer to the user page),
  `CubatureFailure` is now mutable with `scope` (`:period` or `:run`) and `partial` (the results of the completed periods; for `:run` including the breaching period), compact `show`.
- `src/obc_ho.jl` (LCP formulation), `src/obc_regime_ho.jl` (regime formulation): the options, the per-period limits (`undecided_period_tolerance`), the whole-run check after each period (tested once cumulative relevant points reach `undecided_run_start`, and after the last period),
  partial results attached in both scopes, `obc_cubature_milp_time_limit` default `nothing` = 0.1 s (LCP) or 0 (regime: the existing `milp = time_limit > 0` switch of `_hor_search` already skipped the integer search; points the active-set search and the LP checks leave open are class (c)).
- Routes: `simulate(...; obc_cubature_undecided_period_tolerance, obc_cubature_undecided_run_start, ...)` (`src/occbin.jl`), `occbin=Dict`, workspace and native mod lines `options_.occbin.obc_* = ...` through `_obc_flat_options` (`src/obc_filter.jl`; the two options whose default is `nothing` accept `none`/`default`). `set_obc!` is the estimation route and does not carry cubature options (unchanged).
- Tests: `test/test_obc_cubature_rule.jl` (mirrors pydyn's `tests/test_obc_cubature_rule.py` on `zlb2` at level 7 for both formulations, plus the options routes and the time-limit test with a faked feasible LP); `test_obc_ho.jl`, `test_obc_regime_ho.jl` adjusted only for the defaults (floor 1000 instead of 63 for the whole-run floor; milp default 0; per-period 2%; wording of advice).

**Deviations from pydyn.** (1) `partial` is attached to `CubatureFailure` errors only (JDyn's `ObcError` has no `partial` field and `src/obc.jl` is shared); other `ObcError`s do not carry it. (2) A per-period tolerance is validated in `[0, 1)` also when the whole-run limit is 0 (pydyn validates only after resolution, so it accepts any value then). (3) Results are named tuples, not dicts; `stats` are those of JDyn (`:failed_a/b/c`, `:dropped_points`, ...). (4) No `hybrid` formulation (as before).

**Cross-port check** (`bench/obc_cross_regime_ho.jl` + `bench/obc_cross_regime_ho_pydyn.py`, results `bench/results/obc_cross_regime_ho.md`): JDyn's root and points injected into pydyn, same shocks. NKM and `zlb2m_1e_2` at level 9 and 11: paths equal to 9e-13 (NKM; 5e-17 for `zlb2m_1e_2`), relevant points, running totals and
counts by class identical (e.g. NKM level 11: 0/0/15, `zlb2m_1e_2` level 11: 0/0/46). Decisions identical in every case, including raises: whole-run limit (NKM level 11, limit 0.03%, start 3,000: raised at period 34; `zlb2m_1e_2`: period 6; `zlb2` LCP: period 60 at the end of the run and period 5),
strict (NKM: period error at 5), per-period (NKM: period error at 33), and `bf` at the defaults (level 9: period error at period 58; level 11: period 74), same period, scope, counts and number of completed periods in `partial`. `bf` with whole-run limit 1% completes (87 dropped points in both).

**Cost** (`bench/obc_cost_regime_ho.jl`, ms per period at level 11, order 2, minimum of 2 runs of a 40-period simulation (bf: 20), 2-core machine otherwise idle, load average at the start of each cell 0.1 to 1.0; no run raises: whole-run limit 0.5):
| model | regime before (0.1 s integer search) | regime after (skipped) | LCP (0.1 s) | pydyn after (Python, measured by the pydyn session) |
|---|---|---|---|---|
| NKM | 35.0 | 10.4 | 1.1 | 20.5 |
| `zlb2m_1e_2` | 161 | 33.0 | 8.8 | 40-44 |
| `bf` | 906 | 55.0 | refused | 94 |
The dropped points before and after: NKM 8 and 8, `zlb2m_1e_2` 46 and 46, `bf` 168 and 169 (one point solved by the integer search, as in pydyn).
