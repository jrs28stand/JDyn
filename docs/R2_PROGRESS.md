# Round r2 (15 Dec 2026): perturbation above order 3, stochastic extended path

Branch r2 from origin/main bbfd4ce. Reference: Dynare 7.2 under Octave 8.4 (/home/claude/accept_ref).

## A. Perturbation above order 3

Refused before: `decision_rules/k_order/burnside_k_order` (order 7), `ep/burnside` (order 4), `optimal_policy/neo_growth_k_order`
(order 6), `optimal_policy/neo_growth_ramsey_k_order` (order 6): "stoch_simul(order=N) needs derivatives of order N".

What Dynare does (read from matlab/, mex/sources, preprocessor; pydyn's docs/HIGHER_ORDER.md has the full audit): the preprocessor writes
`dynamic_g1 ... dynamic_gk` for the highest order any statement asks for (the 7.2 preprocessor already writes Julia `SparseDynamicG4!`
... `G7!` and the index lists `dynamic_gk_sparse_indices`); `k_order_pert.m` runs the C++ k-order library (`g_0 ... g_k`);
`simult_.m` uses the Fortran MEX `k_order_simul` for order > 3 (pruned or not); `stoch_simul.m` computes theoretical moments at
orders 1 to 3 only (pruned at 2 and 3), simulated moments (`disp_moments`) whenever `periods > 0`, and `disp_dr` up to order 2;
`evaluate_planner_objective.m` at order > 2 uses the C++ `k_order_welfare` MEX and the Fortran `k_order_mean`.

Done in JDyn:
- `ModelFunctions.hi` holds the derivatives of order 4 and above (`SparseDynamicG<k>!`, `G<k>TT!`, index lists);
  `dynamic_sparse_derivs(m, k, ...)` serves any order; `max_deriv_order` counts them; `k_order` accepts any order (the C API already did).
- `src/mex.jl` + `deps/korder/build_mex.sh` + `jdyn_mex_capi.cc`: Dynare 7.2's Fortran MEX files (k_order_simul, k_order_mean,
  folded_to_unfolded_dr, local_state_space_iteration_k/_3) compiled unchanged (entry point renamed) into `libjdyn_mex.so`, with a
  small in-memory MEX API (derived from pydyn's mex_capi.cc); `mex_call(name, nlhs, args...)` from Julia. `simulate` above order 3
  calls `k_order_simul` (`_simulate_korder_mex`); orders <= 3 unchanged.
- `deps/korder/build.sh` now also builds Dynare's `k_order_welfare` classes and `jdyn_korder_welfare`; `k_order_welfare(m; ...)` in korder.jl;
  `objective_sparse_derivs` (optimal_policy.jl) compiles the planner objective's derivatives of any order from the JSON;
  `evaluate_planner_objective` above order 2 (`_welfare_k_order`: `k_order_welfare`, then `k_order_mean` for the simulated unconditional
  welfare over `ramsey.periods` after `ramsey.drop`, and the conditional welfare); `ramsey.periods` / `ramsey.drop` honoured;
  the MATLAB builtin `k_order_welfare(dr, M_, options_)`.
- stoch_simul at order > 3: simulated moments when `periods > 0`, none otherwise (as Dynare); the first simulated column is not trimmed
  for models without lags (k_order_simul returns iter+1 columns).
- After a command given `order=`, `options_.order` is known to the file's MATLAB lines again (`_sync_host_order!`).

Single-id acceptance (Octave random replay, dev-env flags, `--jobs 1`), all **match** (before: refused):

| Id | Verdict | Rows |
|---|---|---|
| decision_rules/k_order/burnside_k_order | match | 34 |
| optimal_policy/neo_growth_k_order | match | 26 |
| optimal_policy/neo_growth_ramsey_k_order | match | 29 |
| ep/burnside | match | 31 (also needs B) |

Unconditional welfare of neo_growth_ramsey_k_order: 128.06553392902606 (Octave 128.06553392902208, 4e-12).

## B. Stochastic extended path

Refused before: `ep/hybrid/rs`, `ep/integration/burnside`, `ep/zeroshocks/rs`, `ep/zeroshocks/rstrue`, plus the sparse-tree and hybrid
parts of `ep/burnside`.

Done in `src/extended_path.jl` (ports of Dynare 7.2's matlab/ep):
- `ep.stochastic.algo = 1`: `ep_problem_1.m` (sparse tree, `world_nbr = 1+(N-1)*order`, `block_nbr` as `get_block_world_nbr.m`),
  `_ep_problem1`; `_ep_solve_tree` dispatches on `algo`.
- Hybrid correction (`hybrid > 1`): `_ep_hybrid_correction` takes the decision rule of order `hybrid` at the steady state; order 2 gives
  `0.5*ghs2`, above 2 `g_0` (needs `options_.k_order_solver`, which the preprocessor sets for `hybrid > 2` and for `stoch_simul(order>=3)`
  and which then persists: JDyn now stores it in options_ too); added to the residuals at the last order of the tree (`i == order`, and
  for algo 1 `k > 1 || i == order`), in `ep_problem_0/1`'s equation order (`dynamic_mcp_equations_reordering`).
- Integration `stroud` (`Stroud-Cubature-3` / `-5`, `cubature_with_gaussian_weight`); with one shock Dynare's table has no node set:
  a 3-node Gauss-Hermite rule is used with a once-per-run warning.
- `options_.ep.*` follow every `extended_path` statement for the file's MATLAB checks (the files test `options_.ep.stochastic.hybrid_order`).

Single-id acceptance, all **match** (before: refused):

| Id | Verdict | Rows |
|---|---|---|
| ep/hybrid/rs | match | 7 |
| ep/integration/burnside | match | 6 |
| ep/zeroshocks/rs | match | 7 |
| ep/zeroshocks/rstrue | match | 7 |

(rs reads files written by rstrue: the harness runs them as one entry.) Octave's random stream is replayed, so the paths agree to rounding.
Because every file matched, no call-by-call trace was needed.

## Tests

`test/test_r2.jl` (15 tests, in runtests.jl): libraries, Stroud nodes, orders 6 and 7 (Dynare fixtures from `$JDYN_DYNARE_SRC/tests`, run
in temp copies), Ramsey welfare at order 6, `ep/burnside` and `ep/integration/burnside`. Also green: test_gaps_ep (one refusal now
a run), test_korder, test_option_policy, test_optimal_policy, test_moments_order2.

## Build notes for the merge

`libjdyn_korder.so` (deps/korder/build.sh) and the new `libjdyn_mex.so` (build_mex.sh, needs gfortran) are build products, not tracked;
rebuild them and refresh the prebuilt artifact.

## Follow-up (coordinator's answers)

- Bug ids: `korder-welfare-index-order` now means pydyn's bug (objective_m.cc asserts the mapped planner-objective derivative index is sorted;
  JDyn sorts it, `replicate_dynare_bugs=true` reproduces the abort; `k_order_welfare` calls it). The older JDyn entry (evaluate_planner_objective
  at order 2: Wyu built from kron(u,y), evaluated on kron(y,u)) is renamed `planner-objective-order2-wyu-kron` (registry, call site in
  optimal_policy.jl, test_dynare_bugs.jl, docs/BUGWARN_PROGRESS.md, README section regenerated with `dynare_bugs_markdown()`).
  **User-visible rename**: the warning `[korder-welfare-index-order]` / `_id = :dynare-bug-korder-welfare-index-order` of the order-2 welfare
  defect is now `planner-objective-order2-wyu-kron`; the old id is a different bug.
- Order 3: `simulate` follows simult_.m line 48 (`iorder > 3 || (iorder == 3 && ~options_.pruning)`): unpruned order 3 runs Dynare's
  `k_order_simul` when the rule carries the k-order solver's folded tensors (always the case for rules from `stoch_simul`/`k_order`); pruned
  order 3 and rules without those tensors keep JDyn's path. Measured on fs2000k3_m with Octave's own tensors (oo_.dr.g_0..g_3, exo_simul)
  against Octave's `oo_.endo_simul`: the MEX path is bit-exact for the first 7 periods and then differs in 376 of 15000 entries (max 8.9e-16);
  JDyn's formula: 417 entries, max 8.9e-16. Identical with -O2/-O3/-mfma builds of the MEX files, so the compile flags are not the cause; the
  residual is not explained (the reference's gfortran/libm is the candidate) and no tolerance was touched.
- Stroud-Cubature-5 with one shock: the code already followed setup_integration_nodes.m (same warning text, `gauss_hermite_weights_and_nodes(3)`,
  `nodes*Omega`, weights not renormalised); the comment now says so.
