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
