# JDyn round r5 (refusals), started 15 Dec 2026

Branch `r5` from origin/main 2fdc4f4. Runner dir /tmp/jr-r5, acceptance out dir /home/claude/accept_r5 (ACCEPT_TAG=r5).
Rules: /home/claude/work/tools/docs/round4-common-rules.md. No Julia process before 07:30 (main's suite runs).

## 1. shock_paths in perfect foresight
Status: code written (src/shock_paths.jl, hooks in src/perfect_foresight.jl), not yet run.
- controlled paths (`exogenize`/`endogenize` in the block): the JSON statement has `controlled_paths` and `learnt_in`; they become
  `ws.cpaths` entries exactly as perfect_foresight_controlled_paths (Dynare stores them in M_.perfect_foresight_controlled_paths with the
  block's learnt_in; the generated shock_paths_1.m of such a block is empty).
- expression blocks (var/periods/values): JSON is defective; second preprocessor run (scratch folder), `M_.shock_paths` entries of driver.m and
  `shock_paths_<n>.m`, evaluated by JDyn's MATLAB interpreter in the loop of perfect_foresight_with_expectation_errors_setup.m.
- plain perfect_foresight_setup + expression blocks (make_ex_.m): refused (not ported); databases (extract_from_database): refused.

## 2. cycle / logarithmic reduction
Status: code written (src/reduction.jl; first_order(...; reduction=), results.jl `_reduction_spec`, option policy), not yet run.

## 3. discretionary_policy warm start (added by main, 07:11)
Waiting for origin/main to move past 2fdc4f4 (dp_Hold cache), then merge.

## Merge of origin/main 3e0195c and final single-id checks (15 Dec, 08:30)
- Merged origin/main (3e0195c, discretion + blocks) into r5; conflicts only in optimal_policy.jl (kept `store_hold && (m.cache[:dp_Hold] = H)` and the dp_iterations record) and perturbation.jl (first_order takes both `reduction` and `store_hold`; discretionary line kept). runtests.jl list kept every file.
- Runner: test_r5.jl 50/50 + 16/16 + 8/8, test_discretion.jl 3/3 + 4/4, test_optimal_policy.jl all pass.
- Single-id acceptance after merge (accept_r5 vs accept_ref): discretionary_policy: 5 match (Gali_2015_chapter_3, _nonlinear, Gali_discretion, NK_discretion_forward, dennis_1), the 2 estimation/MoM ids stay refused. Earlier: walsh, ramst_shock_paths_controlled, ramst_shock_paths_pfwee match (bit-identical).

## Follow-up (15 Dec): the reductions in every statement that solves (Jacob's methods rule)
Rule: where Dynare picks a method, run it exactly, run an approved equivalent with a warning, or refuse; no silent substitution.
- Dispatch followed: dyn_first_order_solver.m reads options_.dr_cycle_reduction / dr_logarithmic_reduction whoever calls resol (stoch_simul, estimation including
  smoother/forecast inside it, osr, ramsey_policy = stoch_simul, calib_smoother). `first_order(...; reduction=:ambient)` (default) now takes the spec from the options table
  that `_with_options` installs for the running statement (`_ambient_reduction` in perturbation.jl); `check` passes `reduction=nothing` (resol(1): task 1 is QZ); the
  perfect-foresight and occbin reference solves pass `nothing` as well (they never go through this branch in Dynare).
- discretionary_policy: Dynare's discretionary_policy_1.m has its own solver and never reads these options, so nothing to port (and no substitution): the option is accepted.
- Info codes: BlanchardKahnError got a `code` field (401-403 cycle, 411-413 logarithmic) and the penalty is the mex's info(2). estimation (dsge_likelihood.m: penalty info(2)
  for these codes) uses `e.code`; osr (`_resol_dr`; osr/objective.m does NOT list 401-413, so the loss is 1e8 with penalty 0.1 and info(1) kept) likewise. The non-invertible
  current-variable matrix is the error() of dyn_first_order_solver.m: ModelError, not a return code.
- Refused (never QZ): any solving statement at order >= 2 while a reduction is set except stoch_simul (estimation/osr/_resol_dr: ModelError); forecast, conditional_forecast,
  identification, extended_path, occbin_solver, shock_decomposition, smoother2histval while a reduction flag is set (their JDyn paths are not wired to the reductions; `persisted_reduction_refusal`).
- Octave evidence (Dynare 7.2 / Octave 8.4, /tmp/r5oct3): estimation(mode_compute=0) after stoch_simul(dr=cycle_reduction, tol=200): oo_.dr.ghx equal to Octave's coarse
  iterate (QZ would differ in the second digit), no eigval/sdim in oo_.dr; osr after dr=cycle_reduction, tol=1: objective 0.0014224400193186273 (JDyn ...627), rho -0.06423409138618381
  (JDyn -0.0642340913326: the optimiser's own 5e-11 noise, QZ baseline osr has the same: Octave -0.0446339111853, JDyn -0.0446339111605, objective identical).
- Tests: test/test_r5.jl testsets "estimation, osr and ramsey_policy solve with the reductions" (fixtures test/ref_r5/rbc_est_cr.mod, rbc_osr_cr.mod, rbc_est_data.m).
- Acceptance ids that set dr=: only decision_rules/first_order/walsh (the other dr= lines in the Dynare tests are comments; decision_rules/first_order/fs2000_cr is not in the manifest).
- Acceptance after the follow-up (single ids, accept_r5 vs accept_ref): walsh match (bit-identical), optimal_policy/OSR/osr_example match, optimal_policy/Ramsey/ramsey_ex match (identical),
  kalman/likelihood_from_dynare/fs2000_uncorr_ME match (regression check of the estimation path). Before (6592 sweep): walsh refused; the other three match.
- Tests after the change: test_r5.jl 52 + 11 + 16 + 8, test_discretion.jl 3 + 4, test_optimal_policy.jl all pass.
