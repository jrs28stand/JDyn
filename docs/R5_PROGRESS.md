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
