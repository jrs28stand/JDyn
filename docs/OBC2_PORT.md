# Port of pydyn wip/obc2 (db698a9) to JDyn: checklist and state

## Part A (DynareOBC features)
- [x] 1 `obc_linearisation` (src/obc_rss.jl; test_obc_accuracy.jl)
- [x] 2 `obc_order = 3`, `obc_pruning` (src/obc_ho3.jl; test_obc_accuracy.jl)
- [x] 3 `obc_irf`, `obc_moments`
- [x] 4 `obc_milp_time_limit` (every integer programme of a simulation; "cut short" message)
- [x] 5 two-constraint order-2 gap constant: JDyn was right (test added, fast map vs direct recursion 1.7e-18)
- [x] 6 long-run "horizon too short" message

## Part B (nonlinear filters)
- [ ] missing data, corrected nlkf / gf / gmf

## Part A checks (measured)
- DynareOBC references: test_obc_accuracy.jl, test_obc_irf.jl (6e-16 or smaller except documented rules).
- nks cubature 7.7e-6 / 6.2e-6 (orders 2 / 3) is the relevance rule alone: with DynareOBC's rule patched in (scratch), 3.3e-16 / 2.2e-16.
- pydyn on NKM (occest_nkm.mod, 300 periods): paths 4e-14, binding periods identical, moments 1e-12 or smaller; IRFs 3e-13.
  Cubature differs (2.7e-3 at level 7): Sobol generator and eigenvector signs; with pydyn's root and points 3e-14.

## State / next step

Part A done (items 1-6, docs: OBC_DYNAREOBC_DIFFERENCES.md, OBC_DYNAREOBC_FEATURES.md). origin/main b1c4df9 is merged.
Fix made after a restart: `obc_irf.jl` had defined `simulated_moments(y; drop)`, which overwrote the method of the same
signature in `moments.jl` (package precompilation failed, Julia loaded the package without it); renamed
`obc_simulated_moments`. Now running: precompile check, then the final OBC/OccBin test run (log /tmp/partA.log, ~25 min).
Then commit, push, Part B.
