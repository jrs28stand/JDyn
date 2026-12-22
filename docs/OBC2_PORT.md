# Port of pydyn wip/obc2 (db698a9) to JDyn: checklist and state

## Part A (DynareOBC features)
- [x] 1 `obc_linearisation` (src/obc_rss.jl; test_obc_accuracy.jl)
- [x] 2 `obc_order = 3`, `obc_pruning` (src/obc_ho3.jl; test_obc_accuracy.jl)
- [ ] 3 `obc_irf`, `obc_moments`
- [x] 4 `obc_milp_time_limit` (every integer programme of a simulation; "cut short" message)
- [x] 5 two-constraint order-2 gap constant: JDyn was right (test added, fast map vs direct recursion 1.7e-18)
- [ ] 6 long-run "horizon too short" message

## Part B (nonlinear filters)
- [ ] missing data, corrected nlkf / gf / gmf

## State / next step
Items 1, 2, 4, 5 done. Next: 3 (IRFs, moments), 6, docs, pydyn cross-check, timings.
