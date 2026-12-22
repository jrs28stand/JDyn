# Port of pydyn wip/obc2 (db698a9) to JDyn: checklist and state

## Part A (DynareOBC features)
- [x] 1 `obc_linearisation` (src/obc_rss.jl; test_obc_accuracy.jl)
- [x] 2 `obc_order = 3`, `obc_pruning` (src/obc_ho3.jl; test_obc_accuracy.jl)
- [x] 3 `obc_irf`, `obc_moments`
- [x] 4 `obc_milp_time_limit` (every integer programme of a simulation; "cut short" message)
- [x] 5 two-constraint order-2 gap constant: JDyn was right (test added, fast map vs direct recursion 1.7e-18)
- [ ] 6 long-run "horizon too short" message

## Part B (nonlinear filters)
- [ ] missing data, corrected nlkf / gf / gmf

## State / next step

Items 1-5 done and pushed; item 3 (src/obc_irf.jl, test/test_obc_irf.jl: 237 tests, DynareOBC to 5e-15 or better) in a clean run.
Next: item 6, estimation refusal of a native obc_linearisation, pydyn cross-check and timings, docs, then Part B.
