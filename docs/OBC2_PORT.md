# Port of pydyn wip/obc2 (db698a9) to JDyn: checklist and state

## Part A (DynareOBC features)
- [ ] 1 `obc_linearisation`
- [ ] 2 `obc_order = 3`, `obc_pruning`
- [ ] 3 `obc_irf`, `obc_moments`
- [x] 4 `obc_milp_time_limit` (every integer programme of a simulation; "cut short" message)
- [x] 5 two-constraint order-2 gap constant: JDyn was right (test added, fast map vs direct recursion 1.7e-18)
- [ ] 6 long-run "horizon too short" message

## Part B (nonlinear filters)
- [ ] missing data, corrected nlkf / gf / gmf

## State / next step
Items 4 and 5 done. Next: 1 and 2.
