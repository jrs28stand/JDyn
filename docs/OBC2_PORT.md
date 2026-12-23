# Port of pydyn wip/obc2 (db698a9) to JDyn: checklist and state

## Part A (DynareOBC features)
- [x] 1 `obc_linearisation` (src/obc_rss.jl; test_obc_accuracy.jl)
- [x] 2 `obc_order = 3`, `obc_pruning` (src/obc_ho3.jl; test_obc_accuracy.jl)
- [x] 3 `obc_irf`, `obc_moments`
- [x] 4 `obc_milp_time_limit` (every integer programme of a simulation; "cut short" message)
- [x] 5 two-constraint order-2 gap constant: JDyn was right (test added, fast map vs direct recursion 1.7e-18)
- [x] 6 long-run "horizon too short" message

## Part B (nonlinear filters)

## Part A checks (measured)
- DynareOBC references: test_obc_accuracy.jl, test_obc_irf.jl (6e-16 or smaller except documented rules).
- nks cubature 7.7e-6 / 6.2e-6 (orders 2 / 3) is the relevance rule alone: with DynareOBC's rule patched in (scratch), 3.3e-16 / 2.2e-16.
- pydyn on NKM (occest_nkm.mod, 300 periods): paths 4e-14, binding periods identical, moments 1e-12 or smaller; IRFs 3e-13.
  Cubature differs (2.7e-3 at level 7): Sobol generator and eigenvector signs; with pydyn's root and points 3e-14.

## Part B: nonlinear filter corrections and missing data (done)

- [x] Linear-model test on JDyn before the port: nlkf -997, gmf -375, gf -361 (default then: no weight floor) / -253 (replicated), apf -2.5 / -2.2
- [x] Corrected apf, cpf, gf, gmf, nlkf by default (src/nonlinear_filters_corrected.jl); Dynare's under replicate_dynare_bugs
- [x] Missing data in all six; singular initial covariance; finite check of initialization=2; 11 new registry ids, README
- [x] Exact Kalman (1.2e-12), independent particle filter, pydyn draw for draw (5e-12), bit-identity under replication (39 configurations)
- [x] docs/NONLINEAR_FILTERS.md; ensemble Kalman filter ported later (2026-12-23, see below)

## State / next step

**Filters (2026-12-23): ported.** `obc_filter = particle` (obc_pf.jl) and `enkf` (obc_enkf.jl), `filter_algorithm = enkf`,
estimation wiring in obc_sim_estimation.jl; tests test_obc_pf.jl and test_obc_enkf.jl (references: test/obc/filters/make_refs.py);
user pages OBC_PARTICLE.md and OBC_ENKF.md. Not ported: pydyn's reference particle filter (enkf.particle_filter).
Possible next step: reuse the working matrices of the particle filter (about 1 GB allocated per likelihood).

Parts A and B done. Final clean run (no Revise) at 1fd3d7a: 23 test files (nonlinear, r3, ports6, mech3, parity5, dynare_bugs,
moments*, obc*, occbin*) all passed, exit 0. origin/main was merged up to 64feade. Full suite not run.
