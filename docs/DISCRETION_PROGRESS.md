# Discretion round (15 Dec 2026): estimation under `discretionary_policy`

Branch `discretion` (from local main 2fdc4f4). Task: port Dynare 7.2's estimation with discretionary policy, as pydyn did.
Dev runner /tmp/jr-discr; acceptance tag `discr`, out dir /home/claude/accept_discr. Octave shadow runs: /tmp/discr_oct (full
dennis_1_estim.mod, 6229 calls of discretionary_policy_1) and /tmp/discr_oct_short (mh_replic = 200, 802 calls), each with a copy of
discretionary_policy_1.m logging `info | M_.params | H(:) | G(:)` per call (`DISCR_LOG.m`); JDyn writes the same format when
`JDYN_DP_LOG=<file>` is set. Comparator: /home/claude/work/discr-tools/cmp_calls.py (octave log, jdyn log).

## Plan / design (from pydyn's 9 Dec notes and Dynare's sources)
- compute_decision_rules.m calls discretionary_policy_1 (not resol) when options_.discretionary_policy: `first_order` dispatches to
  `discretionary_policy` for such models (src/perturbation.jl `_first_order_discretion`).
- Persistent Hold (m.cache[:dp_Hold]): moved only by solves Dynare makes. No solve cache under discretion (est.solve), the sites
  that only want a steady state pass `store_hold=false`, evaluate_planner_objective's own solve does not store.
- Posterior moments read the rules select_posterior_draws stored per draw (ws.state[:draw_rules]), in draw order; the posterior
  smoother and forecast solve twice per draw (`_presolve_draw`).

## Log
