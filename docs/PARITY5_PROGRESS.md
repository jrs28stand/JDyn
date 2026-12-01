# Parity5 progress (branch parity5, from main f6589f5; spec pydyn cbaaf42)

Workflow: JDYN_PRECOMPILE_WORKLOAD=none and a Revise session (a FIFO-fed server: /home/claude/p5/server.jl, `run.sh file.jl`);
Revise applied src edits without restarts (worked).
Baseline full suite: run in a pristine worktree /home/claude/work/jdyn-p5base (f6589f5), log /home/claude/p5/baseline.log.
Item 4 (scope file) was dropped by the coordinator: do not edit test/acceptance/accept_scope_jdyn.json.

## Item 1: estimation options (done, validated against Octave numbers from pydyn's tests; test/test_parity5.jl)
- conditional_likelihood: new (`_conditional_likelihood`, dsge_conditional_likelihood_1.m); Laplace 1172.75469599273 (Octave) matched.
- fast_kalman_filter: was accepted and ignored; now `kalman_filter_fast` (Chandrasekhar); Laplace 909.219367821956 (Octave) matched,
  the standard filter 909.219367804493. Conflicts (kalman_algo, heteroskedastic_filter) raise as Dynare. Diffuse periods -> info 55.
- selected_variables_only, restrict_var_list/restrict_columns, fuu, data() default start date, order-2 particle estimation
  under dynare() (needs random=:octave to compare; 497.833067201875 matched to 7e-10): already equal to pydyn.
