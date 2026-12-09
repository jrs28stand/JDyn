# PORTS6 progress (9-10 Dec)
Branch ports6 from 393110f. Dev runner /tmp/jr-ports6, acceptance out /home/claude/accept_ports6. Tests: test/test_ports6.jl.

## Item 1: mh-init-previous-mcmc-multichain-seeds -- DONE
Registered (dynare_bugs.jl, README regenerated). `_previous_mcmc_init` (mcmc_stage.jl) calls `dynare_bug(id, replicate)` when the (possibly
switched) Nblck > 1; replicate stops with Octave's message ("invalid dot name structure assignment because the structure array is empty ...").
Corrected: per-chain seeds (JDyn's history records already carry algo/global_stream for every chain). Test: two-chain AR(1) run of the
fs2000_init_from_previous pattern, both modes (6 passes).

## Item 2: pydyn bug ids -- DONE (9 registered, 3 not applicable, rest skipped as told)
Registry + README sections (regenerated), tests in test/test_ports6.jl (both modes each). Existing references that are Dynare's
output now set replicate_dynare_bugs (test_dsge_var.jl, test_nonlinear_estimation.jl, test_review2_findings.jl R01).
- cvd-me-nodecomposition: posterior_theoretical_moments (posterior_moments.jl): stops (EstimationError) after the draws under replicate when nodecomposition + conditional variance decomposition + measurement error.
- particle-resampling-threshold / particle-sis-generic-no-resampling / particle-stratified-resampling / particle-apf-student-weights (nonlinear_filters.jl): were reproduced unconditionally (NONLINEAR_FILTER_QUIRKS); now corrected by default, Dynare's with ParticleOptions.replicate_dynare_bugs (= the model's option). Replicated per-period likelihoods still equal the Octave references.
- check-calibrated-covariances-no-correlation (estimation.jl): Estimation now carries M_.Correlation_matrix (declared) and `calibrated_cov` (estim_params_.calibrated_covariances); set_all_parameters rebuilds Sigma_e from sd and the declared correlation matrix, then restores the calibrated covariances: kept with cx estimated (Dynare too), kept when only sd are estimated (corrected) or dropped (replicate). Before: JDyn used correlations derived from Sigma_e (neither).
- dsge-var-sample-size (dsge_var.jl `_dvar_T`): nobs (corrected) or nobs + dsge_varlag (replicate).
- posterior-measurement-error-cholesky (posterior_forecast.jl): U' (corrected) vs U (replicate), only for non-diagonal H.
- dynare-solve-block-columns (steady.jl `_dynare_solve`): block's own columns j2[s[i]:s[i+1]-1] (corrected; Newton polish skipped for a rectangular block) vs j2[r[i]:r[i+1]-1]; replicated k keeps its initval 40 on pydyn's ur_ss.mod as Dynare.
Not applicable in JDyn: cycle-reduction-check (JDyn always solves with QZ and warns that dr=cycle_reduction/logarithmic_reduction are ignored: no cycle_reduction port),
particle-iterate-law-of-motion and particle-auxiliary-pruning (order > 3 / order 3 particle filters are refused), dseries-plot-xticks (no dseries plot).
slice-init-state-missing-ys0: depends on estimate_initial_states_endogenous_prior (item 3).
Skipped on instruction: ad-*, csminwel-analytic-gradient (analytic agent).

## Item 3
- check(markowitz=...): DONE. `_promote!("check", ["markowitz"])` (option_policy.jl); check's resol steady state reads options_.markowitz through the same bytecode path. Test test_ports6.jl (steady state of check(solve_algo=5, markowitz=50) and default equal to Octave 8.4's evaluate_steady_state to 1e-11, the two differ). NB `check` does not store the steady state in oo_; only eigenvalues move (1e-15).
- DSGE-VAR posterior_mode fields (`_store_dsge_var!`, results_estimation.jl:688) and the posterior smoother keeping the classical oo_.Smoother fields (`store_smoother_statistics!`, `_struct_or_new`): already in the tree (fidelity5/ports5); NOT re-verified by acceptance this round (no worker run for them).
- NOT done: estimate_initial_states_endogenous_prior (pydyn: init_states.py, 404 lines + hooks in samplers/smoother/results; slice-init-state-missing-ys0 depends on it); discretionary_policy persistent Hold: JDyn has no estimation with discretionary_policy at all (dennis_1_estim is refused by accident, "log posterior not finite": estimation solves the first-order model, ignoring the planner), so Hold is moot until that is ported.

## Item 4 (single worker, tree = branch head at 13:15, acceptance 10 ids)
match: Solow_no_varexo, simul_ZLB_purely_forward, solve_algo_12_14/{purely_backward_12, purely_backward_reference, purely_forward_12, purely_forward_reference, simul_backward_12}, stochastic_purely_forward/{stochastic_purely_forward, _with_static}.
wrong: deterministic_simulations/pfwee_learnt_in_dseries (endo_simul 1.98e-5, pf class): not traced this round.
NOT done: AnSchorfheide_pruned_state_space pruned.indx/indy/A-D (JDyn's pruned_state_space_system returns only moments; A,B,C,D,c,d,Varinov are built inside `_pruned_order2` (moments.jl) but not returned, order 3 likewise; pydyn/pruned_ss.py is the model), Ramsey_Example_estimation (identification parameter_set=posterior_mode), the ports5 regression checks by acceptance, item 5 (TeX).
