# Round r3b progress

Branch r3b from origin/main 22df50a. Tests: test/test_r3b.jl (registered in test/runtests.jl).

## Item 1: particle/first_spec_MCMC (PosteriorIRF and posterior moments at order 2)
- posterior.jl: posterior_irf at order 2 (generalised IRF per posterior draw, `replic`=50, `drop`=100, global-stream draws in Dynare's order, relative normalisation, oo_.PosteriorIRF fields); order 3 is refused.
- posterior_moments.jl / posterior_stage.jl: compute_moments_varendo at order 2 with pruning (covariance, correlation; decompositions skipped with Dynare's message), skip messages without pruning.
- First-divergence traces (Octave shadow of non_linear_dsge_likelihood.m vs a JDyn call log), each fixed:
  1. 5000 vs 500 particles: options_.particle.number_of_particles / pruning set before `estimation` were dropped.
  2. The initial-state simulation (init=2) draws from the chain's global generator, not a fresh one (NL_ACTIVE_STREAM).
  3. Starting-point evaluations of several chains share the global stream.
  4. posterior_mode is kept from the initial values when mode_compute=0 and MCMC runs.
  5. Call 52 (ies = -1.0301078...): rcond(Z22) = 9.25e-10 < 1e-9, so dyn_first_order_solver.m gives info 5, but options_.k_order_solver stays true from stoch_simul(order=3) and the likelihood then solves with Kord, which has no rank check. JDyn now reads the persistent k_order_solver.
- Acceptance: before refused; after match (within tolerance class). Regression ids particle/first_spec and estimation/slice/fs2000_estimate_initial_states still match.
- Suspected Dynare inconsistency (no id registered): with relative_irf at order > 1, irf.m builds the shock as SS(:,i)./SS(i,i)/100 and does not multiply by 100 afterwards.

## Item 2: slice-init-state-missing-ys0 registered (slice_sampler.m l.245/256 call set_init_state without ys0; replicated as "structure has no member 'nvx'").
## Item 3: numgrad5-unrestored-x, lik-init-5-pstar-nunit registered (gmhmaxlik-restarts-from-initial-point registered, then withdrawn on 16 Dec: not a bug, as pydyn), tests in both modes.
## Item 4: oo_.dr.inv_order_var is a row; M_.H and M_.Correlation_matrix_ME are 1x1 without measurement errors; options_.linear exported. Acceptance ids decision_rules/k_order/fs2000k3_m and AIM/ls2003_2L0L match.
