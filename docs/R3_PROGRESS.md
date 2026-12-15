# Round r3: particle filters

Branch r3 (from origin/main 073d4be, merged with origin/r2 for the MEX bridge). Acceptance: single ids, runner defaults, `--jobs 1`,
compared with the 6592 sweep. Octave 8.4 references.

| id | 6592 sweep | r3 |
|---|---|---|
| particle/local_state_space_iteration_k_test | refused | match |
| particle/local_state_space_iteration_3_test | refused | match |
| particle/first_spec | refused | match |
| particle/dsge_base_gmf | refused | match (451 s) |
| particle/first_spec_MCMC | refused | refused (see below) |
| particle/dsge_base_Liu_West | excluded by decision | still refused |

## What was done
- `local_state_space_iteration_2/_3/_k` and `folded_to_unfolded_dr` callable from .mod MATLAB lines (`nonlinear_mex_functions.jl`);
  the Fortran ones run through `libjdyn_mex.so` (r2). The `M_` snapshot now carries nstatic, npred, nboth, nfwrd, nspred, nsfwrd.
- Order 3 nonlinear filters (unpruned, `local_state_space_iteration_3`); pruned order 3 refuses.
- `nonlinear_filter_initialization=2` (5000-period simulation, covariance of periods 2001:5000, from the global stream as Dynare).
- `options_.particle` and `options_.threads` visible to MATLAB lines after an estimation statement.
- `mode_compute=0` with a nonlinear filter does not return early (as `dynare_estimation_1.m`): posterior fields filled, MCMC from the
  initial values with the identity jumping covariance. `cova_compute` != 0 there (numerical Hessian) refuses.
- gmf (`gaussian_mixture_filter.m`), cubature and unscented proposals. It draws from the run's global stream (no reseed).
  `distribution_approximation=montecarlo` refuses.
- Octave-exact arithmetic for the filters (loop port of `ss2Iteration`, `omtimes`, `oinv`, `ochol`, dgeqrf-based `qr2`).
  `oinv` of a lower triangular matrix now uses dtrtri (Octave's tinverse); before it took the LU route (1-ulp differences). This
  affects every caller of `oinv` in Octave mode.

## gmf: first-divergence trace
Octave shadow run of `gaussian_mixture_filter.m` against JDyn from identical inputs: first divergence at period 1 (SQPOST, through
cancellation in `PSV - K*POV*K'`); causes were the product order of lssi_2, BLAS products, inv/det, chol, qr2 and the lower-triangular
inverse. After the fixes, replaying the three dsge_base_gmf statements from Octave's exact reduced form gives bit-identical LIK
(1286.5872810901374, 1327.5606539777039, 1410.5826691400712).
End to end the LIK differs from Octave by about 5e-11 relative: JDyn solves order 2 with its k_order machinery, Dynare with its MATLAB
second-order solver (ghx differs by 2.7e-12, ghs2 by 4e-12); this is upstream of the filter and pre-existing.

## Open
- first_spec init=2 StateVectorVariance differs from Octave by about 1e-13 relative (LIK differs by 1 ulp); not traced to a call:
  not accepted as noise. Candidate: JDyn's generic order-2 `simulate` versus Octave's A_times_B_kronecker_C order.
- first_spec_MCMC: Octave runs `PosteriorIRF` (generalised IRFs at order 2, random draws) and `compute_moments_varendo` at order 2
  (625 s there). Not ported; refuses with the bayesian_irf message. Everything before it (init=2, MCMC) runs.
- Refused: gmf with distribution_approximation=montecarlo, pruned filters at order 3, order > 3, Liu_West.
- Tests: `test/test_r3.jl`. `test_nonlinear_estimation.jl` refusal list updated (order 3, gmf and init=2 no longer refused).
