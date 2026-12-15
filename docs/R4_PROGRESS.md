# R4 progress

Branch r4 from origin/main bbfd4ce.

## Acceptance (real single-id runner, `--jobs 1`, compared with accept_ref; before = the 6592 sweep)

| id | before | after | rows | largest inexact |
|---|---|---|---|---|
| kalman_filter_smoother/fs2000_smoother_redux | refused | match | 124 | 1.8e-14 (SmoothedVariables.k) |
| kalman_filter_smoother/trend_cycle_smoother_redux | refused | match | 51 | 1.8e-15 |
| estimation/heteroskedastic_shocks/fs2000_het | refused | match | 225 | 7.1e-15 |
| estimation/heteroskedastic_shocks/fs2000_het_corr | refused | match | 232 | 2.8e-14 |
| kalman_initial_state/fs2000_kalman_initial_2_lag | refused | match | 403 | 4.1e-10, kernel densities and posterior moments of the 2001 MH draws; mode, Variance and log density bit-identical; not traced draw by draw |
| occbin/filter/NKM_calib_smoother | refused | match | 246 | 2.4e-12 |
| occbin/filter/NKM_non_restrict_state_space | refused | match | 296 | 3.6e-13 |
| kalman/lyapunov/fs2000_lyap | refused | partial | 125 | the mode differs by 6e-8: JDyn makes one more call at the start point than Dynare (the extra `1` in the lyapunov iteration counts); r6 removes it, re-check after merging origin/main |
| optimizers/fs2000_1 | refused | match | 125 | 2.2e-13 (UpdatedVariables.k); both estimations (numerical, analytic) run; the numerical one is bit-identical iterate by iterate (below) |

Scope file test/acceptance/accept_scope_jdyn.json lists none of these ids: nothing to remove.

## Items 1-5

| Item | Status | First divergence found | Fix | Evidence |
|---|---|---|---|---|
| fs2000_smoother_redux, trend_cycle_smoother_redux | matches | n/a (ported from DsgeSmoother.m) | `_apply_redux!` in smoother.jl; options table | 124 / 51 rows match, worst 1.8e-14 |
| fs2000_het, fs2000_het_corr | matches | n/a | 3-D Qvec in the univariate smoother (Qvec(:,:,1) initial, t+1 prediction, t etahat); correlated-ME blkdiag per period; kalman_algo=4 expansion first then get_Qvec | 225 / 232 rows match |
| fs2000_kalman_initial_2_lag | matches | lagged var not mapped | filter_initial_state lag<0 maps to the auxiliary variable | 403 rows match |
| NKM_calib_smoother | matches | occbin_setup statements were merged globally (first calib_smoother ran IVF) | positional application of occbin_setup/occbin_solver; State_uncertainty / state_uncertainty0 from the OccBin backward pass | 246 rows; State_uncertainty vs Octave oo_PKF max abs diff 1.8e-15 |
| NKM_non_restrict_state_space | matches | n/a | likelihood.restrict_state_space=false: PKF on all endogenous variables | 296 rows match |
| fs2000_lyap (lyapunov_fp) | partial | one extra start-point evaluation (r6 removes it) | exact port of lyapunov_symm method 3 (persistent warm start, 2000/300 iterations, Schur fallback) | unit test bit-exact vs Octave for chained calls; Octave sequence [239,1,102,101,62,95,106,96,20,36,96,300] reproduced once the extra '1' is dropped |

## Item 6: mode_compute=1 / osr opt_algo=1 (optim package's active-set fmincon)

Status: done. `src/fmincon_octave.jl` ports fmincon.m's octave_sqp backend: `__dfdp__.m` finite differences, Octave 8.4's `sqp.m`, `qp.m` and
`__qp__.cc` (source read from the 8.4.0 tag), with the reference LAPACK Octave links (dgesvd, dpotrf/dpotri, dsyev through `ccall`) and the
reference-BLAS summation order for every product. Where pydyn's port wrote `-rHinv*(Zt*g)`, `__qp__.cc` computes `pz = -rHinv * Zt * g` as
`((-rHinv)*Zt)*g`, and `sqp.m`'s `(1-theta)*B*delx` is `((1-theta)*B)*delx`; both are ported as Octave evaluates them.

- First divergence found while porting: pydyn's glpk shortcut ("the point of the box nearest the origin") is wrong for a start that is infeasible
  with only a lower or only an upper bound (Octave's glpk with its presolver returns the bound itself). 600 random QPs against Octave's `qp`
  exposed it (91 of 200 cases differed in the iteration count); with Octave's own glpk answers tabulated (400 random patterns) the rule is: bound
  itself when one row exists, nearest to the origin when both do. After the fix 600 of 600 QPs are bit-identical (solution, multipliers, iteration
  count, objective).
- SQP iterates against a traced Octave `sqp.m`: fs2000_1 (numerical derivatives) 26 iterations bit-identical (x and objective after every
  iteration), 137 evaluations, info 104; SW_2007_fmincon_parallel (`-DParallel=false`, 36 parameters) 57 iterations bit-identical, 272 evaluations;
  every one of its oo_ fields that does not come from the smoother is identical (posterior mode, log density, Hessian-based fields). The smoother
  outputs of that model differ from Octave's by 1e-11 to 5e-9 at the identical mode (lik_init=2, diffuse smoother): a smoother matter, not the
  optimiser's; not investigated here.
- osr opt_algo=1 without analytic_derivation used a BFGS stand-in with a warning; it now runs the same fmincon (osr_obj_corr_algo_1: match, bit
  identical to the reference). The stand-in is deleted.
- Octave's `optimset` ignores FiniteDifferenceType (MATLAB's name): osr passes it on with a warning, no effect, as in Octave.
- Not ported (refused with a clear error): linear/nonlinear constraints (Dynare never passes any), fmincon's interior-point/sqp/trust-region
  algorithms, a QP start that needs glpk with rows that are not bounds, an empty box, the eig of a non-symmetric reduced Hessian.

## Item 7: optim UseParallel

Honoured for fmincon only (estimation mode_compute=1, osr opt_algo=1): the points of one finite-difference gradient are evaluated by Julia
threads, one deep copy of the objective per thread, and the gradient is assembled by `_fm_dfdp` in the serial order with the serial arithmetic.
Served serially, with a once-per-run warning that says why, when the objective carries state or runs code not known to be reentrant:
discretionary_policy, Ramsey, lyapunov=fixed_point, prior restrictions, external functions, user steady-state files / MATLAB functions / an
interpreted steady_state_model, OccBin, order > 1, osr with a planner objective; also with one Julia thread, and with analytic_derivation (no
finite differences). `UseParallel=true` with any other optimiser (estimation, prior optimisation, TaRB, osr) is refused; `false` is accepted.
