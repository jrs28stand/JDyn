# R4 progress

Branch r4 from origin/main bbfd4ce. Checks below ran in the dev runner (Octave mode, replicate_dynare_bugs, Octave RNG) with the acceptance comparator against accept_ref; the real single-id precompiled acceptance runner has not been run yet.

## Items 1-5

| Item | Status | First divergence found | Fix | Evidence |
|---|---|---|---|---|
| fs2000_smoother_redux, trend_cycle_smoother_redux | matches | n/a (ported from DsgeSmoother.m) | `_apply_redux!` in smoother.jl; options table | 124 / 51 rows match, worst 1.8e-14 |
| fs2000_het, fs2000_het_corr | matches | n/a | 3-D Qvec in the univariate smoother (Qvec(:,:,1) initial, t+1 prediction, t etahat); correlated-ME blkdiag per period; kalman_algo=4 expansion first then get_Qvec | 225 / 232 rows match |
| fs2000_kalman_initial_2_lag | matches | lagged var not mapped | filter_initial_state lag<0 maps to the auxiliary variable | 403 rows match |
| NKM_calib_smoother | matches | occbin_setup statements were merged globally (first calib_smoother ran IVF) | positional application of occbin_setup/occbin_solver; State_uncertainty / state_uncertainty0 from the OccBin backward pass | 246 rows; State_uncertainty vs Octave oo_PKF max abs diff 1.8e-15 |
| NKM_non_restrict_state_space | matches | n/a | likelihood.restrict_state_space=false: PKF on all endogenous variables | 296 rows match |
| fs2000_lyap (lyapunov_fp) | partial | one extra start-point evaluation (r6 removes it) | exact port of lyapunov_symm method 3 (persistent warm start, 2000/300 iterations, Schur fallback) | unit test bit-exact vs Octave for chained calls; Octave sequence [239,1,102,101,62,95,106,96,20,36,96,300] reproduced once the extra '1' is dropped |

## Items 6, 7
Not started in this log yet.
