# parity6 progress log (branch parity6 from main 7aa4fd7)

## (a)1 cholupdate '-' as libqrupdate  -- DONE
- Fix in src/fminunc_octave.jl `_cholupdate_dn!`: `rho = sqrt(1 - rho*rho)` (was `sqrt((1-rho)*(1+rho))`), and the positive-diagonal
  column sign fix of dch1dn.
- Before: '-' differed from Octave by 1 ulp in ~15% of cases (OPTIM_PROGRESS.md); Rosenbrock call-by-call stopped after call 25.
- After (test/optim/exact_linalg.mat, 120 cases): '+' 120/120 and '-' 120/120 bit-identical to Octave (largest difference 0.0).
  Rosenbrock fminunc: 236 of 236 calls bit-identical, end point identical (0.0). Tests tightened (not loosened).
- NK (est_opt_nk) fminunc: first 13 calls identical to 1e-12 (as before), JDyn 126 its / 1457 calls vs Octave 122 / 1429; fs2000: first 10 calls
  (as before). These are limited by the likelihood's own 1e-12..1e-14 differences (task (a)2), not by the optimiser.

## (a)2 Kalman forecast-error inverse as Octave  -- DONE (src/octave_la.jl, src/kalman.jl)
- New src/octave_la.jl: Julia port (from pydyn/octave_la.py) of Octave 8.4's rcond/det/inv for orders < 64: MatrixType classification
  (triangular / Cholesky / LU), dgetrf2, dpotrf2, dgetri, dpotri, dgecon/dpocon (dlacn2 + dlatrs fast path), reference BLAS order, no FMA.
  `_forecast_error_inverse` (n >= 2) now uses it with Octave's `shared_type` semantics (rcond/det/inv of one variable) and, on the rescaled
  branch, three independent temporaries; `sum(log(sig))` sequential. The n == 2 closed-form shortcut is gone (n == 1 kept: rcond of a nonzero
  scalar is 1, det = f, inv = 1/f, exactly what Octave gives). `v'*iF*v` is Octave's `(v'*iF)*v` (dgemv 'T' then ddot): `_oct_quad`.
- Evidence (test/optim/octave_la.mat, r_octave_la.m): rcond/det/inv/v'*iF*v of 300 random matrices (orders 1..50; SPD, general, diagonal, triangular,
  nearly singular): 300/300 bit-identical to Octave.
- Evidence (test/optim/kalman_terms.mat, r_kalman_terms.m: Dynare's own kalman_filter.m traced; 13 random models, 181 recorded periods):
  before (main 7aa4fd7 code): log det F equal in 115/181, inv F in 32/181, per-period density in 153/181.
  after: 181/181, 181/181, 181/181.
- Whole filter at identical inputs: per-period densities equal 32..114 of 120 with JDyn's OpenBLAS products, LIK within 3.3e-16 relative.
  With reference-order dgemm/dgemv in a test harness (not in src: the "Octave-exact linear algebra mode" stays a decision for Jacob) all 13 models are
  120/120 per-period bit-identical to Octave. So the F pieces are no longer a source of difference; the remaining difference is the matmul rounding.
- NK objective at Octave's iterates (first 400 calls of exact_nk3.mat): main: 31 exactly equal, median rel diff 5.6e-16, max 4.0e-15;
  now: 25 equal, median 6.0e-16, max 3.3e-15 (unchanged within noise: the solve and OpenBLAS products dominate). fminunc NK path: JDyn 125 its / 1444 calls
  vs Octave 122 / 1429 (was 126 / 1457); first 13 calls identical, as before.

## (a)3 Summation order  -- DONE
- Kalman log-likelihood sums (kalman_filter, _fast, _d, univariate, ...) use sequential sums (`_seqsum`, `_seqsum2` for Octave's sum(sum(.))).
- `logpdf(::Prior)` follows priordens.m: sequential within each shape group, groups added in the order 1,2,3,4,5,6,8, early return on Inf.
- Found while measuring: JDyn's lpdfs used Julia's loggamma/logbeta, which differ from Octave's lgamma (glibc libm) by an ulp in ~25% of cases, so
  the beta densities matched only 147/435 elementwise. lpdf_beta/gamma/ig1/ig2 now call libm's lgamma (dlopen of libm.so.6 in `__init__`; Julia's
  loggamma where that fails) and betaln = lgamma(a)+lgamma(b)-lgamma(a+b) as Octave's betaln.m.
- Evidence (test/optim/priordens.mat, r_priordens.m, 200 random 16-parameter priors with all shapes): logpdf == priordens.m in 40/200 before (plain
  sum, Julia loggamma), 67/200 with the sum order alone, 200/200 now.

## (a)4 csminwel Cliff rand / dynare_solve random guess
- csminwel(): already draws `rand(rng, nx)` for Hcliff from the `rng` argument, and OSR (opt_algo=4) and dynare_solve (steady, Ramsey, backward) already
  pass the workspace stream (`dynare_rng`). Bug found: the `estimation` command (src/results_estimation.jl) called `posterior_mode(est; x0=x0m)` with no rng, so
  mode_compute=4's Cliff draws (and the draws of every random optimiser: 9 CMA-ES, 6, 10, ...) came from Julia's global RNG (not reproducible, not Octave's
  stream). Now `rng=dynare_rng(ws)`: Octave's stream under random=:octave, the model's seeded stream otherwise.
- Check against Octave (test/optim/r_cliff.m + tobj.m + csminwel_cliff.mat: Dynare's csminwel1.m on a valley with a forbidden region, 7 Cliff perturbations):
  JDyn with OctaveRNG(0) consumes exactly 28 uniforms (7 x rand(4,1)), same number of calls (439), iterations (22), retcode (6) as Octave; the iterates agree
  bit for bit for the first 31 calls and then differ by 1 ulp from csminit/bfgsi's products (OpenBLAS vs reference BLAS), final f within 1e-12.
- dynare_solve's randomisation order (rand*10, randn*10, -rand*10, `in0*10+1` tries) already matches dynare_solve.m. Not honoured: `options_.solve_randomize_initial_guess = false`.
