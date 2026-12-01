# parity6 progress log (branch parity6 from main 7aa4fd7)

## (a)1 cholupdate '-' as libqrupdate  -- DONE
- Fix in src/fminunc_octave.jl `_cholupdate_dn!`: `rho = sqrt(1 - rho*rho)` (was `sqrt((1-rho)*(1+rho))`), and the positive-diagonal
  column sign fix of dch1dn.
- Before: '-' differed from Octave by 1 ulp in ~15% of cases (OPTIM_PROGRESS.md); Rosenbrock call-by-call stopped after call 25.
- After (test/optim/exact_linalg.mat, 120 cases): '+' 120/120 and '-' 120/120 bit-identical to Octave (largest difference 0.0).
  Rosenbrock fminunc: 236 of 236 calls bit-identical, end point identical (0.0). Tests tightened (not loosened).
- NK (est_opt_nk) fminunc: first 13 calls identical to 1e-12 (as before), JDyn 126 its / 1457 calls vs Octave 122 / 1429; fs2000: first 10 calls
  (as before). These are limited by the likelihood's own 1e-12..1e-14 differences (task (a)2), not by the optimiser.
