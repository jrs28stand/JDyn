# Optimiser parity with Octave 8.4 + Dynare 7.2 (branch `optim`)

## Done and validated (references in test/optim/exact_*.mat, tests in test/test_optimizers_exact.jl)
- fminunc (`src/fminunc_octave.jl`; mode_compute=3, osr opt_algo=3, pac.estimate fminunc): port of Octave's trust-region double-dogleg
  with damped BFGS on the Cholesky factor. Rosenbrock: iterations/successful/funcCount identical (52/46/235), first 25 calls bit-identical.
  osr_obj_corr_algo_3: 52 iterations, 239 calls, exitflag 3 identical; objective 6e-13. Estimation (nk): 122 vs 125 iterations,
  1429 vs 1468 calls, end point 4e-4 in x. fs2000: Octave stops at 349 calls, JDyn goes on. Limit: the likelihood noise (1e-12) is
  divided by the forward-difference step (1.5e-8), so the gradient differs at 1e-5 and paths part after about 10-13 calls.
- CMA-ES (`src/cmaes_dynare.jl`, transcription of Dynare's cmaes.m, reference BLAS order, glibc exp/log/pow, pure-Julia LAPACK dsyev port
  in `src/lapack_reference.jl`): nk: 946 iterations, 10408 calls, all points identical, end point identical. osr opt_algo=9 with a bound:
  1394 calls identical. fs2000: 3062 calls identical in count, 2971 points identical (one near-tie flipped by noise), end point 1.4e-7.
  One code path for all RNGs.
- fminsearch (mode_compute=7, osr 7): now Octave's fminsearch (`src/fminsearch_octave.jl`), nk: all 5083 calls identical,
  3524 iterations, end point identical.
- Simplex (mode_compute=8): nk (existing test) and fs2000 (1530 iterations, 4538 calls) identical to Octave.
- pac pe_t15 (fminunc): 3.3e-7 relative against the stored Octave reference (LM stand-in: 2e-5).

## Left
- mode_compute=1 (Dynare under Octave: optim's active-set fmincon) refused; osr opt_algo=1 is a BFGS stand-in with a warning.
- cholupdate "-" differs by 1 ulp in about 15% of random cases (unexplained); stops the Rosenbrock call-by-call replay after call 25.
- No call-level pac check: Octave here lacks datetime, so pac.estimate.nls cannot run there.

## Next step
Find the 1 ulp in the downdate (qrupdate dch1dn), then re-tighten fminunc tests.
