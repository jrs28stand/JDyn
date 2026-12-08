# fidelity2 progress log (branch fidelity2 from main c30b754)

Standard (Jacob): no difference is accepted as noise without the first divergence found by a call-by-call trace from identical inputs,
then either a fix or a replay proof naming the diverging operation; no tolerance relaxed on a noise argument.
Scratch: /tmp/fid2 (Octave: a copy of Dynare 7.2's matlab tree in /tmp/fid2/dyn/matlab with traced routines; the rest symlinked).

## Item 1: pol_osr (and the other OSR files) -- DONE in Octave mode
Harness: /tmp/fid2/dyn/matlab/+osr/objective.m wrapped to append every call's x and loss (hex) to $OSR_TRACE;
get_variance_of_endogenous_variables.m saves its stages (ghx, ghu, A, B, B*Sigma_e*B', vx, u, products, vx1) at the calls listed in
$OSR_DUMP; /tmp/fid2/oct_osr.sh <case>. JDyn: new hook `JDyn._OSR_TRACE[]` (src/optimal_policy.jl, called after every OSR objective
evaluation); /tmp/fid2/run_path.jl aligns the two traces call by call.
- pol_osr, Octave: 225 calls, 30 iterations, f 0.4269195751576791 (= the reference store).
- JDyn's objective at Octave's 225 points: default mode differs at 217 (first: call 1, x0, 4.6e-15 relative); Octave mode at 14
  (first: call 46, 2e-16). Stage dump at call 46 (Octave mode): ghx, ghu, A, B, B*Sigma_e*B' identical; vx (the Lyapunov solution)
  differs in 2 of 4 entries from identical inputs. Cause: `variance_of_endogenous_variables` called moments.jl's `lyapunov_symm`
  (Julia's schur/ordschur, OpenBLAS products), which Octave mode did not cover, and its products used OpenBLAS.
- Fix (Octave mode): `lyapunov_symm` dispatches to the Octave-mode port (new `lyapunov_symm_octave_xu`, which also returns u, the
  Schur vectors of the unit roots); the products (B*Sigma_e)*B', ghx*u, (ghx*vx)*ghx' + (ghu*Sigma_e)*ghu' are Octave's xgemm
  (`omtimes`). After: JDyn's objective = Octave's at all 225 points; JDyn's own csminwel run makes Octave's 225 calls to the last bit
  (x and f), end point identical (relative difference 0.0; iterations 30, funcCount 224 = Dynare's).
- Default mode, for the record: first divergence at call 1, the decision rules (ghx 5 of 6 entries, up to 7.8e-16; JDyn's default
  first-order solver), which Octave mode replaces (dyn_first_order_solver.m port): end point 3.2e-6 relative from Dynare's.
- The other OSR files traced the same way (the test tolerances were 1e-6, 1e-10 and 0.02):
  - pol_osr_cov: Octave mode: all 30 calls identical (default mode: 44 calls, 2e-13).
  - pol_osr_corr: Octave mode: calls 1-338 identical; call 339 differs in x: csminwel's cliff branch
    `Hcliff = H + diag(diag(H).*rand(nx,1))` draws from the random stream; with Octave's generator (`dynare(...; random=:octave)`,
    src/matlab/rng.jl) all 458 calls identical, end point identical.
  - pol_osr_ns (tolerance 0.02 in the test; JDyn was 0.97% off): Octave mode: first different f at call 3 (same x, 1 ulp). Stage
    dump: vx1 identical, weights identical (checked against Octave's M_.osr.variable_weights); cause: the loss
    `weights(:)'*vx(:)` (sparse weights: Octave adds the 20 nonzero products sequentially in column-major order) was Julia's `sum`,
    which reassociates (SIMD) from 16 terms on. Fix (both modes, free): sequential sum (`_ssum`). After, with Octave's draws: all
    3408 calls identical, 164 iterations, end point identical (was 0.97% off).
  - pol_osr_planner: already identical (20 iterations, 76 calls) in both modes.
- Test (test/test_optimal_policy.jl): the `@test_broken` branch is gone; pol_osr, pol_osr_corr, pol_osr_cov and pol_osr_ns now run in
  Octave mode with Octave's draws and assert Dynare's iterations, funcCount, optimum x and objective with `==`; the default-mode
  tolerance checks stay for corr/cov/ns (unchanged tolerances), pol_osr's default-mode check is replaced by the exact one.
