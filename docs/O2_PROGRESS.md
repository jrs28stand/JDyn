# Round o2 (overnight tracing): progress log

Standard: no difference to Octave 8.4 is called noise without the first divergence found by a call-by-call trace (instrumented shadow copies of
Dynare's .m files in Octave, the matching JDyn code), then a fix or a replay proof. Octave mode, `replicate_dynare_bugs=true`, Octave RNG replay.
Regression tests: `test/test_o2.jl` (fixtures `test/ref_o2`, Octave output of Dynare 7.2).

## Item 1: decision_rules/k_order/fs2000k3_m (order 3) -- fixed
- Re-measure: `k_order_simul` replayed on Octave's own dr and shocks was already bit-exact (0/15015) after m2. The differences were in the solution
  (oo_.dr.g_0..g_3, ghx.. up to 6e-15) and everything downstream (variance decomposition 6e-13).
- Cause (a): `libjdyn_korder.so` bound `dgges_` etc. to Julia's OpenBLAS (`dladdr` on dgges_ gave /root/jl/env/lib/liblapack.so.3). Fix: in Octave mode the
  library is opened a second time with `dlmopen(LM_ID_NEWLM)` (netlib BLAS/LAPACK, like libjdyn_mex.so); `korder.jl` `_korder_active()`.
- Cause (b): Dynare's thread pool (`mex/sources/libkorder/utils/thread_pool.cc:44`, `std::map<job*, status>`) starts jobs in heap-address order and every
  job adds its Faa di Bruno term into the same output tensor, so the floating-point summation order depends on malloc state. First solve of a fresh Octave
  process = reverse creation order (reproduced bit for bit; forward order differs). `deps/korder/thread_pool_order.patch` (applied by build.sh and
  build_windows.sh) makes the order deterministic. Result: g_0..g_3, ghx..ghuuu 0 differences. -O2 and -O3 builds identical. Inputs (derivatives,
  ys, Sigma_e, params) were logged from instrumented dynamic_g1/g2/g3 and are bit-identical.
- Variance decomposition by simulation: first divergence `var(y_sim_one_shock)`: Octave's `mean`/`var` are sequential sums, Julia's `sum(; dims=1)`
  reorders. `_ocolmean`/`_ocolvar` in Octave mode; all stages (shock_mat via `/chol_S`, temp_shock_mat, simult output) exact.
- Acceptance: before 48-49 inexact fields (variance_decomposition 6.1e-13, ghx 4e-15, var), after only `oo_.dr.inv_order_var` shape ((15,1) vs (1,15), values equal).
- Residual, not fixable by tracing: Octave itself is not reproducible across repeated solves. Six repeated `k_order_perturbation` calls on identical inputs in
  one Octave session differ from the first by 580-644 entries (up to 3e-15). stochastic_simulations/fs2000_k_order_simul (4 solves in a session) and the
  order-3 fields of particle/first_spec (second solve of the session) therefore keep last-bit differences in dr.g_*/ghx..: identified (Octave's heap-state
  dependent summation order), not a JDyn defect. Believed Dynare defect (see decisions).

## Item 2: particle/first_spec, nonlinear_filter_initialization=2 -- fixed
- Traced with shadow `simult.m` and `non_linear_dsge_likelihood.m` dumps. (a) JDyn's generic order-2 `simulate` differed from `simult_.m` case 2
  (14849/40000 entries, 4.4e-16): new `_simulate2_octave` (A_times_B_kronecker_C products, Octave matrix-vector products) gives 0/40000 on Octave's dr.
  `cov` (`_octave_cov`) exact. (b) JDyn ignored the global `options_.k_order_solver` (left set by stoch_simul order>=3) in estimation: Octave's order-2
  reduced form is then the k-order solution (ghx differed 1e-12). Fixed through the estimation kwargs.
- LIK = -1211.974499705237 bit-equal to Octave's. Remaining ghx 1e-13 / StateVectorVariance 2e-19 abs come from the k-order solve being the 2nd solve of
  the Octave session (item 1 residual); the simulation+cov replay proves SVV exact given Octave's dr.
- Acceptance particle/first_spec: only order-3 dr fields (g_3 2e-13, ghxxu 2e-12, later-solve nondeterminism) plus flags `gui.ran_stoch_simul`,
  `options_.threads.pardiso`; variance_decomposition_ME (1.4e-14) fixed in this round (sequential mean/var in `_simulated_vd_me!`).

## Item 3: Smets-Wouters 2007 (lik_init=2) smoother -- fixed
- Octave side: sw.mod with Octave's mode file (mode_compute=0), shadow `missing_DiffuseKalmanSmootherH1_Z` dumping inputs/outputs. T, Z, R, Q, H, Pstar1, Y
  are bit-identical to JDyn's. Step-wise forward trace: v, F, iF, PZI, atilde, L exact; first divergence is `P(t+1) = T*P*L' + QQ` through
  `QQ = R*Q*R'` evaluated with Julia's matmul (426/1600 entries differ from Octave's dgemm sequence).
- Fix: `QQ`/`QRt` as `omtimes(omtimes(R,Q),R; tb)` in Octave mode (multivariate and univariate smoother). Kernel replay on Octave's inputs: alphahat, etahat, updated,
  P, aK all 0 differences; end-to-end SW run with the mode file: SmoothedVariables (40), UpdatedVariables (40), SmoothedShocks (7) all bit-identical.
- The mode_compute=1 run (optimiser path) was not re-run end to end here.

## Item 4: moments (ds1, AIM ids) -- fixed
- Replay on `AIM/fs2000_b1L1L` with shadow th_autocovariances / compute_variance_decomposition dumps: `lyapunov_symm` exact (0/36), first divergence is
  `aa*V*aa' + bb*Sigma*bb'` (58/256 entries, 2e-19) and the per-shock `vx2` (3-4/16, 1e-19), Julia's products vs Octave's dgemm((aa*V), aa'). Fix: `_om`/`_om3t`
  helpers in Octave mode for the lyapunov input, v, vxy, autocorrelation products and b1/b2. Replay on Octave's intermediates: 0 differences.
- Acceptance after: decision_rules/second_order/ds1 0 differing fields (inv_order_var shape only), AIM/fs2000_b1L1L same, AIM/ls2003_2L0L and _AIM
  only `options_.linear` (see item 5). Before: ds1 12 inexact fields (var_decomposition 5e-14), AIM ids vd 1.4e-14, var 7e-12.

## Item 5: other findings
- `oo_.dr.inv_order_var` is exported as a column, Octave has a row (values equal): shape-only difference in every id.
- `AIM/ls2003_2L0L(_AIM)`: `options_.linear` is 0 in JDyn's export, 1 in Octave (`model(linear)`): export of the option, not numeric.
- `M_.H` / `M_.Correlation_matrix_ME` exported as 0x0 where Octave has 1x1 zeros (shape only).
- `particle/first_spec`: `gui.ran_stoch_simul`, `options_.threads.pardiso` flags differ (configuration fields).
- Order-2 pruning branch of `_simulate2_octave` is not verified against an Octave dump.
- `variance_decomposition_ME` of the theoretical moments (disp_th_moments) and the simulated ME `var1` were not independently traced beyond first_spec.
