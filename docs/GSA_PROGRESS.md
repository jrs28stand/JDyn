# Sensitivity analysis: progress (remove when finished)

Done: src/gsa*.jl; Dynare tests ls2003a, cod_ML_morris (gsa/ files bit-identical with real Dynare in Octave), nk_est, ls2003scr;
pydyn's g_* cases (tests/data/gsa/expected.npz) mostly exact.

Open: g_ide vdec 1 ulp (look at get_lower_cholesky_covariance under Octave mode), g_two smoother (kalman_algo=2) 1e-6 in
smoothed quantities, init_state ulps, g_post needs posterior param_irf files, test/test_gsa.jl, docs, README, acceptance scope.
