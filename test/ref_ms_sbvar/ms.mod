// Dynare's ms-sbvar/test_ms_variances.mod with fewer draws, and MATLAB lines that call the toolbox
var Y Pie R;
varobs Y Pie R;
svar_identification;
upper_cholesky;
end;
markov_switching(chain=1,number_of_regimes=2,duration=2.5);
svar(variances, chain=1);
set_dynare_seed(5);
ms_estimation(datafile=msdata,freq=4,initial_year=1959,final_year=2005,nlags=1,max_repeated_optimization_runs=1,max_number_of_stages=0);
ms_simulation(mh_replic=200,adaptive_mh_draws=2000);
ms_compute_mdd(proposal_draws=2000);
[Q, A0, Aplus, Zeta] = load_flat_file('ms');
mu = oo_.ms.mueller_log_mdd;
ms_compute_probabilities;
ms_irf(horizon=4,parameter_uncertainty,shocks_per_parameter=5);
options_.ms.horizon = 3;
[options_, oo_] = ms_forecast(M_, options_, oo_);
ms_variance_decomposition(no_error_bands,horizon=4,shock_draws=50);
