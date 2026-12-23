@#include "base_rw.inc"
varobs yo p;
calib_smoother(datafile=d,kalman_algo=2,smoother_redux,lik_init=2,filtered_vars,filter_step_ahead=[1,3],filter_covariance,smoothed_state_uncertainty) yo p;
