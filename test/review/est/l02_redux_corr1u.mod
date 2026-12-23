@#include "base.inc"
varobs yo p;
shocks; var yo; stderr 0.1; var p; stderr 0.15; corr yo, p = 0.6; end;
stoch_simul(order=1,irf=0,noprint,nograph);
calib_smoother(datafile=d,kalman_algo=1,smoothed_state_uncertainty,filter_covariance,filter_step_ahead=[1 3],smoother_redux) yo p;
