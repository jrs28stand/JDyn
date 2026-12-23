@#include "base.inc"
varobs yo p;
calib_smoother(datafile=d) yo p;
oo_.n1=options_.nobs;
calib_smoother(datafile=d,nobs=40,lik_init=2,kalman_algo=2) yo p;
