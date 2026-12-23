@#include "base.inc"
varobs yo p;
estimation(datafile=d,mode_compute=0,mh_replic=0,smoother,nograph) yo;
@#include "ep.inc"
estimation(datafile=d,mode_compute=0,mh_replic=0,smoother,nobs=40,prefilter=0,lik_init=2,kalman_algo=2,nograph) yo;
