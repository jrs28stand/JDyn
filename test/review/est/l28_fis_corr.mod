@#include "base.inc"
varobs yo p;
shocks; var yo; stderr 0.1; var p; stderr 0.15; corr yo, p = 0.6; end;
@#include "ep.inc"
filter_initial_state; a(0)=0.4; end;
estimation(datafile=d,mode_compute=4,mh_replic=0,kalman_algo=2,nograph) yo;
