@#include "base_rw.inc"
varobs yo p;
shocks; var yo; stderr 0.1; var p; stderr 0.15; corr yo, p = 0.6; end;
@#include "ep.inc"
estimation(datafile=dmiss,mode_compute=4,mh_replic=0,diffuse_filter,kalman_algo=3,presample=2,nograph) yo p;
