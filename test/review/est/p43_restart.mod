@#include "base.inc"
varobs yo p;
@#include "ep.inc"
options_.recursive_estimation_restart=1;
estimation(datafile=d,mode_compute=4,mh_replic=0,nobs=[60 80],nograph) yo;
