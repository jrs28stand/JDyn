@#include "base.inc"
varobs yo p;
@#include "ep.inc"
options_.Harvey_scale_factor=0;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph,lik_init=2) yo;
