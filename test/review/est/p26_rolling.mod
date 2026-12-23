@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,nobs=50,first_obs=[1 5 9],nograph) yo;
oo_.r5=oo_recursive_{5}.posterior_mode;
