@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=0,mh_posterior_mode_estimation,mh_replic=300,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.3,nodiagnostic,nograph) yo;
