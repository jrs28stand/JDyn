@#include "base.inc"
varobs yo p;
@#include "ep.inc"
options_.MaxNumberOfBytes=4000;
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=2,mh_drop=0.3,mh_jscale=0.5,sub_draws=60,smoother,moments_varendo,forecast=4,nodiagnostic,nograph) yo;
