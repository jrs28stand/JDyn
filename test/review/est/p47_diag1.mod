@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=2500,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,geweke_interval=[0.2 0.5],raftery_lewis_diagnostics,nograph) yo;
