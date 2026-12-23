@#include "base.inc"
varobs yo p;
@#include "ep.inc"
options_.MaxNumberOfBytes=40000;
estimation(datafile=d,mode_compute=4,mh_replic=4000,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,raftery_lewis_diagnostics,raftery_lewis_qrs=[0.025 0.05 0.95],nograph) yo;
