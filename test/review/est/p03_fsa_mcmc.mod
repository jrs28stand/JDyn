@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,smoother,filtered_vars,filter_step_ahead=[4,1,2],filter_covariance,forecast=5,nodiagnostic,nograph) yo p;
