@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimated_params_init(use_calibration); end;
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,nodiagnostic,nograph,smoother) yo;
