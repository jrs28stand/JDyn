@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estim_params_.param_vals(1,2)=0.6;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
