@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,filtered_vars,filter_step_ahead=[4,1,2],filter_covariance,filter_decomposition,nograph) yo p;
