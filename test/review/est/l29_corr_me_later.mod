@#include "base.inc"
varobs yo p;
shocks; var yo; stderr 0.1; var p; stderr 0.15; end;
@#include "ep.inc"
estimated_params; corr yo, p, 0.4, normal_pdf, 0.4, 0.1; end;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo p;
calib_smoother(datafile=d) yo p;
