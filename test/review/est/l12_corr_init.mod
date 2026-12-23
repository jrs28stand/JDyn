@#include "base.inc"
varobs yo p;
shocks; var ea, eu = 0.02; end;
estimated_params; rr, beta_pdf, 0.7, 0.1; corr ea, eu, normal_pdf, 0, 0.3; stderr ea, inv_gamma_pdf, 0.3, 2; end;
estimated_params_init(use_calibration); end;
estimation(datafile=d,mode_compute=0,mh_replic=0,smoother,nograph) yo;
