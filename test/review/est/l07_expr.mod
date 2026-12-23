@#include "base.inc"
varobs yo p;
estimated_params;
rr, 0.7, beta_pdf, 0.7, 0.1;
fp, fy*7.5, normal_pdf, 1.5, fy;
stderr ea, 0.3, inv_gamma_pdf, 0.3, 2;
end;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
