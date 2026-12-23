@#include "base.inc"
varobs yo p;
estimated_params;
rr, 0.7, beta_pdf, 0.7, 0.1;
fp, 1.5, inv_gamma2_pdf, 1.5, 0.2, 0.9;
ra, 0.8, inv_gamma2_pdf, 0.75, 0.1, 0.4;
stderr ea, 0.3, inv_gamma2_pdf, 0.3, 0.1;
stderr eu, 0.2, inv_gamma_pdf, 0.2, 0.1, 0.05;
end;
estimation(datafile=d,mode_compute=4,mh_replic=60,mh_nblocks=1,mh_jscale=0.5,nodiagnostic,nograph) yo;
