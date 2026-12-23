@#include "base.inc"
varobs yo p;
estimated_params;
fy, 0.2, normal_pdf, 0.2, 0.05;
stderr ea, 0.3, inv_gamma_pdf, 0.3, 2;
end;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
estimated_params(overwrite);
fp, 1.5, normal_pdf, 7.5*fy, 0.2;
stderr ea, 0.3, inv_gamma_pdf, 0.3, 2;
end;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
