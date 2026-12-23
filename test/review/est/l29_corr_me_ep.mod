@#include "base.inc"
varobs yo p;
shocks; var yo; stderr 0.1; var p; stderr 0.15; end;
@#include "ep.inc"
estimated_params(overwrite);
ra, 0.8, beta_pdf, 0.75, 0.1;
stderr yo, 0.1, inv_gamma_pdf, 0.1, 2;
corr yo, p, 0.2, normal_pdf, 0, 0.2;
end;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo p;
