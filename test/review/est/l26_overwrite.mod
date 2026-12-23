@#include "base.inc"
varobs yo p;
estimated_params; ra, 0.8, beta_pdf, 0.75, 0.1; rr, 0.7, beta_pdf, 0.7, 0.1; end;
estimated_params_init; ra, 0.6; rr, 0.5; end;
estimated_params(overwrite); ra, 0.82, beta_pdf, 0.75, 0.1; end;
estimation(datafile=d,mode_compute=0,mh_replic=0,smoother,nograph) yo;
