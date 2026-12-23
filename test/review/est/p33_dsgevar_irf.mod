@#include "base.inc"
varobs yo p r;
estimated_params;
rr, 0.7, beta_pdf, 0.7, 0.1;
ra, 0.8, beta_pdf, 0.75, 0.1;
stderr ea, 0.3, inv_gamma_pdf, 0.3, 2;
dsge_prior_weight, 1, uniform_pdf,,,0,2; 
end;
estimation(datafile=d,first_obs=5,nobs=70,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.4,dsge_var,dsge_varlag=2,bayesian_irf,irf=5,nodiagnostic,nograph) p r;
