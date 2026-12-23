@#include "base.inc"
varobs yo p;
shocks; var ea, eu = 0.03; end;
estimated_params; rr, 0.7, beta_pdf, 0.7, 0.1; fp, 1.5, normal_pdf, 1.5, 0.2; end;
estimation(datafile=d,mode_compute=4,mh_replic=60,mh_nblocks=1,mh_jscale=0.5,moments_varendo,conditional_variance_decomposition=[1 4],nodiagnostic,nograph) yo p;
stoch_simul(order=1,irf=0,conditional_variance_decomposition=[1 4],noprint,nograph) yo p;
oo_.f=M_.sigma_e_is_diagonal;
