@#include "base.inc"
varobs yo p;
@#include "ep.inc"
options_.mh_tune_jscale.maxiter=300; options_.mh_tune_jscale.stepsize=50; options_.mh_tune_jscale.rho=0.6;
estimation(datafile=d,mode_compute=4,mh_replic=100,mh_nblocks=1,mh_drop=0.3,mh_tune_jscale=0.3,nodiagnostic,nograph) yo;
