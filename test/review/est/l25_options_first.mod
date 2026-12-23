@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph,nobs=60) yo;
oo_.n1=options_.nobs; oo_.f1=oo_.Smoother; oo_.m1=oo_.posterior_mode;
estimation(datafile=d,mode_compute=0,mh_replic=0,smoother,nobs=40,lik_init=2,nograph) yo;
