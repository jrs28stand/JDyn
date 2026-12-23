@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
oo_.lp = evaluate_prior(oo_.posterior.optimization.mode,M_,estim_params_,oo_,options_,bayestopt_);
oo_.gs = get_smooth('yo');
