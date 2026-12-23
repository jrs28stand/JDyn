@#include "base.inc"

varobs yo p;
@#include "ep.inc"
estimated_params; dsge_prior_weight, 1, uniform_pdf,,,0,2; end;
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.4,dsge_var,dsge_varlag=2,bayesian_irf,irf=5,nodiagnostic,nograph) p r;
