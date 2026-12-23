@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,nodiagnostic,nograph,smoother) yo;
estimation(datafile=d,mode_compute=4,mh_replic=400,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,smoother,nodiagnostic,nograph) yo;
oo_.sd=options_.sub_draws;
