@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,nodiagnostic,nograph) yo;
options_.mh_drop=0.8;
posterior_function(function='pf1',sampling_draws=30);
