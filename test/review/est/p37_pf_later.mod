@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=1,mh_drop=0.3,mh_jscale=0.5,nodiagnostic,nograph) yo;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
posterior_function(function='pf1',sampling_draws=30);
