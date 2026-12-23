@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=200,mh_nblocks=2,mh_drop=0.3,mh_jscale=0.5,nodiagnostic,nograph) yo;
shocks; var er; stderr 0.4; end;
fy=0.35;
posterior_function(function='pf2',sampling_draws=30);
