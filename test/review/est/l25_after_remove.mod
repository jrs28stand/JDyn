@#include "base.inc"
varobs yo p;
@#include "ep.inc"
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph) yo;
estimated_params_remove; ra; end;
estimated_params_bounds; rr, 0.1, 0.4; end;
